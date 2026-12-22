import io
import os
import time
import zipfile

import pytest

pytest.importorskip("camelot")

import main


@pytest.fixture
def client(monkeypatch):
    def fake_process_pdf(path, out_dir, kwrs, advanced, log, tick):
        content = open(path, "rb").read().decode("latin-1")
        if "bad" in content:
            raise ValueError("could not read the PDF")
        scanned = "scan" in content
        log("  fake processing")
        tick(3)
        import pandas as pd
        text = "Revenue grew. The profit margin is high. Revenue was 5 crore."
        df = main.keyword_table(text, kwrs, advanced, confidence=main.UNCERTAIN if scanned else None)
        df.to_csv(out_dir + "/keywords.csv", index=False)
        tables = [{"file": "table-page-1-table-1.csv", "kind": "table", "page": 1, "rows": 2, "cols": 2}]
        pd.DataFrame([["a", "b"], ["1", "2"]]).to_csv(out_dir + "/table-page-1-table-1.csv", header=False, index=False)
        if scanned:
            pd.DataFrame([["x", "y"]]).to_csv(out_dir + "/ocr-uncertain-page-2-table-1.csv", header=False, index=False)
            tables.append({"file": "ocr-uncertain-page-2-table-1.csv", "kind": "ocr", "page": 2, "rows": 1, "cols": 2})
        return {"text": text, "pages": 3, "ocr_pages": 2 if scanned else 0, "skipped_pages": 0, "tables": tables}

    monkeypatch.setattr(main, "process_pdf", fake_process_pdf)
    monkeypatch.setattr(main, "PdfReader", lambda p: type("R", (), {"pages": [0, 0, 0]})())
    return main.app.test_client()


def _wait(client, jid):
    for _ in range(100):
        j = client.get(f"/jobs/{jid}").get_json()
        if j["status"] in ("done", "error"):
            return j
        time.sleep(0.05)
    raise AssertionError("job did not finish")


def _post(client, files, **form):
    data = {"files": [(io.BytesIO(b), n) for n, b in files], **form}
    return client.post("/jobs", data=data, content_type="multipart/form-data")


def _run(client, files, **form):
    jid = _post(client, files, **form).get_json()["id"]
    return jid, _wait(client, jid)


def test_index_shows_ocr_status(client):
    html = client.get("/").get_data(as_text=True)
    assert ("OCR available" in html) or ("OCR unavailable" in html)


def test_rejects_missing_files_and_keywords(client):
    assert _post(client, [], keywords_l="a").status_code == 400
    assert _post(client, [("a.txt", b"x")], keywords_l="a").status_code == 400
    assert _post(client, [("a.pdf", b"x")], keywords_l=" , ").status_code == 400


def test_batch_job_zips_each_pdf_and_reports_failures(client):
    jid, j = _run(client, [("one.pdf", b"ok"), ("two.pdf", b"ok"), ("bad.pdf", b"bad")], keywords_l="rev, profit")
    assert j["status"] == "done" and j["ok"] == 2 and j["failed"] == 1
    assert j["done"] == j["total"] and 0 < j["expires_in"] <= main.JOB_TTL_SECONDS
    msgs = [l["msg"] for l in client.get(f"/jobs/{jid}").get_json()["log"]]
    assert any("FAILED" in m for m in msgs)

    z = zipfile.ZipFile(io.BytesIO(client.get(f"/jobs/{jid}/download").data))
    names = set(z.namelist())
    assert {"one/keywords.csv", "two/keywords.csv", "all_keywords.csv", "errors.txt"} <= names
    assert not any(n.endswith(".pdf") for n in names)


def test_all_failures_is_an_error(client):
    jid, j = _run(client, [("bad.pdf", b"bad")], keywords_l="a")
    assert j["status"] == "error"
    assert client.get(f"/jobs/{jid}/download").status_code == 404  # nothing to download


def test_unknown_job_is_404(client):
    assert client.get("/jobs/nope").status_code == 404
    assert client.get("/jobs/nope/results").status_code == 404


def test_results_mark_scanned_pdfs_uncertain(client):
    jid, _ = _run(client, [("plain.pdf", b"ok"), ("scan.pdf", b"scan")], keywords_l="revenue")
    d = client.get(f"/jobs/{jid}/results").get_json()
    by = {f["name"]: f for f in d["files"]}
    assert by["plain.pdf"]["uncertain"] is False and by["scan.pdf"]["uncertain"] is True
    assert {t["kind"] for t in by["scan.pdf"]["tables"]} == {"table", "ocr"}
    assert d["combined"] is True and d["ocr_note"]

    csv = client.get(f"/jobs/{jid}/csv", query_string={"path": "scan/keywords.csv"}).get_json()
    assert "Confidence" in csv["header"] and main.UNCERTAIN in csv["rows"][0]
    plain = client.get(f"/jobs/{jid}/csv", query_string={"path": "plain/keywords.csv"}).get_json()
    assert "Confidence" not in plain["header"]
    combined = client.get(f"/jobs/{jid}/csv", query_string={"path": "all_keywords.csv"}).get_json()
    assert combined["header"][0] == "File"


def test_csv_preview_download_and_path_safety(client):
    jid, _ = _run(client, [("one.pdf", b"ok")], keywords_l="revenue")
    t = client.get(f"/jobs/{jid}/csv", query_string={"path": "one/table-page-1-table-1.csv"}).get_json()
    assert t["header"] is None and t["rows"] == [["a", "b"], ["1", "2"]]
    dl = client.get(f"/jobs/{jid}/csv", query_string={"path": "one/keywords.csv", "download": 1})
    assert dl.status_code == 200 and "attachment" in dl.headers["Content-Disposition"]
    for bad in ("../../main.py", "one/../../main.py", "/etc/passwd", "C:/Windows/win.ini", "one"):
        assert client.get(f"/jobs/{jid}/csv", query_string={"path": bad}).status_code == 404


def test_add_keywords_appends_to_every_csv(client):
    jid, _ = _run(client, [("a.pdf", b"ok"), ("b.pdf", b"scan")], keywords_l="revenue")
    r = client.post(f"/jobs/{jid}/keywords", data={"keywords_l": "profit, Revenue, margin"})
    assert r.get_json() == {"added": ["profit", "margin"], "skipped": ["Revenue"]}

    for path in ("a/keywords.csv", "b/keywords.csv", "all_keywords.csv"):
        c = client.get(f"/jobs/{jid}/csv", query_string={"path": path}).get_json()
        kws = {row[c["header"].index("Keyword")].strip() for row in c["rows"]} - {""}
        assert kws == {"revenue", "profit", "margin"}, path
    b = client.get(f"/jobs/{jid}/csv", query_string={"path": "b/keywords.csv"}).get_json()
    assert all(row[b["header"].index("Confidence")] == main.UNCERTAIN for row in b["rows"])
    assert client.get(f"/jobs/{jid}/results").get_json()["keywords"] == ["revenue", "profit", "margin"]
    assert client.post(f"/jobs/{jid}/keywords", data={"keywords_l": " "}).status_code == 400


def test_add_keywords_with_ai_summary(client, monkeypatch):
    monkeypatch.setattr(main, "adv_extract", lambda text, kw: f"summary of {kw}")
    jid, _ = _run(client, [("a.pdf", b"ok")], keywords_l="revenue")
    client.post(f"/jobs/{jid}/keywords", data={"keywords_l": "profit", "keywords_a": "on"})
    c = client.get(f"/jobs/{jid}/csv", query_string={"path": "a/keywords.csv"}).get_json()
    assert "Advanced Search" in c["header"]
    assert any("summary of profit" in row for row in c["rows"])


def test_results_are_deleted_after_expiry(client, monkeypatch):
    monkeypatch.setattr(main, "JOB_TTL_SECONDS", 1)
    jid, _ = _run(client, [("a.pdf", b"ok")], keywords_l="revenue")
    workdir = main._jobs[jid].workdir
    assert os.path.isdir(workdir)
    time.sleep(1.3)
    main._reap_expired()
    assert not os.path.exists(workdir)
    for url in (f"/jobs/{jid}", f"/jobs/{jid}/results", f"/jobs/{jid}/download", f"/jobs/{jid}/csv?path=a/keywords.csv"):
        assert client.get(url).status_code == 404
    assert client.post(f"/jobs/{jid}/keywords", data={"keywords_l": "x"}).status_code == 404


def test_failed_job_files_are_removed_immediately(client):
    jid, _ = _run(client, [("bad.pdf", b"bad")], keywords_l="a")
    assert not os.path.exists(main._jobs[jid].workdir)


def test_metrics_endpoint(client):
    m = client.get("/metrics").get_json()
    for key in ("cpu", "cpu_cores", "mem_percent", "mem_used", "mem_total", "gpu",
                "jobs_running", "jobs_queued", "model_loaded", "model_name"):
        assert key in m
    assert 0 <= m["mem_percent"] <= 100
    assert m["gpu"] is None or {"util", "mem_used", "mem_total", "temp", "name"} <= set(m["gpu"])


def test_page_script_has_no_duplicate_function_names(client):
    # Two same-named functions in one script silently override each other
    # (this once broke the PDF picker), so catch that here.
    import re
    from collections import Counter
    html = client.get("/").get_data(as_text=True)
    script = re.search(r"<script>(.*)</script>", html, re.S).group(1)
    dupes = [n for n, c in Counter(re.findall(r"\bfunction (\w+)\(", script)).items() if c > 1]
    assert dupes == []
