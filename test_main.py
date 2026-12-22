import io
import time
import zipfile

import pytest

pytest.importorskip("camelot")

import main


@pytest.fixture
def client(monkeypatch):
    def fake_process_pdf(path, out_dir, kwrs, advanced, log, tick):
        if "bad" in open(path, "rb").read().decode("latin-1"):
            raise ValueError("could not read the PDF")
        log("  fake processing")
        tick(3)
        import pandas as pd
        df = pd.DataFrame({"Keyword": kwrs, "Simple Search": ["x"] * len(kwrs)})
        df.to_csv(out_dir + "/keywords.csv", index=False)
        return df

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


def test_index_shows_ocr_status(client):
    html = client.get("/").get_data(as_text=True)
    assert ("OCR available" in html) or ("OCR unavailable" in html)


def test_rejects_missing_files_and_keywords(client):
    assert _post(client, [], keywords_l="a").status_code == 400
    assert _post(client, [("a.txt", b"x")], keywords_l="a").status_code == 400
    assert _post(client, [("a.pdf", b"x")], keywords_l=" , ").status_code == 400


def test_batch_job_zips_each_pdf_and_reports_failures(client):
    r = _post(client, [("one.pdf", b"ok"), ("two.pdf", b"ok"), ("bad.pdf", b"bad")], keywords_l="rev, profit")
    j = _wait(client, r.get_json()["id"])
    assert j["status"] == "done" and j["ok"] == 2 and j["failed"] == 1
    assert j["done"] == j["total"]
    msgs = [l["msg"] for l in client.get(f"/jobs/{r.get_json()['id']}").get_json()["log"]]
    assert any("FAILED" in m for m in msgs)

    z = zipfile.ZipFile(io.BytesIO(client.get(f"/jobs/{r.get_json()['id']}/download").data))
    names = set(z.namelist())
    assert {"one/keywords.csv", "two/keywords.csv", "all_keywords.csv", "errors.txt"} <= names


def test_all_failures_is_an_error(client):
    r = _post(client, [("bad.pdf", b"bad")], keywords_l="a")
    j = _wait(client, r.get_json()["id"])
    assert j["status"] == "error"
    assert client.get(f"/jobs/{r.get_json()['id']}/download").status_code == 404


def test_unknown_job_is_404(client):
    assert client.get("/jobs/nope").status_code == 404


def test_metrics_endpoint(client):
    m = client.get("/metrics").get_json()
    for key in ("cpu", "cpu_cores", "mem_percent", "mem_used", "mem_total", "gpu",
                "jobs_running", "jobs_queued", "model_loaded", "model_name"):
        assert key in m
    assert 0 <= m["mem_percent"] <= 100
    assert m["gpu"] is None or {"util", "mem_used", "mem_total", "temp", "name"} <= set(m["gpu"])
