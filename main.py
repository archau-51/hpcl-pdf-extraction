import gc
import glob
import io
import os
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
import zipfile

import camelot
import pandas as pd
import psutil
from flask import Flask, jsonify, render_template, request, send_file
from pypdf import PdfReader
from werkzeug.utils import secure_filename

import advanced_sc
import ocr_tables
from advanced_sc import adv_extract
from simple_sc import extract_info

try:
    import pytesseract
    from pdf2image import convert_from_path
    from pytesseract import Output

    _OCR_LIBS_AVAILABLE = True
except ImportError:
    pytesseract = None
    convert_from_path = None
    Output = None
    _OCR_LIBS_AVAILABLE = False


# The OCR fallback needs two system binaries that pip can't install for us:
# the Tesseract OCR engine, and poppler (for pdf2image's page-to-image
# rendering). Check for both up front so we can degrade gracefully (skip OCR,
# say why) instead of crashing mid-request.
def _find_bundled_poppler():
    """Return the bin dir of a poppler copy unpacked inside the project
    (e.g. poppler-26.09.0/Library/bin), or None. Lets the app work without
    poppler being on PATH."""
    here = os.path.dirname(os.path.abspath(__file__))
    for pattern in ("poppler*/Library/bin", "poppler*/bin"):
        for d in sorted(glob.glob(os.path.join(here, pattern))):
            if os.path.exists(os.path.join(d, "pdftoppm.exe")) or os.path.exists(os.path.join(d, "pdftoppm")):
                return d
    return None


_POPPLER_PATH = None
if shutil.which("pdftoppm") is None and shutil.which("pdftocairo") is None:
    _POPPLER_PATH = _find_bundled_poppler()

_TESSERACT_AVAILABLE = _OCR_LIBS_AVAILABLE and shutil.which("tesseract") is not None
_POPPLER_AVAILABLE = _OCR_LIBS_AVAILABLE and (
    _POPPLER_PATH is not None
    or shutil.which("pdftoppm") is not None
    or shutil.which("pdftocairo") is not None
)
OCR_AVAILABLE = _OCR_LIBS_AVAILABLE and _TESSERACT_AVAILABLE and _POPPLER_AVAILABLE

OCR_MISSING = []
if not _OCR_LIBS_AVAILABLE:
    OCR_MISSING.append("the 'pytesseract'/'pdf2image' Python packages")
else:
    if not _TESSERACT_AVAILABLE:
        OCR_MISSING.append("the Tesseract binary")
    if not _POPPLER_AVAILABLE:
        OCR_MISSING.append("Poppler")
if OCR_MISSING:
    print(
        "OCR fallback disabled: missing " + " and ".join(OCR_MISSING)
        + ". Scanned pages with no extractable text will be left blank."
    )


OCR_DPI = 300


def _ocr_page(pdf_path, page_number):
    """OCR a single (1-indexed) page.

    Returns (text, tables): the page text, and any tables rebuilt from the
    word positions (see ocr_tables.py) as lists of rows. Returns ("", []) if
    OCR isn't available or fails.
    """
    if not OCR_AVAILABLE:
        return "", []
    try:
        images = convert_from_path(
            pdf_path, first_page=page_number, last_page=page_number, dpi=OCR_DPI, poppler_path=_POPPLER_PATH
        )
        if not images:
            return "", []
        img = images[0]
        try:
            img = ocr_tables.remove_table_lines(img)  # ruled borders confuse Tesseract
        except Exception as e:
            print(f"Could not clean table lines on page {page_number}: {e}")
        # psm 6 (a uniform block of text) keeps table rows intact
        data = pytesseract.image_to_data(img, config="--psm 6", output_type=Output.DICT)
        return ocr_tables.parse_page(data)
    except Exception as e:
        print(f"OCR failed for page {page_number} of {pdf_path}: {e}")
        return "", []


def ocr_pdf(pdf_path, on_page=None):
    """Extract the text of every page in pdf_path.

    Falls back to OCR for any page where normal text extraction returns
    nothing (e.g. a scanned page with no embedded text layer), as long as
    the OCR system dependencies are available (see OCR_AVAILABLE above).

    on_page(page, total, used_ocr, text) is called after each page.
    Returns (texts, tables), or None if the PDF couldn't be opened:
      texts  - list of per-page text
      tables - list of (page_number, rows) for tables rebuilt from OCR
    """
    try:
        reader = PdfReader(pdf_path)
        total = len(reader.pages)
    except Exception as e:
        print(f"Error reading {pdf_path}: {e}")
        return None

    texts, tables = [], []
    for i, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception as e:
            print(f"Error extracting text from page {i} of {pdf_path}: {e}")
            text = ""
        used_ocr = False
        if not text.strip():
            used_ocr = OCR_AVAILABLE
            text, page_tables = _ocr_page(pdf_path, i)
            tables.extend((i, t) for t in page_tables)
        texts.append(text)
        if on_page:
            on_page(i, total, used_ocr, text)
    return texts, tables


# ---------------------------------------------------------------- processing

UNCERTAIN = "OCR (uncertain)"
OCR_NOTE = ("Read by OCR from scanned pages. Values may contain misreads, "
            "so verify them against the original PDF.")
_COLUMN_ORDER = ("File", "Keyword", "Simple Search", "Advanced Search", "Confidence")


def _order(df):
    first = [c for c in _COLUMN_ORDER if c in df.columns]
    return df[first + [c for c in df.columns if c not in first]]


def keyword_table(text, kwrs, advanced, tick=None, log=None, confidence=None):
    """Build the keyword results DataFrame for one document."""
    matches = [extract_info(text, kw) for kw in kwrs]
    if tick:
        tick()
    cols = {
        "Keyword": [x for kw, m in zip(kwrs, matches) for x in [kw] + [" "] * (len(m) - 1)],
        "Simple Search": [s for m in matches for s in m],
    }
    if advanced:
        adv_col = []
        for kw, m in zip(kwrs, matches):
            if log:
                log(f"  AI search: \"{kw}\"")
            adv_col += [adv_extract(text, kw)] + [" "] * (len(m) - 1)
            if tick:
                tick()
        cols["Advanced Search"] = adv_col
    if confidence:
        cols["Confidence"] = [confidence] * len(cols["Keyword"])
    return pd.DataFrame(cols)


def process_pdf(pdf_path, out_dir, kwrs, advanced, log, tick):
    """Extract text, tables and keyword matches from one PDF into out_dir.

    Returns a dict: text, pages, ocr_pages (pages read by OCR, i.e. uncertain),
    skipped_pages (blank pages OCR couldn't be run on), and tables (metadata
    for each CSV written). Raises ValueError if the PDF is unreadable."""
    ocr_pages = []

    def on_page(i, total, used_ocr, text):
        if used_ocr:
            ocr_pages.append(i)
            log(f"  Page {i}/{total}: no text layer, ran OCR")
        tick()

    log("  Reading text…")
    result = ocr_pdf(pdf_path, on_page)
    if result is None:
        raise ValueError("could not read the PDF (corrupted or password protected?)")
    texts, scanned_tables = result
    blank = sum(1 for t in texts if not t.strip())
    if blank and not OCR_AVAILABLE:
        log(f"  {blank} page(s) have no text and OCR is unavailable, so they were skipped")
    text = "".join(texts)

    tables_meta = []
    log("  Extracting tables…")
    try:
        tables = camelot.read_pdf(pdf_path, pages="1-end")
        tables.export(os.path.join(out_dir, "table.csv"), f="csv")
        for t in tables:
            name = f"table-page-{t.page}-table-{t.order}.csv"
            if os.path.exists(os.path.join(out_dir, name)):
                tables_meta.append({"file": name, "kind": "table", "page": int(t.page),
                                    "rows": int(t.shape[0]), "cols": int(t.shape[1])})
        log(f"  Found {tables.n} table(s)")
    except Exception as e:
        log(f"  Table extraction failed: {e}")

    # Scanned pages have no text layer for camelot to read, so write the tables
    # rebuilt from OCR instead (one CSV per table, numbered per page). They are
    # flagged "uncertain" in the file name and in the web UI.
    per_page = {}
    for page_no, rows in scanned_tables:
        per_page[page_no] = per_page.get(page_no, 0) + 1
        name = f"ocr-uncertain-page-{page_no}-table-{per_page[page_no]}.csv"
        pd.DataFrame(rows).to_csv(os.path.join(out_dir, name), header=False, index=False, encoding="utf-8")
        tables_meta.append({"file": name, "kind": "ocr", "page": page_no,
                            "rows": len(rows), "cols": len(rows[0])})
    if scanned_tables:
        log(f"  Rebuilt {len(scanned_tables)} table(s) from OCR on {len(per_page)} scanned page(s) (uncertain)")
    tick()

    log(f"  Searching {len(kwrs)} keyword(s)…")
    if advanced and not advanced_sc.model_loaded():
        log("  Loading AI model (the first run downloads it and can take a few minutes)…")
    df = keyword_table(text, kwrs, advanced, tick=tick, log=log, confidence=UNCERTAIN if ocr_pages else None)
    df.to_csv(os.path.join(out_dir, "keywords.csv"), index=False, encoding="utf-8")
    return {"text": text, "pages": len(texts), "ocr_pages": len(ocr_pages),
            "skipped_pages": blank if not OCR_AVAILABLE else 0, "tables": tables_meta}


# ---------------------------------------------------------------------- jobs

# Results live on the server only briefly: everything for a job (tables,
# keyword CSVs, extracted text) is deleted this long after processing ends,
# whether or not anyone looked at it. Adding keywords does not extend it.
JOB_TTL_SECONDS = 120
_jobs = {}
_jobs_lock = threading.Lock()
# Only one batch is processed at a time: the AI model and camelot are heavy,
# and parallel jobs would just slow each other down. Others wait as "queued".
_run_lock = threading.Lock()


class Job:
    def __init__(self, names, workdir=None, kwrs=()):
        self.id = uuid.uuid4().hex
        self.status = "queued"  # queued -> running -> done | error
        self.names = names
        self.workdir = workdir
        self.kwrs = list(kwrs)
        self.lines = []
        self.done = 0
        self.total = 1
        self.current = ""
        self.ok = 0
        self.failed = 0
        self.results = []       # one dict per uploaded PDF
        self.error = None
        self.expires_at = None  # set when processing ends
        self.gone = False       # files deleted
        self.lock = threading.Lock()       # progress/log
        self.edit_lock = threading.RLock()  # files on disk

    def log(self, msg):
        with self.lock:
            self.lines.append({"t": time.strftime("%H:%M:%S"), "msg": msg})

    def tick(self, n=1):
        with self.lock:
            self.done = min(self.done + n, self.total)

    def expires_in(self):
        return None if self.expires_at is None else max(0, int(self.expires_at - time.time() + 0.999))

    @property
    def out_dir(self):
        return os.path.join(self.workdir, "out")

    def text_path(self, folder):
        return os.path.join(self.workdir, "text", folder + ".txt")


def _unique(name, used):
    base, n = name, 2
    while name in used:
        name, n = f"{base}-{n}", n + 1
    used.add(name)
    return name


def _write_combined(job):
    """(Re)build all_keywords.csv from each PDF's keywords.csv (2+ PDFs only)."""
    path = os.path.join(job.out_dir, "all_keywords.csv")
    good = [r for r in job.results if r["ok"]]
    if len(good) < 2:
        if os.path.exists(path):
            os.remove(path)
        return
    frames = []
    for r in good:
        df = pd.read_csv(os.path.join(job.out_dir, r["folder"], "keywords.csv"), dtype=str, keep_default_na=False)
        df.insert(0, "File", r["name"])
        frames.append(df)
    _order(pd.concat(frames, ignore_index=True)).fillna("").to_csv(path, index=False, encoding="utf-8")


def run_job(job, files, advanced):
    """files: list of (display_name, saved_path)."""
    workdir = job.workdir
    try:
        with _run_lock:
            job.status = "running"
            n, kwrs = len(files), job.kwrs
            job.log(f"Starting: {n} PDF(s), {len(kwrs)} keyword(s)" + (", AI search on" if advanced else ""))
            # Progress units per file: one per page, one for tables, one for
            # the plain search, and one per keyword for the AI search.
            pages = []
            for _, path in files:
                try:
                    pages.append(len(PdfReader(path).pages))
                except Exception:
                    pages.append(0)
            units = [p + 2 + (len(kwrs) if advanced else 0) for p in pages]
            job.total = max(sum(units), 1)
            os.makedirs(os.path.join(workdir, "text"), exist_ok=True)

            used = set()
            for idx, ((name, path), unit) in enumerate(zip(files, units), start=1):
                job.current = f"{idx} of {n}: {name}"
                job.log(f"[{idx}/{n}] {name}")
                folder = _unique(os.path.splitext(secure_filename(name))[0] or f"pdf{idx}", used)
                out_dir = os.path.join(job.out_dir, folder)
                os.makedirs(out_dir, exist_ok=True)
                before = job.done
                try:
                    info = process_pdf(path, out_dir, kwrs, advanced, job.log, job.tick)
                    with open(job.text_path(folder), "w", encoding="utf-8") as tf:
                        tf.write(info.pop("text"))
                    job.results.append({"name": name, "folder": folder, "ok": True,
                                        "uncertain": info["ocr_pages"] > 0, **info})
                    job.ok += 1
                    job.log("  Done")
                except Exception as e:
                    shutil.rmtree(out_dir, ignore_errors=True)
                    job.failed += 1
                    job.results.append({"name": name, "folder": None, "ok": False, "error": str(e)})
                    job.log(f"  FAILED: {e}")
                finally:
                    try:
                        os.remove(path)  # the upload itself is no longer needed
                    except OSError:
                        pass
                # Keep the bar honest even when a file ends early.
                job.tick(max(0, before + unit - job.done))

            if job.ok == 0:
                raise RuntimeError("None of the PDFs could be processed.")

            _write_combined(job)
            failures = [r for r in job.results if not r["ok"]]
            if failures:
                with open(os.path.join(job.out_dir, "errors.txt"), "w", encoding="utf-8") as ef:
                    ef.writelines(f"{r['name']}: {r['error']}\n" for r in failures)

            job.done = job.total
            job.current = ""
            job.expires_at = time.time() + JOB_TTL_SECONDS
            job.log(f"Finished: {job.ok} succeeded, {job.failed} failed. "
                    f"Results are kept for {JOB_TTL_SECONDS // 60} min, then deleted.")
            job.status = "done"
    except Exception as e:
        job.error = str(e)
        job.log(f"Stopped: {e}")
        job.expires_at = time.time() + JOB_TTL_SECONDS
        job.status = "error"
        _delete_job_files(job)


def _delete_job_files(job):
    with job.edit_lock:
        # camelot (via pdfminer) can keep a file handle open until garbage
        # collected, which blocks deleting the folder on Windows.
        gc.collect()
        if job.workdir:
            shutil.rmtree(job.workdir, ignore_errors=True)
        job.gone = True


def _reap_expired():
    now = time.time()
    with _jobs_lock:
        dead = [j for j in _jobs.values() if j.expires_at is not None and j.expires_at <= now]
        for j in dead:
            del _jobs[j.id]
    for j in dead:
        _delete_job_files(j)


def _reaper_loop():
    while True:
        time.sleep(5)
        try:
            _reap_expired()
        except Exception as e:
            print(f"reaper error: {e}")


def _sweep_stale_dirs(max_age=3600):
    """Remove job folders left behind by a previous run that was killed."""
    for d in glob.glob(os.path.join(tempfile.gettempdir(), "hpcl_*")):
        try:
            if time.time() - os.path.getmtime(d) > max_age:
                shutil.rmtree(d, ignore_errors=True)
        except OSError:
            pass


def add_keywords(job, new, advanced):
    """Search extra keywords in every processed PDF and append the rows to
    each keywords.csv (and all_keywords.csv). Returns (added, skipped)."""
    with job.edit_lock:
        if job.gone:
            raise LookupError("expired")
        have = {k.lower() for k in job.kwrs}
        fresh, skipped = [], []
        for k in new:
            (skipped if k.lower() in have or k in fresh else fresh).append(k)
        if not fresh:
            return [], skipped
        for r in job.results:
            if not r["ok"]:
                continue
            with open(job.text_path(r["folder"]), encoding="utf-8") as tf:
                text = tf.read()
            df_new = keyword_table(text, fresh, advanced, confidence=UNCERTAIN if r["uncertain"] else None)
            path = os.path.join(job.out_dir, r["folder"], "keywords.csv")
            old = pd.read_csv(path, dtype=str, keep_default_na=False)
            _order(pd.concat([old, df_new], ignore_index=True)).fillna("").to_csv(path, index=False, encoding="utf-8")
        _write_combined(job)
        job.kwrs += fresh
        return fresh, skipped


# ----------------------------------------------------------------------- app

app = Flask(__name__)
_sweep_stale_dirs()
threading.Thread(target=_reaper_loop, daemon=True).start()


@app.route("/")
def main():
    return render_template("index.html", ocr_available=OCR_AVAILABLE, ocr_missing=OCR_MISSING,
                           ttl_seconds=JOB_TTL_SECONDS)


def _bad(msg, code=400):
    return jsonify(error=msg), code


def _parse_keywords(raw):
    seen, out = set(), []
    for k in (raw or "").split(","):
        k = k.strip()
        if k and k.lower() not in seen:
            seen.add(k.lower())
            out.append(k)
    return out


@app.route("/jobs", methods=["POST"])
def create_job():
    uploads = [f for f in request.files.getlist("files") if f and f.filename]
    if not uploads:
        return _bad("Please choose at least one PDF file.")
    pdfs = [f for f in uploads if f.filename.lower().endswith(".pdf")]
    if not pdfs:
        return _bad("Only PDF files are supported.")

    kwrs = _parse_keywords(request.form.get("keywords_l"))
    if not kwrs:
        return _bad("Please enter at least one keyword.")
    advanced = request.form.get("keywords_a") is not None

    # Save uploads now: the request's file streams close when it returns.
    workdir = tempfile.mkdtemp(prefix="hpcl_")
    files = []
    for i, f in enumerate(pdfs):
        path = os.path.join(workdir, f"in_{i}.pdf")
        f.save(path)
        files.append((f.filename, path))

    job = Job([n for n, _ in files], workdir=workdir, kwrs=kwrs)
    job.log(f"Received {len(files)} PDF(s)" + (f" ({len(uploads) - len(pdfs)} non-PDF skipped)" if len(uploads) > len(pdfs) else ""))
    with _jobs_lock:
        _jobs[job.id] = job
    threading.Thread(target=run_job, args=(job, files, advanced), daemon=True).start()
    return jsonify(id=job.id)


def _job_or_404(job_id):
    return _jobs.get(job_id)


_GONE = "These results have expired and been deleted from the server."


@app.route("/jobs/<job_id>")
def job_status(job_id):
    job = _job_or_404(job_id)
    if job is None:
        return _bad(_GONE, 404)
    since = request.args.get("since", default=0, type=int)
    with job.lock:
        lines = job.lines[since:]
        nxt = len(job.lines)
        done, total = job.done, job.total
    return jsonify(
        status=job.status, done=done, total=total, current=job.current, log=lines, next=nxt,
        ok=job.ok, failed=job.failed, error=job.error, expires_in=job.expires_in(),
    )


def _public_result(r):
    if not r["ok"]:
        return {"name": r["name"], "ok": False, "error": r["error"]}
    return {"name": r["name"], "ok": True, "folder": r["folder"], "uncertain": r["uncertain"],
            "pages": r["pages"], "ocr_pages": r["ocr_pages"], "skipped_pages": r["skipped_pages"],
            "tables": r["tables"]}


def _list_files(job):
    """Relative paths (forward slashes) of every output file."""
    out = []
    for dirpath, _, names in os.walk(job.out_dir):
        for fn in names:
            out.append(os.path.relpath(os.path.join(dirpath, fn), job.out_dir).replace(os.sep, "/"))
    return sorted(out)


@app.route("/jobs/<job_id>/results")
def job_results(job_id):
    job = _job_or_404(job_id)
    if job is None or job.gone:
        return _bad(_GONE, 404)
    if job.status != "done":
        return _bad("Results are not ready yet.", 409)
    with job.edit_lock:
        combined = os.path.exists(os.path.join(job.out_dir, "all_keywords.csv"))
        return jsonify(
            expires_in=job.expires_in(), ttl=JOB_TTL_SECONDS, keywords=job.kwrs, combined=combined,
            files=[_public_result(r) for r in job.results], ocr_note=OCR_NOTE,
        )


@app.route("/jobs/<job_id>/csv")
def job_csv(job_id):
    """Preview (default) or download one output CSV. `path` must be one of the
    job's own output files, so it can't reach anything else on the server."""
    job = _job_or_404(job_id)
    if job is None or job.gone:
        return _bad(_GONE, 404)
    rel = request.args.get("path", "")
    with job.edit_lock:
        if rel not in _list_files(job):
            return _bad("No such file.", 404)
        full = os.path.join(job.out_dir, *rel.split("/"))
        if request.args.get("download"):
            with open(full, "rb") as fh:
                data = fh.read()
            return send_file(io.BytesIO(data), as_attachment=True, download_name=rel.replace("/", "-"),
                             mimetype="text/csv")
        limit = request.args.get("limit", default=300, type=int)
        has_header = os.path.basename(rel) in ("keywords.csv", "all_keywords.csv")
        try:
            df = pd.read_csv(full, header=0 if has_header else None, dtype=str, keep_default_na=False)
        except pd.errors.EmptyDataError:
            df = pd.DataFrame()
        return jsonify(
            header=[str(c) for c in df.columns] if has_header else None,
            rows=df.head(limit).values.tolist(), total=len(df), expires_in=job.expires_in(),
        )


@app.route("/jobs/<job_id>/keywords", methods=["POST"])
def job_add_keywords(job_id):
    job = _job_or_404(job_id)
    if job is None or job.gone:
        return _bad(_GONE, 404)
    if job.status != "done":
        return _bad("Results are not ready yet.", 409)
    new = _parse_keywords(request.form.get("keywords_l"))
    if not new:
        return _bad("Please enter at least one keyword.")
    advanced = request.form.get("keywords_a") is not None
    got_lock = False
    try:
        if advanced:  # the AI model is shared with running batches
            got_lock = _run_lock.acquire(timeout=60)
            if not got_lock:
                return _bad("The server is busy with another batch. Try again in a moment.", 503)
        added, skipped = add_keywords(job, new, advanced)
    except LookupError:
        return _bad(_GONE, 404)
    finally:
        if got_lock:
            _run_lock.release()
    return jsonify(added=added, skipped=skipped)


@app.route("/jobs/<job_id>/download")
def job_download(job_id):
    job = _job_or_404(job_id)
    if job is None or job.gone:
        return _bad(_GONE, 404)
    if job.status != "done":
        return _bad("Results are not ready yet.", 409)
    buf = io.BytesIO()
    with job.edit_lock, zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for rel in _list_files(job):
            z.write(os.path.join(job.out_dir, *rel.split("/")), rel)
    buf.seek(0)
    return send_file(buf, as_attachment=True, download_name="out.zip", mimetype="application/zip")


# ------------------------------------------------------------------- metrics

psutil.cpu_percent(interval=None)  # prime the counter so later calls are meaningful
_gpu_cache = {"t": 0.0, "value": None}


def _gpu_stats():
    """GPU stats via nvidia-smi (no extra Python deps), cached for 2s so many
    open browser tabs don't each spawn a subprocess. None if no NVIDIA GPU."""
    now = time.time()
    if now - _gpu_cache["t"] < 2:
        return _gpu_cache["value"]
    value = None
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=3, check=True,
        ).stdout.strip().splitlines()[0]
        name, util, used, total, temp = [x.strip() for x in out.split(",")]
        value = {"name": name, "util": float(util), "mem_used": float(used) / 1024,
                 "mem_total": float(total) / 1024, "temp": float(temp)}
    except Exception:
        value = None
    _gpu_cache.update(t=now, value=value)
    return value


@app.route("/metrics")
def metrics():
    mem = psutil.virtual_memory()
    with _jobs_lock:
        statuses = [j.status for j in _jobs.values()]
    return jsonify(
        cpu=psutil.cpu_percent(interval=None),
        cpu_cores=psutil.cpu_count(logical=True),
        mem_percent=mem.percent,
        mem_used=mem.used / 1024 ** 3,
        mem_total=mem.total / 1024 ** 3,
        gpu=_gpu_stats(),
        jobs_running=statuses.count("running"),
        jobs_queued=statuses.count("queued"),
        model_loaded=advanced_sc.model_loaded(),
        model_name=advanced_sc._model_name(),
    )


if __name__ == "__main__":
    app.run(debug=False)
