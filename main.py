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

def keyword_table(text, kwrs, advanced, tick=None, log=None):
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
    return pd.DataFrame(cols)


def process_pdf(pdf_path, out_dir, kwrs, advanced, log, tick):
    """Extract text, tables and keyword matches from one PDF into out_dir.
    Returns the keyword DataFrame. Raises ValueError if the PDF is unreadable."""
    def on_page(i, total, used_ocr, text):
        if used_ocr:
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

    log("  Extracting tables…")
    try:
        tables = camelot.read_pdf(pdf_path, pages="1-end")
        tables.export(os.path.join(out_dir, "table.csv"), f="csv")
        log(f"  Found {tables.n} table(s)")
    except Exception as e:
        log(f"  Table extraction failed: {e}")
    # Scanned pages have no text layer for camelot to read, so write the tables
    # rebuilt from OCR instead (one CSV per table, numbered per page).
    per_page = {}
    for page_no, rows in scanned_tables:
        per_page[page_no] = per_page.get(page_no, 0) + 1
        pd.DataFrame(rows).to_csv(
            os.path.join(out_dir, f"ocr-page-{page_no}-table-{per_page[page_no]}.csv"),
            header=False, index=False, encoding="utf-8",
        )
    if scanned_tables:
        log(f"  Rebuilt {len(scanned_tables)} table(s) from OCR on {len(per_page)} scanned page(s)")
    tick()

    log(f"  Searching {len(kwrs)} keyword(s)…")
    if advanced and not advanced_sc.model_loaded():
        log("  Loading AI model (the first run downloads it and can take a few minutes)…")
    df = keyword_table(text, kwrs, advanced, tick=tick, log=log)
    df.to_csv(os.path.join(out_dir, "keywords.csv"), index=False, encoding="utf-8")
    return df


# ---------------------------------------------------------------------- jobs

JOB_TTL_SECONDS = 3600
_jobs = {}
_jobs_lock = threading.Lock()
# Only one batch is processed at a time: the AI model and camelot are heavy,
# and parallel jobs would just slow each other down. Others wait as "queued".
_run_lock = threading.Lock()


class Job:
    def __init__(self, names):
        self.id = uuid.uuid4().hex
        self.status = "queued"  # queued -> running -> done | error
        self.names = names
        self.lines = []
        self.done = 0
        self.total = 1
        self.current = ""
        self.ok = 0
        self.failed = 0
        self.zip_bytes = None
        self.error = None
        self.created = time.time()
        self.lock = threading.Lock()

    def log(self, msg):
        with self.lock:
            self.lines.append({"t": time.strftime("%H:%M:%S"), "msg": msg})

    def tick(self, n=1):
        with self.lock:
            self.done = min(self.done + n, self.total)


def _unique(name, used):
    base, n = name, 2
    while name in used:
        name, n = f"{base}-{n}", n + 1
    used.add(name)
    return name


def run_job(job, files, kwrs, advanced, workdir):
    """files: list of (display_name, saved_path)."""
    try:
        with _run_lock:
            job.status = "running"
            n = len(files)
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

            used, results = set(), []
            for idx, ((name, path), unit) in enumerate(zip(files, units), start=1):
                job.current = f"{idx} of {n}: {name}"
                job.log(f"[{idx}/{n}] {name}")
                folder = _unique(os.path.splitext(secure_filename(name))[0] or f"pdf{idx}", used)
                out_dir = os.path.join(workdir, "out", folder)
                os.makedirs(out_dir, exist_ok=True)
                before = job.done
                try:
                    df = process_pdf(path, out_dir, kwrs, advanced, job.log, job.tick)
                    results.append((name, folder, df))
                    job.ok += 1
                    job.log("  Done")
                except Exception as e:
                    shutil.rmtree(out_dir, ignore_errors=True)
                    job.failed += 1
                    results.append((name, None, str(e)))
                    job.log(f"  FAILED: {e}")
                # Keep the bar honest even when a file ends early.
                job.tick(max(0, before + unit - job.done))

            if job.ok == 0:
                raise RuntimeError("None of the PDFs could be processed.")

            job.current = "Building download"
            job.log("Building out.zip…")
            good = [(nm, folder, df) for nm, folder, df in results if folder]
            if len(good) > 1:
                combined = pd.concat(
                    [df.assign(File=nm)[["File"] + list(df.columns)] for nm, _, df in good], ignore_index=True
                )
                combined.to_csv(os.path.join(workdir, "out", "all_keywords.csv"), index=False, encoding="utf-8")
            failures = [(nm, err) for nm, folder, err in results if not folder]
            if failures:
                with open(os.path.join(workdir, "out", "errors.txt"), "w", encoding="utf-8") as ef:
                    ef.writelines(f"{nm}: {err}\n" for nm, err in failures)

            buf = io.BytesIO()
            root = os.path.join(workdir, "out")
            with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as z:
                for dirpath, _, names in os.walk(root):
                    for fn in names:
                        full = os.path.join(dirpath, fn)
                        z.write(full, os.path.relpath(full, root))
            job.zip_bytes = buf.getvalue()
            job.done = job.total
            job.current = ""
            job.log(f"Finished: {job.ok} succeeded, {job.failed} failed")
            job.status = "done"
    except Exception as e:
        job.error = str(e)
        job.log(f"Stopped: {e}")
        job.status = "error"
    finally:
        # camelot (via pdfminer) can keep a file handle open until garbage
        # collected, which blocks deleting the folder on Windows.
        gc.collect()
        shutil.rmtree(workdir, ignore_errors=True)


def _purge_old_jobs():
    cutoff = time.time() - JOB_TTL_SECONDS
    with _jobs_lock:
        for jid in [j for j, job in _jobs.items() if job.created < cutoff and job.status in ("done", "error")]:
            del _jobs[jid]


# ----------------------------------------------------------------------- app

app = Flask(__name__)


@app.route("/")
def main():
    return render_template("index.html", ocr_available=OCR_AVAILABLE, ocr_missing=OCR_MISSING)


def _bad(msg):
    return jsonify(error=msg), 400


@app.route("/jobs", methods=["POST"])
def create_job():
    uploads = [f for f in request.files.getlist("files") if f and f.filename]
    if not uploads:
        return _bad("Please choose at least one PDF file.")
    pdfs = [f for f in uploads if f.filename.lower().endswith(".pdf")]
    if not pdfs:
        return _bad("Only PDF files are supported.")

    kwrs = [k.strip() for k in request.form.get("keywords_l", "").split(",")]
    kwrs = [k for k in kwrs if k]
    if not kwrs:
        return _bad("Please enter at least one keyword.")
    advanced = request.form.get("keywords_a") is not None

    _purge_old_jobs()
    # Save uploads now: the request's file streams close when it returns.
    workdir = tempfile.mkdtemp(prefix="hpcl_")
    files = []
    for i, f in enumerate(pdfs):
        path = os.path.join(workdir, f"in_{i}.pdf")
        f.save(path)
        files.append((f.filename, path))

    job = Job([n for n, _ in files])
    job.log(f"Received {len(files)} PDF(s)" + (f" ({len(uploads) - len(pdfs)} non-PDF skipped)" if len(uploads) > len(pdfs) else ""))
    with _jobs_lock:
        _jobs[job.id] = job
    threading.Thread(target=run_job, args=(job, files, kwrs, advanced, workdir), daemon=True).start()
    return jsonify(id=job.id)


@app.route("/jobs/<job_id>")
def job_status(job_id):
    job = _jobs.get(job_id)
    if job is None:
        return jsonify(error="Unknown or expired job."), 404
    since = request.args.get("since", default=0, type=int)
    with job.lock:
        lines = job.lines[since:]
        nxt = len(job.lines)
        done, total = job.done, job.total
    return jsonify(
        status=job.status, done=done, total=total, current=job.current, log=lines, next=nxt,
        ok=job.ok, failed=job.failed, error=job.error,
    )


@app.route("/jobs/<job_id>/download")
def job_download(job_id):
    job = _jobs.get(job_id)
    if job is None or job.status != "done":
        return jsonify(error="Result not available."), 404
    return send_file(io.BytesIO(job.zip_bytes), as_attachment=True, download_name="out.zip", mimetype="application/zip")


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
