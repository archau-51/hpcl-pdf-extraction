# PDF Table and keyword extraction project

## Installation

1. Clone the repository and cd

   ```shell
   git clone https://github.com/archau-51/hpcl-pdf-extraction.git && cd hpcl-pdf-extraction
   ```

2. Install ghostscript from https://ghostscript.com/ and make sure it is on PATH

3. Install python dependencies (developed and tested on Python 3.12)

   ```shell
   pip install -r requirements.txt
   ```

   `pip` installs the CPU-only build of `torch` on Windows. For a faster Advanced Search on an NVIDIA GPU, replace it with a CUDA build (pick the index matching your driver at https://pytorch.org/get-started/locally/):

   ```shell
   pip install --force-reinstall --no-deps torch --index-url https://download.pytorch.org/whl/cu128
   ```

4. (Optional, for scanned/image-only PDFs) Install the OCR system dependencies:
   * [Tesseract OCR](https://github.com/tesseract-ocr/tesseract) - the OCR engine used by `pytesseract`.
   * [Poppler](https://poppler.freedesktop.org/) - provides `pdftoppm`/`pdftocairo`, used by `pdf2image` to rasterize pages for OCR. On Windows, grab a build from [oschwartz10612/poppler-windows](https://github.com/oschwartz10612/poppler-windows); on Debian/Ubuntu, `apt install poppler-utils`; on macOS, `brew install poppler`.

   Tesseract needs to be on `PATH`. Poppler can be on `PATH` too, or you can unpack it into the project folder (e.g. `poppler-26.09.0/`), where the app will find it automatically. If they aren't found, the app still runs - it just skips OCR for scanned pages with no extractable text and logs a message saying so.

## Usage

1. Run main.py

   ```shell
   python3 main.py
   ```

2. Go to http://127.0.0.1:5000 to access the webUI

   `main.py` serves on localhost only and has no authentication. To share it with a team from a central server, change the `host` in the `app.run(...)` call at the bottom of `main.py` (or run it under a proper WSGI server) and put it behind your own access control, since anyone who can reach it can upload PDFs and use the GPU.

## How it works

1. Choose one or more PDFs, enter comma-separated keywords, and optionally tick "Advanced search". The page shows whether OCR is available on the server.
2. Submitting starts a background job. The page polls it and shows a progress bar and live log (per-file and per-page steps, OCR use, table counts, AI keyword searches). Batches are processed one at a time, in order; a PDF that can't be read is logged and skipped, and the rest carry on.
3. Text is extracted page by page with `pypdf`. Pages with no extractable text (usually scanned pages) fall back to OCR (`pdf2image` + `pytesseract`) if the OCR dependencies are installed; otherwise that page is left blank and the log says so.
4. `camelot` extracts any tables into a CSV per table. It can't read scanned pages, so for pages that went through OCR the tables are rebuilt from Tesseract's word positions instead (`ocr_tables.py`): ruled borders are erased, words are grouped into lines, runs of multi-cell lines become tables, and columns are split on the whitespace gutters shared by the rows. These are saved as `ocr-uncertain-page-<n>-table-<k>.csv`. Accuracy depends on OCR quality, so expect the odd misread cell. Anything read by OCR is flagged as uncertain: the table files are named as above, a PDF with any OCR'd page gets a `Confidence` column ("OCR (uncertain)") in its `keywords.csv`, and the web UI shows an UNCERTAIN badge on those PDFs, tables and sheets.
5. For each keyword, `simple_sc.py` splits the text into sentences (NLTK) and returns every sentence containing it. If "Advanced Search" is ticked, `advanced_sc.py` also gathers the passages around each keyword (matching sentences plus one neighbour either side) and asks a small local instruction-tuned LLM (default `Qwen/Qwen2.5-1.5B-Instruct`) what the document says about it, adding the short answer as an extra column. Keywords that never appear get "Not mentioned in the document." without calling the model. The model is loaded once per process and reused; it runs on the GPU if `torch` can see one (about 1s per keyword on an RTX 3080), otherwise on CPU (roughly 5s per keyword). The first use downloads ~3 GB of weights from Hugging Face. Set `HPCL_LLM_MODEL` to use a different model (a Hugging Face id or a local folder), e.g. `Qwen/Qwen2.5-3B-Instruct`.
6. When processing finishes, the page becomes a results explorer: pick a PDF, preview any table or its `keywords.csv` in the browser, download single CSVs, or download everything as `out.zip` (a folder per PDF, plus `all_keywords.csv` for batches and `errors.txt` if any PDF failed). You can also type **more keywords** there (optionally with the AI summary): they are searched in every PDF's saved text and appended to each `keywords.csv` and to `all_keywords.csv`, with no need to re-upload.
7. Results are temporary. Everything for a job (tables, CSVs, extracted text) is deleted from the server **2 minutes** after processing ends, whether or not it was viewed; adding keywords does not extend this. The page shows a countdown. The uploaded PDFs themselves are deleted as soon as each one has been processed. Change `JOB_TTL_SECONDS` in `main.py` to adjust. Because results live in server memory and temp files, they don't survive a server restart (leftover temp folders are cleaned up on the next start).

The top of the page shows live server stats (CPU, memory, GPU utilisation/temperature and VRAM if an NVIDIA GPU with `nvidia-smi` is present, queued/running jobs, and whether the AI model is loaded), refreshed every 3 seconds from `/metrics`, so teammates can see how busy the shared server is before submitting.

## Testing

Unit tests cover `simple_sc.extract_info`, `advanced_sc.adv_extract` (with the LLM call mocked out, so no model download or network needed), the job, results, add-keywords and expiry endpoints in `main.py`, and the OCR table reconstruction.

```shell
pip install -r requirements-dev.txt
pytest
```
