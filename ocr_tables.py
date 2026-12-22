"""Rebuild tables from OCR output.

camelot only works on PDFs with a real text layer, so scanned pages yield no
tables. Given the word boxes Tesseract reports for a page (pytesseract's
``image_to_data``), this groups words into lines, finds runs of lines that
look tabular (several cells separated by wide gaps) and splits each run into
columns using the vertical whitespace gutters shared by all its rows.

Everything here is pure Python on word boxes, so it can be tested without
Tesseract installed.
"""
from statistics import median

MIN_CONF = 30           # drop words Tesseract itself is unsure about
MIN_COLS = 3            # a table row has at least this many cells
MIN_ROWS = 2            # and a table at least this many such rows
MAX_ROW_GAP = 2         # lines allowed between two table rows (sparse rows)
CELL_GAP = 1.5          # horizontal gap (in line heights) that separates two cells
GUTTER = 0.4            # whitespace (in line heights) that separates two columns
OCCUPIED = 0.15         # share of rows that must have a word at an x for it to count


def remove_table_lines(img):
    """Whiten ruled table borders in a PIL image.

    Gridlines confuse Tesseract (it reads them as '|' and '_' and merges
    neighbouring rows), so erase long horizontal/vertical strokes first.
    Returns a new PIL image.
    """
    import cv2
    import numpy as np
    from PIL import Image

    gray = cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2GRAY)
    binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 15, 10)
    h, w = binary.shape
    lines = np.zeros_like(binary)
    for kernel in (cv2.getStructuringElement(cv2.MORPH_RECT, (max(w // 30, 25), 1)),
                   cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(h // 30, 25)))):
        lines = cv2.bitwise_or(lines, cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel))
    lines = cv2.dilate(lines, np.ones((3, 3), np.uint8))
    cleaned = gray.copy()
    cleaned[lines > 0] = 255
    return Image.fromarray(cleaned)


def words_from_data(data):
    """Turn pytesseract's image_to_data dict into a list of word dicts."""
    words = []
    for i, text in enumerate(data["text"]):
        text = (text or "").strip()
        try:
            conf = float(data["conf"][i])
        except (TypeError, ValueError):
            conf = -1
        if not text or conf < MIN_CONF:
            continue
        words.append({
            "text": text,
            "x0": int(data["left"][i]),
            "x1": int(data["left"][i]) + int(data["width"][i]),
            "y0": int(data["top"][i]),
            "y1": int(data["top"][i]) + int(data["height"][i]),
        })
    return words


def group_lines(words):
    """Cluster words into text lines (top to bottom), each sorted left to right."""
    if not words:
        return [], 0
    h = median(w["y1"] - w["y0"] for w in words) or 1
    lines = []
    for w in sorted(words, key=lambda w: (w["y0"] + w["y1"]) / 2):
        yc = (w["y0"] + w["y1"]) / 2
        if lines and abs(yc - lines[-1]["yc"]) <= 0.6 * h:
            ln = lines[-1]
            ln["words"].append(w)
            ln["yc"] = sum((x["y0"] + x["y1"]) / 2 for x in ln["words"]) / len(ln["words"])
        else:
            lines.append({"yc": yc, "words": [w]})
    for ln in lines:
        ln["words"].sort(key=lambda w: w["x0"])
    return [ln["words"] for ln in lines], h


def lines_to_text(lines):
    return "\n".join(" ".join(w["text"] for w in ln) for ln in lines)


def _cell_count(line, h):
    """Number of cells in a line: words split wherever the gap is wide."""
    n = 1
    for a, b in zip(line, line[1:]):
        if b["x0"] - a["x1"] > CELL_GAP * h:
            n += 1
    return n


def _gutters(rows, h):
    """Column bands: x ranges that words occupy, separated by whitespace gutters.

    Only genuinely tabular rows define the bands, so a full-width title or a
    note inside the block can't bridge the gutters between real columns. A
    pixel column counts as "occupied" only if enough rows have a word there,
    so the odd header word spilling across a gutter doesn't merge two columns.
    """
    tabular = [ln for ln in rows if _cell_count(ln, h) >= MIN_COLS] or rows
    x_min = min(w["x0"] for ln in tabular for w in ln)
    x_max = max(w["x1"] for ln in tabular for w in ln)
    cover = [0] * (x_max - x_min + 2)
    for ln in tabular:
        mark = set()
        for w in ln:
            mark.update(range(w["x0"] - x_min, w["x1"] - x_min + 1))
        for x in mark:
            cover[x] += 1
    need = max(1, int(OCCUPIED * len(tabular)))

    bands, start, last = [], None, None
    min_gap = GUTTER * h
    for x, c in enumerate(cover):
        if c >= need:
            if start is None:
                start = x
            elif x - last > min_gap:
                bands.append([start + x_min, last + x_min])
                start = x
            last = x
    if start is not None:
        bands.append([start + x_min, last + x_min])
    return bands


def _block_to_rows(block, h):
    bands = _gutters(block, h)
    table = []
    for ln in block:
        row = [[] for _ in bands]
        for w in ln:
            mid = (w["x0"] + w["x1"]) / 2
            for j, (a, b) in enumerate(bands):
                if a <= mid <= b:
                    row[j].append(w["text"])
                    break
        table.append([" ".join(c) for c in row])
    # drop columns that ended up empty everywhere
    keep = [j for j in range(len(bands)) if any(r[j] for r in table)]
    return [[r[j] for j in keep] for r in table]


def find_tables(lines, h):
    """Return a list of tables, each a list of rows (lists of cell strings)."""
    strong = [i for i, ln in enumerate(lines) if _cell_count(ln, h) >= MIN_COLS]
    runs, cur = [], []
    for i in strong:
        if cur and i - cur[-1] > MAX_ROW_GAP:
            runs.append(cur)
            cur = []
        cur.append(i)
    if cur:
        runs.append(cur)

    tables = []
    for run in runs:
        if len(run) < MIN_ROWS:
            continue
        block = lines[run[0]:run[-1] + 1]
        rows = _block_to_rows(block, h)
        if len(rows) >= MIN_ROWS and len(rows[0]) >= MIN_COLS:
            tables.append(rows)
    return tables


def parse_page(data):
    """image_to_data dict -> (page text, [tables])."""
    words = words_from_data(data)
    text = lines_to_text(group_lines(words)[0])
    # Stray rules/pipes/dashes are never cell content; keep them out of tables
    # (but in the plain text, where ':' '@' '/' etc. matter).
    lines, h = group_lines([w for w in words if any(ch.isalnum() for ch in w["text"])])
    return text, find_tables(lines, h)
