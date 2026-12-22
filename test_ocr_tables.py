import ocr_tables as o

H = 20  # word height in the synthetic page


def _page(rows, col_x, y0=100, line_h=40):
    """Build pytesseract-style image_to_data output from rows of cell strings,
    placing each cell's words (10px per char, 12px between words) at col_x."""
    data = {k: [] for k in ("text", "conf", "left", "top", "width", "height")}
    for r, row in enumerate(rows):
        for c, cell in enumerate(row):
            x = col_x[c]
            for word in cell.split():
                w = 10 * len(word)
                for k, v in zip(("text", "conf", "left", "top", "width", "height"),
                                (word, "96", x, y0 + r * line_h, w, H)):
                    data[k].append(v)
                x += w + 12
    return data


COLS = [50, 300, 450, 600]


def test_rebuilds_columns_and_rows():
    rows = [
        ["Location", "LL Film", "HD Raffia", "PP Film"],
        ["Guwahati", "82257", "101170", "76863"],
        ["New Delhi", "81475", "98933", "76037"],
        ["Kolkata", "82254", "101979", "79407"],
    ]
    text, tables = o.parse_page(_page(rows, COLS))
    assert len(tables) == 1
    assert tables[0] == rows
    assert "Guwahati 82257 101170 76863" in text


def test_missing_cell_keeps_alignment():
    rows = [
        ["Location", "LL Film", "HD Raffia", "PP Film"],
        ["Guwahati", "82257", "101170", "76863"],
        ["Imphal", "82254", "", "79407"],
        ["Kolkata", "81475", "98933", "76037"],
    ]
    tables = o.parse_page(_page(rows, COLS))[1]
    assert tables[0][2] == ["Imphal", "82254", "", "79407"]


def test_prose_is_not_a_table():
    data = _page([[" ".join(["lorem ipsum dolor sit amet consectetur"] * 2)] for _ in range(6)], [50])
    text, tables = o.parse_page(data)
    assert tables == []
    assert "lorem ipsum" in text


def test_low_confidence_words_and_rules_are_dropped():
    rows = [["a1", "b1", "c1"], ["a2", "b2", "c2"]]
    data = _page(rows, [50, 300, 550])
    for k, v in (("text", "|"), ("conf", "95"), ("left", 280), ("top", 100), ("width", 5), ("height", H)):
        data[k].append(v)
    for k, v in (("text", "junk"), ("conf", "5"), ("left", 700), ("top", 100), ("width", 40), ("height", H)):
        data[k].append(v)
    tables = o.parse_page(data)[1]
    assert tables == [rows]


def test_remove_table_lines_erases_rules_but_keeps_text():
    np = __import__("pytest").importorskip("numpy")
    cv2 = __import__("pytest").importorskip("cv2")
    from PIL import Image
    img = np.full((400, 600, 3), 255, np.uint8)
    cv2.line(img, (0, 200), (599, 200), (0, 0, 0), 2)    # horizontal rule
    cv2.line(img, (300, 0), (300, 399), (0, 0, 0), 2)    # vertical rule
    cv2.putText(img, "Abc", (40, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 3)
    out = np.array(o.remove_table_lines(Image.fromarray(img)))
    assert out[200, 100] == 255 and out[100, 300] == 255   # rules gone
    assert (out[60:110, 40:140] < 128).any()                # text remains
