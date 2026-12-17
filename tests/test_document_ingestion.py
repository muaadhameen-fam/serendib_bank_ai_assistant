
import csv
import json
import shutil

import pymupdf
import pytest

from scripts import ingest_documents as ingestion
from serendib_assistant.retrieval.chunks import (
    check_chunks,
    chunk_from_dict,
    load_chunks,
)


def sample_row(**overrides):
    row = {
        "document_id": "DOC-TEST-001",
        "institution": "Test Bank",
        "publisher": "Test Publisher",
        "document_title": "Test Document",
        "source_url": "https://example.com/test.pdf",
        "collection_date": "2026-12-16",
        "publication_date": "",
        "effective_date": "",
        "format": "pdf",
        "licence_or_terms": "Test only",
        "permission_status": "Pending verification",
        "local_path": "",
        "category": "credit_card",
        "document_status": "pending",
        "approval_status": "pending",
        "validation_status": "pending_review",
        "version": "1",
    }
    row.update(overrides)
    return row


def test_split_words_creates_chunks_with_overlap():
    text = " ".join(f"word{i}" for i in range(300))

    chunks = ingestion.split_words(text)

    assert len(chunks[0].split()) == ingestion.MAX_WORDS == 150
    overlap = ingestion.OVERLAP_WORDS
    assert chunks[0].split()[-overlap:] == chunks[1].split()[:overlap]


@pytest.mark.parametrize("count", [1, 59, 60, 150, 151, 200, 209, 210, 300, 777])
def test_split_words_has_no_tiny_last_piece_and_keeps_every_word(count):
    words = [f"w{i}" for i in range(count)]

    chunks = ingestion.split_words(" ".join(words))

    sizes = [len(chunk.split()) for chunk in chunks]
    assert max(sizes) < 180
    if len(chunks) > 1:
        assert min(sizes) >= ingestion.MIN_LAST_WORDS
    # The last chunk always ends with the last word, so nothing is lost.
    assert chunks[-1].split()[-1] == words[-1]


def test_split_words_joins_a_short_last_piece():
    text = " ".join(f"w{i}" for i in range(160))

    assert ingestion.split_words(text) == [text]


def test_split_words_handles_empty_text():
    assert ingestion.split_words("") == []


def test_make_chunk_does_not_auto_approve():
    chunk = ingestion.make_chunk(
        sample_row(),
        "Example extracted content",
        1,
        page=1,
        source_format="pdf",
    )

    assert chunk["extraction_status"] == "extracted"
    assert chunk["validation_status"] == "pending_review"
    assert chunk["approval_status"] == "pending"


def test_make_chunk_includes_required_metadata():
    chunk = ingestion.make_chunk(
        sample_row(),
        "Example content",
        1,
        page=2,
        source_format="pdf",
    )

    assert chunk["document_id"] == "DOC-TEST-001"
    assert chunk["page"] == 2
    assert chunk["format"] == "pdf"
    assert chunk["publisher"] == "Test Publisher"
    assert chunk["source_url"] == "https://example.com/test.pdf"


def test_extract_pdf_creates_chunks(tmp_path, monkeypatch):
    pdf_path = tmp_path / "sample.pdf"

    document = pymupdf.open()
    page = document.new_page()
    page.insert_text(
        (72, 72),
        "This is a sample banking document for extraction testing."
    )
    document.save(pdf_path)
    document.close()

    monkeypatch.setattr(
        ingestion,
        "find_pdf",
        lambda row: pdf_path,
    )

    chunks, digest, warnings = ingestion.extract_pdf(sample_row())

    assert chunks
    assert len(digest) == 64
    assert chunks[0]["format"] == "pdf"
    assert "sample banking document" in chunks[0]["text"]
    assert isinstance(warnings, list)


def test_extract_pdf_rejects_invalid_file(tmp_path, monkeypatch):
    invalid_pdf = tmp_path / "invalid.pdf"
    invalid_pdf.write_text("This is not a PDF.", encoding="utf-8")

    monkeypatch.setattr(
        ingestion,
        "find_pdf",
        lambda row: invalid_pdf,
    )

    with pytest.raises(ValueError, match="PDF signature"):
        ingestion.extract_pdf(sample_row())


def test_extract_pdf_reports_table_extraction_failure(
    tmp_path,
    monkeypatch,
):
    pdf_path = tmp_path / "table.pdf"

    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 72), "Banking document with a table.")
    document.save(pdf_path)
    document.close()

    class BrokenTablePage:
        def __init__(self, original_page):
            self.original_page = original_page

        def get_text(self, kind):
            return self.original_page.get_text(kind)

        def find_tables(self):
            raise RuntimeError("Simulated table extraction failure")

    class BrokenTableDocument:
        def __init__(self, original_document):
            self.original_document = original_document
            self.page_count = original_document.page_count
            self.is_encrypted = original_document.is_encrypted

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.original_document.close()

        def __iter__(self):
            for page in self.original_document:
                yield BrokenTablePage(page)

    original_open = ingestion.pymupdf.open

    def mocked_open(path):
        return BrokenTableDocument(original_open(path))

    monkeypatch.setattr(ingestion.pymupdf, "open", mocked_open)
    monkeypatch.setattr(ingestion, "find_pdf", lambda row: pdf_path)

    chunks, digest, warnings = ingestion.extract_pdf(sample_row())

    assert chunks
    assert any("table extraction failed" in warning for warning in warnings)


SAVED_PAGE = """<html><head><title>Card fees</title></head><body>
<nav>Home | About | Contact</nav>
<main>
  <h2>Fees</h2>
  <p>The annual fee is charged once a year.</p>
  <p>A late payment fee is charged when the minimum is not paid.</p>
  <ul><li>Fees are in LKR.<ul><li>Taxes are extra.</li></ul></li></ul>
  <table>
    <tr><th>Service</th><th>Fee</th></tr>
    <tr><td>PIN replacement</td><td>LKR 200</td></tr>
  </table>
  <h2>Card limits</h2>
  <p>The credit limit depends on income.</p>
</main>
<footer>Copyright</footer>
</body></html>"""


def saved_page_row(tmp_path, html=SAVED_PAGE, name="page.html"):
    path = tmp_path / name
    path.write_bytes(html.encode("utf-8"))
    return sample_row(format="html", local_path=str(path))


def test_extract_html_reads_the_saved_page_grouped_by_heading(tmp_path):
    chunks, digest, warnings = ingestion.extract_html(saved_page_row(tmp_path))

    by_section = {}
    for chunk in chunks:
        by_section.setdefault((chunk["section"], chunk["content_type"]), []).append(
            chunk["text"]
        )
    fees_text = by_section[("Fees", "text")]
    assert len(fees_text) == 1  # three short paragraphs, one chunk
    assert "annual fee" in fees_text[0] and "late payment" in fees_text[0]
    assert fees_text[0].count("Taxes are extra.") == 1  # nested list item once
    assert "PIN replacement" not in fees_text[0]  # table text is not repeated
    assert by_section[("Fees", "table")] == [
        "Service | Fee\nPIN replacement | LKR 200"
    ]
    assert by_section[("Card limits", "text")] == [
        "The credit limit depends on income."
    ]
    assert all("Home | About" not in chunk["text"] for chunk in chunks)
    assert chunks[0]["format"] == "html"
    assert digest == ingestion.sha256_bytes(SAVED_PAGE.encode("utf-8"))
    assert warnings == []


def test_extract_html_needs_a_saved_html_file(tmp_path):
    with pytest.raises(ValueError, match="set local_path"):
        ingestion.extract_html(sample_row(format="html", local_path=""))

    with pytest.raises(ValueError, match="saved .html file"):
        ingestion.extract_html(saved_page_row(tmp_path, name="page.pdf"))


def test_pdf_chunk_ids_restart_on_every_page(tmp_path, monkeypatch):
    pdf = tmp_path / "two_pages.pdf"
    long_text = " ".join(f"word{i}" for i in range(400))
    with pymupdf.open() as document:
        for _ in range(2):
            page = document.new_page()
            page.insert_textbox(pymupdf.Rect(36, 36, 576, 800), long_text,
                                fontsize=7)
        document.save(pdf)
    monkeypatch.setattr(ingestion, "find_pdf", lambda row: pdf)

    chunks, _, _ = ingestion.extract_pdf(sample_row())

    ids = [chunk["chunk_id"] for chunk in chunks]
    assert ids[0] == "DOC-TEST-001-p1-c001"
    assert "DOC-TEST-001-p2-c001" in ids
    assert len(ids) == len(set(ids))


def test_sha256_duplicate_detection():
    first = ingestion.sha256_bytes(b"same document")
    second = ingestion.sha256_bytes(b"same document")
    different = ingestion.sha256_bytes(b"different document")

    assert first == second
    assert first != different


def test_second_copy_of_the_same_pdf_needs_review(tmp_path, monkeypatch):
    monkeypatch.setattr(ingestion, "ocr_page", lambda page: "")  # short page
    first = tmp_path / "tariff.pdf"
    second = tmp_path / "tariff_copy.pdf"
    make_pdf(first, "PIN replacement fee LKR 200 per request.")
    shutil.copy(first, second)
    register = tmp_path / "register.csv"
    write_register(register, [
        approved_row(document_id="DOC-A", local_path=str(first)),
        approved_row(document_id="DOC-B", local_path=str(second)),
    ])
    output = tmp_path / "chunks.jsonl"
    report = tmp_path / "report.txt"

    code = ingestion.main([
        "--register", str(register),
        "--output", str(output),
        "--report", str(report),
    ])

    assert code == 0
    lines = report.read_text(encoding="utf-8").splitlines()
    assert lines[0].startswith("ACCEPTED DOC-A")
    assert lines[1].startswith("NEEDS_REVIEW DOC-B: exact duplicate of DOC-A")
    # The same text must not be in the search twice.
    assert {chunk.document_id for chunk in load_chunks(output)} == {"DOC-A"}


def test_read_register_rejects_duplicate_ids(tmp_path, monkeypatch):
    register = tmp_path / "source_register.csv"

    headers = list(sample_row().keys())

    with register.open("w", encoding="utf-8", newline="") as handle:
        import csv

        writer = csv.DictWriter(handle, fieldnames=headers)
        writer.writeheader()

        row = sample_row()
        writer.writerow(row)
        writer.writerow(row)

    monkeypatch.setattr(ingestion, "REGISTER", register)

    with pytest.raises(ValueError, match="Duplicate document_id"):
        ingestion.read_register()


def test_write_jsonl_creates_valid_json(tmp_path):
    output = tmp_path / "chunks.jsonl"

    chunk = {
        "document_id": "DOC-TEST-001",
        "text": "Test content",
    }

    ingestion.write_jsonl(output, [chunk])

    with output.open(encoding="utf-8") as handle:
        saved = json.loads(handle.readline())

    assert saved == chunk


def test_empty_inventory_is_not_success(tmp_path, monkeypatch):
    monkeypatch.setattr(ingestion, "REGISTER", tmp_path / "missing.csv")

    with pytest.raises(FileNotFoundError):
        ingestion.read_register()

# ---- Register gate -------------------------------------------------------


def approved_row(**overrides):
    """A register row that passes every check of the gate."""
    row = sample_row(
        permission_status="Reuse permitted",
        document_status="accepted",
        validation_status="validated",
        approval_status="approved",
    )
    row.update(overrides)
    return row


def write_register(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(approved_row()))
        writer.writeheader()
        writer.writerows(rows)


def make_pdf(path, text):
    with pymupdf.open() as document:
        page = document.new_page()
        page.insert_text((72, 72), text)
        document.save(path)


def test_register_problems_is_empty_for_a_complete_row():
    assert ingestion.register_problems(approved_row()) == []


@pytest.mark.parametrize(
    "field", ["document_title", "publisher", "source_url", "institution"]
)
def test_register_problems_finds_empty_required_field(field):
    problems = ingestion.register_problems(approved_row(**{field: "  "}))

    assert f"{field} is empty" in problems


def test_register_problems_rejects_category_outside_the_agreed_list():
    problems = ingestion.register_problems(approved_row(category="Savings"))

    assert any(problem.startswith("category 'Savings'") for problem in problems)


def test_register_problems_rejects_unknown_status_and_bad_date():
    row = approved_row(
        document_status="Pending verification",
        effective_date="01/06/2026",
    )

    problems = ingestion.register_problems(row)

    assert len(problems) == 2
    assert any("document_status" in problem for problem in problems)
    assert any("effective_date" in problem for problem in problems)


@pytest.mark.parametrize("status", ["accepted", "accepted_after_ocr", "Accepted"])
def test_gate_lets_an_approved_row_through(status):
    assert ingestion.gate(approved_row(document_status=status)) == ("", "")


@pytest.mark.parametrize("permission", ["Reuse permitted", "Reference only"])
def test_gate_allows_the_permissions_the_team_agreed(permission):
    # Team decision 17 Dec 2026: "Reference only" may be indexed for the demo.
    assert ingestion.gate(approved_row(permission_status=permission)) == ("", "")


@pytest.mark.parametrize(
    ("overrides", "label"),
    [
        ({"permission_status": "Permission required"}, ingestion.SKIPPED),
        ({"permission_status": "Excluded"}, ingestion.SKIPPED),
        ({"permission_status": ""}, ingestion.SKIPPED),
        ({"permission_status": "Pending verification"}, ingestion.SKIPPED),
        ({"document_status": "rejected"}, ingestion.SKIPPED),
        ({"approval_status": "rejected"}, ingestion.SKIPPED),
        ({"publisher": ""}, ingestion.NEEDS_REVIEW),
        ({"category": ""}, ingestion.NEEDS_REVIEW),
        ({"document_status": "needs_review"}, ingestion.NEEDS_REVIEW),
        ({"validation_status": "pending_review"}, ingestion.NEEDS_REVIEW),
        ({"approval_status": ""}, ingestion.NEEDS_REVIEW),
    ],
)
def test_gate_blocks_rows_that_are_not_ready(overrides, label):
    found, reason = ingestion.gate(approved_row(**overrides))

    assert found == label
    assert reason


def test_main_writes_one_report_line_per_document(tmp_path, monkeypatch):
    monkeypatch.setattr(ingestion, "ocr_page", lambda page: "")  # short page
    pdf = tmp_path / "fees.pdf"
    make_pdf(pdf, "PIN replacement fee LKR 200 per request.")
    register = tmp_path / "register.csv"
    write_register(register, [
        approved_row(document_id="DOC-A", local_path=str(pdf)),
        approved_row(document_id="DOC-B", permission_status="Permission required"),
        approved_row(document_id="DOC-C", publisher=""),
        approved_row(
            document_id="DOC-D", local_path=str(tmp_path / "missing.pdf")
        ),
    ])
    output = tmp_path / "out" / "chunks.jsonl"
    report = tmp_path / "out" / "report.txt"

    code = ingestion.main([
        "--register", str(register),
        "--output", str(output),
        "--report", str(report),
    ])

    assert code == 1  # DOC-D failed, but the chunks of DOC-A are still written
    lines = report.read_text(encoding="utf-8").splitlines()
    assert lines[0].startswith("ACCEPTED DOC-A")
    assert lines[1].startswith("SKIPPED DOC-B")
    assert lines[2].startswith("NEEDS_REVIEW DOC-C: publisher is empty")
    assert lines[3].startswith("FAILED DOC-D")
    assert "accepted 1 | skipped 1 | needs review 1 | failed 1" in lines[5]
    # Only the accepted document is written, and the search loader reads it.
    chunks = load_chunks(output)
    assert {chunk.document_id for chunk in chunks} == {"DOC-A"}


def test_blocked_rows_are_not_a_failed_run(tmp_path, monkeypatch):
    # SKIPPED and NEEDS_REVIEW are normal: the register asked for them.
    monkeypatch.setattr(ingestion, "ocr_page", lambda page: "")  # short page
    pdf = tmp_path / "fees.pdf"
    make_pdf(pdf, "PIN replacement fee LKR 200 per request.")
    register = tmp_path / "register.csv"
    write_register(register, [
        approved_row(document_id="DOC-A", local_path=str(pdf)),
        approved_row(document_id="DOC-B", permission_status="Excluded"),
        approved_row(document_id="DOC-C", publisher=""),
    ])

    code = ingestion.main([
        "--register", str(register),
        "--output", str(tmp_path / "chunks.jsonl"),
        "--report", str(tmp_path / "report.txt"),
    ])

    assert code == 0


@pytest.mark.parametrize(
    ("document_status", "label"),
    [("accepted", "NEEDS_REVIEW"), ("accepted_after_ocr", "ACCEPTED")],
)
def test_main_needs_accepted_after_ocr_for_ocr_pages(
    tmp_path, monkeypatch, document_status, label
):
    def fake_extract_pdf(row):
        chunk = ingestion.make_chunk(
            row, "Text read by OCR.", 1, page=1, source_format="pdf",
            extraction_method="tesseract_ocr",
        )
        return [chunk], "a" * 64, []

    monkeypatch.setattr(ingestion, "extract_pdf", fake_extract_pdf)
    register = tmp_path / "register.csv"
    write_register(register, [approved_row(document_status=document_status)])
    report = tmp_path / "report.txt"

    ingestion.main([
        "--register", str(register),
        "--output", str(tmp_path / "chunks.jsonl"),
        "--report", str(report),
    ])

    assert report.read_text(encoding="utf-8").startswith(label)


def test_check_register_lists_problems_and_writes_nothing(tmp_path, capsys):
    register = tmp_path / "register.csv"
    write_register(register, [
        approved_row(document_id="DOC-A"),
        approved_row(document_id="DOC-B", institution="CBSL", category=""),
    ])
    output = tmp_path / "chunks.jsonl"

    code = ingestion.main([
        "--register", str(register),
        "--output", str(output),
        "--check-register",
    ])

    printed = capsys.readouterr().out
    assert code == 1
    assert "DOC-A: READY" in printed
    assert "DOC-B: NEEDS_REVIEW - category ''" in printed
    assert "CBSL" in printed
    assert "2 rows: 1 ready to ingest, 1 with problems." in printed
    assert not output.exists()


# ---- Blank and scanned pages ----------------------------------------------


def make_pages(path, texts):
    """Make a PDF with one page per text. An empty text gives a blank page."""
    with pymupdf.open() as document:
        for text in texts:
            page = document.new_page()
            if text:
                page.insert_text((72, 72), text)
        document.save(path)


def extract_with_fake_ocr(tmp_path, monkeypatch, texts, fake_ocr):
    pdf = tmp_path / "pages.pdf"
    make_pages(pdf, texts)
    monkeypatch.setattr(ingestion, "find_pdf", lambda row: pdf)
    monkeypatch.setattr(ingestion, "ocr_page", fake_ocr)
    return ingestion.extract_pdf(sample_row())


def test_blank_page_is_skipped_and_the_rest_is_kept(tmp_path, monkeypatch):
    chunks, _, warnings = extract_with_fake_ocr(
        tmp_path, monkeypatch,
        ["Page one text.", "", "Page three text."],
        lambda page: "",
    )

    assert [chunk["page"] for chunk in chunks] == [1, 3]
    assert any(warning.startswith("Page 2: no text") for warning in warnings)


def test_document_fails_only_when_no_page_has_text(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="No text found on any page"):
        extract_with_fake_ocr(tmp_path, monkeypatch, ["", ""], lambda page: "")


def test_ocr_failure_skips_that_page_with_a_warning(tmp_path, monkeypatch):
    def broken_ocr(page):
        raise RuntimeError("tesseract is not installed")

    chunks, _, warnings = extract_with_fake_ocr(
        tmp_path, monkeypatch, ["Page one text.", ""], broken_ocr
    )

    assert [chunk["page"] for chunk in chunks] == [1]
    assert any("OCR failed (tesseract is not installed)" in w for w in warnings)


def test_scanned_page_is_read_with_ocr_and_marked(tmp_path, monkeypatch):
    chunks, _, warnings = extract_with_fake_ocr(
        tmp_path, monkeypatch,
        ["", "Normal page."],
        lambda page: "Scanned fee table text",
    )

    assert chunks[0]["page"] == 1
    assert chunks[0]["extraction_method"] == "tesseract_ocr"
    assert chunks[1]["extraction_method"] == "native_text"
    assert any("read with OCR" in warning for warning in warnings)


def words(count, name="w"):
    return " ".join(f"{name}{i}" for i in range(count))


def test_scanned_page_with_a_small_text_layer_is_read_with_ocr(
    tmp_path, monkeypatch
):
    # A scan often has a few real words on it, like a footer or a page number.
    chunks, _, warnings = extract_with_fake_ocr(
        tmp_path, monkeypatch, ["Page 1 of 9"], lambda page: words(40, "scan")
    )

    assert [c["text"] for c in chunks] == [words(40, "scan")]
    assert chunks[0]["extraction_method"] == "tesseract_ocr"
    assert warnings == ["Page 1: read with OCR; compare it with the PDF."]


@pytest.mark.parametrize(("ocr_count", "method"), [
    (23, "native_text"),     # 19 words more: not clearly better
    (24, "tesseract_ocr"),   # 20 words more
])
def test_ocr_must_find_at_least_20_more_words(
    tmp_path, monkeypatch, ocr_count, method
):
    chunks, _, _ = extract_with_fake_ocr(
        tmp_path, monkeypatch, [words(4)], lambda page: words(ocr_count, "scan")
    )

    assert chunks[0]["extraction_method"] == method


@pytest.mark.parametrize(("count", "ocr_runs"), [(19, 1), (20, 0)])
def test_ocr_runs_only_below_20_words(tmp_path, monkeypatch, count, ocr_runs):
    calls = []

    def fake_ocr(page):
        calls.append(page.number)
        return ""

    chunks, _, warnings = extract_with_fake_ocr(
        tmp_path, monkeypatch, [words(count)], fake_ocr
    )

    assert len(calls) == ocr_runs
    assert chunks[0]["text"] == words(count)
    assert warnings == []


def test_small_text_layer_is_kept_when_ocr_fails(tmp_path, monkeypatch):
    def broken_ocr(page):
        raise RuntimeError("tesseract is not installed")

    chunks, _, warnings = extract_with_fake_ocr(
        tmp_path, monkeypatch, ["Cover page"], broken_ocr
    )

    assert [c["text"] for c in chunks] == ["Cover page"]
    assert chunks[0]["extraction_method"] == "native_text"
    assert "only 2 words and OCR failed" in warnings[0]


def test_ocr_page_uses_tesseract_cmd_from_the_environment(monkeypatch):
    pytesseract = pytest.importorskip("pytesseract")
    monkeypatch.setenv("TESSERACT_CMD", "/custom/tesseract")
    monkeypatch.setattr(pytesseract.pytesseract, "tesseract_cmd", "tesseract")
    monkeypatch.setattr(
        pytesseract, "image_to_string", lambda image, lang: "  Hello   OCR "
    )

    with pymupdf.open() as document:
        text = ingestion.ocr_page(document.new_page())

    assert text == "Hello OCR"
    assert pytesseract.pytesseract.tesseract_cmd == "/custom/tesseract"


@pytest.mark.skipif(
    shutil.which("tesseract") is None, reason="Tesseract program not installed"
)
def test_real_ocr_reads_a_scanned_page(monkeypatch):
    monkeypatch.delenv("TESSERACT_CMD", raising=False)
    # Make a "scanned" page: a picture of text, with no text layer.
    with pymupdf.open() as source:
        page = source.new_page()
        page.insert_text((72, 72), "PIN replacement fee LKR 200", fontsize=16)
        picture = page.get_pixmap(matrix=pymupdf.Matrix(2, 2))

    with pymupdf.open() as scanned:
        scanned_page = scanned.new_page()
        scanned_page.insert_image(scanned_page.rect, pixmap=picture)
        assert scanned_page.get_text("text").strip() == ""

        text = ingestion.ocr_page(scanned_page)

    assert "PIN replacement" in text
    assert "200" in text


# ---- Never overwrite a good chunk file -------------------------------------


def test_run_with_no_accepted_document_keeps_the_old_chunk_file(tmp_path):
    output = tmp_path / "chunks.jsonl"
    output.write_text('{"chunk_id": "old"}\n', encoding="utf-8")
    register = tmp_path / "register.csv"
    write_register(register, [approved_row(permission_status="Excluded")])
    report = tmp_path / "report.txt"

    code = ingestion.main([
        "--register", str(register),
        "--output", str(output),
        "--report", str(report),
    ])

    assert code == 1
    assert output.read_text(encoding="utf-8") == '{"chunk_id": "old"}\n'
    assert "was NOT changed" in report.read_text(encoding="utf-8")
    assert not list(tmp_path.glob("*.tmp"))


def test_write_chunk_file_replaces_the_file_and_leaves_no_temp_file(tmp_path):
    output = tmp_path / "chunks.jsonl"
    output.write_text("old\n", encoding="utf-8")

    ingestion.write_chunk_file(output, [{"chunk_id": "new"}])

    assert json.loads(output.read_text(encoding="utf-8")) == {"chunk_id": "new"}
    assert [path.name for path in tmp_path.iterdir()] == ["chunks.jsonl"]


# ---- Tables (Must fix 7) ----------------------------------------------------

FEE_HEADER = ("No", "Description", "Fee")


def fee_rows(count=12):
    """A fee table like the People's Bank tariff (Lab 9 Part 5 test cases)."""
    rows = [(str(i), f"Service number {i}", f"LKR {i * 100 + 5}")
            for i in range(1, count + 1)]
    rows[8] = ("9", "PIN replacement", "LKR 200")
    rows[9] = ("10", "Replacement card", "LKR 750")
    return [FEE_HEADER, *rows]


def draw_table(page, top, rows, widths=(40, 260, 120), row_height=20):
    """Draw a grid table with lines, like most bank tariff PDFs."""
    y = top
    for row in rows:
        x = 72
        for text, width in zip(row, widths):
            page.draw_rect(pymupdf.Rect(x, y, x + width, y + row_height),
                           color=(0, 0, 0), width=0.7)
            page.insert_text((x + 4, y + 14), text, fontsize=10)
            x += width
        y += row_height


def make_fee_pdf(path, filler_words=0):
    with pymupdf.open() as document:
        if filler_words:
            page = document.new_page()
            filler = " ".join(f"general{i % 50} terms" for i in range(filler_words))
            page.insert_textbox(pymupdf.Rect(72, 72, 520, 770), filler, fontsize=8)
        page = document.new_page()
        page.insert_text((72, 60), "Credit Card Tariff from February 2026.")
        draw_table(page, 80, fee_rows())
        document.save(path)


def test_fee_table_is_one_chunk_with_header_and_whole_rows(tmp_path, monkeypatch):
    pdf = tmp_path / "tariff.pdf"
    make_fee_pdf(pdf)
    monkeypatch.setattr(ingestion, "find_pdf", lambda row: pdf)

    chunks, _, _ = ingestion.extract_pdf(sample_row())

    tables = [c for c in chunks if c["content_type"] == "table"]
    texts = [c for c in chunks if c["content_type"] == "text"]
    assert len(tables) == 1
    lines = tables[0]["text"].splitlines()
    assert lines[0] == "No | Description | Fee"
    assert "9 | PIN replacement | LKR 200" in lines
    assert "10 | Replacement card | LKR 750" in lines
    # The table words are no longer repeated in the normal text chunk.
    assert texts[0]["text"] == "Credit Card Tariff from February 2026."
    assert all("PIN replacement" not in c["text"] for c in texts)


def test_long_table_is_split_between_rows_and_repeats_the_header():
    rows = [["No", "Description", "Fee"]] + [
        [str(i), f"Fee item {i} for cards", f"LKR {i}"] for i in range(1, 81)
    ]

    pieces = ingestion.table_pieces(rows)

    assert len(pieces) > 1
    body_lines = []
    for piece in pieces:
        lines = piece.splitlines()
        assert lines[0] == "No | Description | Fee"
        body_lines.extend(lines[1:])
    # Every row is in exactly one piece, whole, in the original order.
    assert body_lines == [ingestion.table_line(row) for row in rows[1:]]


def test_a_row_longer_than_the_limit_is_never_cut():
    long_cell = " ".join(["word"] * (ingestion.TABLE_MAX_WORDS + 20))
    rows = [["Item", "Note"], ["A", "short"], ["B", long_cell], ["C", "short"]]

    pieces = ingestion.table_pieces(rows)

    assert any(f"B | {long_cell}" in piece.splitlines() for piece in pieces)


def test_table_rows_drop_empty_rows_and_protect_the_column_marker():
    class FakeTable:
        def extract(self):
            return [["Fee", "Note"], [None, ""], ["LKR 200", "a|b"]]

    assert ingestion.table_rows(FakeTable()) == [["Fee", "Note"], ["LKR 200", "a/b"]]


def test_pin_fee_question_finds_the_whole_row_after_ingest(tmp_path):
    """Our Lab 9 Part 5 acceptance check, on a synthetic copy of the tariff."""
    from serendib_assistant.retrieval.bm25 import BM25Index

    pdf = tmp_path / "tariff.pdf"
    make_fee_pdf(pdf, filler_words=400)
    register = tmp_path / "register.csv"
    write_register(register, [approved_row(local_path=str(pdf))])
    output = tmp_path / "chunks.jsonl"

    ingestion.main([
        "--register", str(register),
        "--output", str(output),
        "--report", str(tmp_path / "report.txt"),
    ])

    chunks = load_chunks(output)
    # No warnings from the search side's chunk checks (except category,
    # which the test register fills correctly anyway).
    assert check_chunks(chunks) == []
    best_id, _ = BM25Index(chunks).search(
        "What is the PIN replacement fee for a credit card?"
    )[0]
    best = next(chunk for chunk in chunks if chunk.chunk_id == best_id)
    assert "9 | PIN replacement | LKR 200" in best.text.splitlines()
    assert best.page == 2


# ---- Preview: read the parsed text before approving ------------------------


def test_preview_prints_chunks_of_an_unapproved_document(tmp_path, capsys):
    pdf = tmp_path / "tariff.pdf"
    make_fee_pdf(pdf)
    register = tmp_path / "register.csv"
    write_register(register, [sample_row(document_id="DOC-006", local_path=str(pdf))])
    output = tmp_path / "chunks.jsonl"

    code = ingestion.main([
        "--register", str(register), "--output", str(output),
        "--preview", "DOC-006",
    ])

    printed = capsys.readouterr().out
    assert code == 0
    assert "=== DOC-006-p1-c002 | page 1 | table" in printed
    assert "9 | PIN replacement | LKR 200" in printed
    assert "Nothing was written." in printed
    assert not output.exists()


def test_preview_of_an_unknown_document_says_so(tmp_path, capsys):
    register = tmp_path / "register.csv"
    write_register(register, [sample_row()])

    code = ingestion.main(["--register", str(register), "--preview", "DOC-999"])

    assert code == 1
    assert "DOC-999 is not in the register." in capsys.readouterr().out


# ---- Table header (found on the real People's Bank tariff) -----------------

TARIFF_ROWS = [
    ["", "", "People's Bank Fee Structure (Rs)", "", ""],
    ["No.", "Type of Charge", "Platinum", "Gold", "Classic"],
    ["1", "Interest Rate % p.a.", "28%", "28%", "28%"],
] + [
    [str(i), f"Charge number {i} for every card type", "100", "100", "100"]
    for i in range(2, 40)
]


def test_header_is_every_row_above_the_first_numbered_row():
    assert ingestion.header_size(TARIFF_ROWS) == 2


def test_table_without_numbered_rows_has_a_one_row_header():
    rows = [["Service", "Fee"], ["PIN replacement", "LKR 200"]]

    assert ingestion.header_size(rows) == 1


def test_table_numbered_from_the_first_row_has_no_header():
    # Like page 2 of the tariff: the table goes on from page 1 with row 11.
    rows = [
        [f"{i}.", f"Charge number {i} for every card type", "LKR 100"]
        for i in range(11, 61)
    ]

    assert ingestion.header_size(rows) == 0
    pieces = ingestion.table_pieces(rows)

    # Every row is there once: row 11 is not repeated on top of each piece.
    assert len(pieces) > 1
    lines = [line for piece in pieces for line in piece.split("\n")]
    assert lines == [ingestion.table_line(row) for row in rows]


def test_every_piece_repeats_the_title_and_the_column_names():
    pieces = ingestion.table_pieces(TARIFF_ROWS)

    assert len(pieces) > 1
    for piece in pieces:
        lines = ingestion.clean_lines(piece).splitlines()  # as make_chunk does
        assert lines[0] == "| | People's Bank Fee Structure (Rs) | |"
        assert lines[1] == "No. | Type of Charge | Platinum | Gold | Classic"


# ---- Old-font Sinhala (review Should fix 5) --------------------------------

OLD_SINHALA = "fmdÿ fl%äÜ ldâm;a .dia;="


def insert_old_font_text(document, page, point, text, font_name="FMAbhaya"):
    """Write text in a font that the PDF calls FMAbhaya (or another name)."""
    xref = page.insert_font(fontname=font_name, fontbuffer=pymupdf.Font("cour").buffer)
    page.insert_text(point, text, fontname=font_name)
    document.xref_set_key(xref, "BaseFont", f"/{font_name}")
    descendant = document.xref_get_key(xref, "DescendantFonts")[1]
    font_xref = int(descendant.strip("[]").split()[0])
    document.xref_set_key(font_xref, "BaseFont", f"/{font_name}")


def extract_made_pdf(path, monkeypatch):
    monkeypatch.setattr(ingestion, "ocr_page", lambda page: "")  # short pages
    monkeypatch.setattr(ingestion, "find_pdf", lambda row: path)
    return ingestion.extract_pdf(sample_row())


@pytest.mark.parametrize("font_name", ["FMAbhaya", "DL-Manel"])
def test_old_font_sinhala_is_skipped_and_english_is_kept(
    tmp_path, monkeypatch, font_name
):
    pdf = tmp_path / "gazette.pdf"
    with pymupdf.open() as document:
        page = document.new_page()
        insert_old_font_text(document, page, (72, 72), OLD_SINHALA, font_name)
        page.insert_text((72, 84), "Gazette of 09.08.2023 for all banks.")
        document.save(pdf)

    # The garbage really is in the PDF, so this test cannot pass by accident.
    with pymupdf.open(pdf) as document:
        assert "ldâm;a" in document[0].get_text()

    chunks, _, warnings = extract_made_pdf(pdf, monkeypatch)

    assert [c["text"] for c in chunks] == ["Gazette of 09.08.2023 for all banks."]
    assert warnings == ["Page 1: old-font Sinhala text skipped."]


def test_old_font_sinhala_in_a_table_cell_does_not_remove_the_row(
    tmp_path, monkeypatch
):
    pdf = tmp_path / "tariff.pdf"
    with pymupdf.open() as document:
        page = document.new_page()
        draw_table(page, 80, fee_rows())
        # Same cell as "PIN replacement" (row 9), to the right of the words.
        insert_old_font_text(document, page, (210, 274), "fmdÿ .dia;=")
        document.save(pdf)

    chunks, _, warnings = extract_made_pdf(pdf, monkeypatch)

    tables = [c for c in chunks if c["content_type"] == "table"]
    assert len(tables) == 1
    assert "9 | PIN replacement | LKR 200" in tables[0]["text"].splitlines()
    assert warnings == ["Page 1: old-font Sinhala text skipped."]


def test_page_with_only_old_font_sinhala_is_not_indexed(tmp_path, monkeypatch):
    pdf = tmp_path / "sinhala.pdf"
    with pymupdf.open() as document:
        page = document.new_page()
        insert_old_font_text(document, page, (72, 72), OLD_SINHALA)
        document.new_page().insert_text((72, 72), "English page.")
        document.save(pdf)

    chunks, _, warnings = extract_made_pdf(pdf, monkeypatch)

    assert [(c["page"], c["text"]) for c in chunks] == [(2, "English page.")]
    assert warnings[0] == "Page 1: old-font Sinhala text skipped."


def test_normal_fonts_give_no_old_font_warning(tmp_path, monkeypatch):
    pdf = tmp_path / "tariff.pdf"
    make_fee_pdf(pdf)

    _, _, warnings = extract_made_pdf(pdf, monkeypatch)

    assert warnings == []


# ---- Full run of main() ----------------------------------------------------


def run_main_on_pdf_and_web_page(folder, monkeypatch, output_name="chunks.jsonl"):
    """Ingest one PDF (text, blank page, fee table) and one saved web page."""
    monkeypatch.setattr(ingestion, "ocr_page", lambda page: "")  # blank page
    pdf = folder / "tariff.pdf"
    with pymupdf.open() as document:
        document.new_page().insert_text((72, 72), "Credit card tariff for 2026.")
        document.new_page()
        draw_table(document.new_page(), 80, fee_rows())
        document.save(pdf)
    web_page = folder / "page.html"
    web_page.write_text(SAVED_PAGE, encoding="utf-8")

    register = folder / "register.csv"
    write_register(register, [
        approved_row(document_id="DOC-A", local_path=str(pdf),
                     publication_date="2026-06-01"),
        approved_row(document_id="DOC-B", local_path=str(web_page), format="html"),
    ])
    output = folder / output_name
    report = folder / "report.txt"
    code = ingestion.main([
        "--register", str(register),
        "--output", str(output),
        "--report", str(report),
    ])
    assert code == 0
    return output, report.read_text(encoding="utf-8")


def test_full_run_gives_chunks_the_search_accepts(tmp_path, monkeypatch):
    output, report = run_main_on_pdf_and_web_page(tmp_path, monkeypatch)
    lines = output.read_text(encoding="utf-8").splitlines()
    records = [json.loads(line) for line in lines]

    for record in records:
        chunk = chunk_from_dict(record)  # raises an error if a field is wrong
        # The search reads the same values that the pipeline wrote.
        for field in ("chunk_id", "document_id", "text", "title", "publisher",
                      "source_url", "institution", "page", "section", "category"):
            assert getattr(chunk, field) == record[field]

    # The blank page 2 is reported, and it does not stop pages 1 and 3.
    assert "WARNING DOC-A: Page 2: no text" in report
    pdf_pages = [r["page"] for r in records if r["document_id"] == "DOC-A"]
    assert pdf_pages == [1, 3]
    assert any(r["document_id"] == "DOC-B" for r in records)

    table = next(r for r in records if r["page"] == 3)
    assert table["content_type"] == "table"
    assert "9 | PIN replacement | LKR 200" in table["text"].splitlines()


def test_two_runs_write_exactly_the_same_file(tmp_path, monkeypatch):
    first, _ = run_main_on_pdf_and_web_page(tmp_path, monkeypatch, "first.jsonl")
    second, _ = run_main_on_pdf_and_web_page(tmp_path, monkeypatch, "second.jsonl")

    assert first.read_bytes() == second.read_bytes()
