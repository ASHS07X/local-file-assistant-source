import io
import sqlite3
import sys
import types
import zipfile

from docx import Document
from openpyxl import Workbook
from PIL import Image
from pptx import Presentation
from pptx.util import Inches
import xlwt

import main


def bytes_of(builder):
    target = io.BytesIO()
    builder(target)
    return target.getvalue()


def make_xlsx():
    workbook = Workbook()
    first = workbook.active
    first.title = "Marks"
    first.append(["Subject", "Score"])
    first.append(["AI", 92])
    second = workbook.create_sheet("Interests")
    second.append(["Topic", "Preference"])
    second.append(["Robotics", "High"])
    return bytes_of(workbook.save)


def make_xls():
    workbook = xlwt.Workbook()
    marks = workbook.add_sheet("Marks")
    marks.write(0, 0, "Subject")
    marks.write(0, 1, "Score")
    marks.write(1, 0, "AI")
    marks.write(1, 1, 92)
    interests = workbook.add_sheet("Interests")
    interests.write(0, 0, "Topic")
    interests.write(1, 0, "Robotics")
    return bytes_of(workbook.save)


def make_docx():
    document = Document()
    document.add_paragraph("DOCX introduction")
    table = document.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "Course"
    table.cell(0, 1).text = "AI and DS"
    return bytes_of(document.save)


def make_pptx():
    presentation = Presentation()
    slide = presentation.slides.add_slide(presentation.slide_layouts[6])
    box = slide.shapes.add_textbox(Inches(1), Inches(1), Inches(4), Inches(1))
    box.text = "PPTX slide title"
    table = slide.shapes.add_table(2, 2, Inches(1), Inches(2), Inches(4), Inches(1)).table
    table.cell(0, 0).text = "Metric"
    table.cell(0, 1).text = "Value"
    table.cell(1, 0).text = "CGPA"
    table.cell(1, 1).text = "7.29"
    return bytes_of(presentation.save)


def make_pdf(page_count=1):
    from pypdf import PdfWriter
    writer = PdfWriter()
    for _ in range(page_count):
        writer.add_blank_page(width=100, height=100)
    return bytes_of(writer.write)


def test_xlsx_and_legacy_xls_extract_all_sheets_and_values():
    xlsx_type, xlsx_text = main.inspect_uploaded_file("grades.xlsx", make_xlsx())
    xls_type, xls_text = main.inspect_uploaded_file("grades.xls", make_xls())

    assert xlsx_type.endswith("spreadsheetml.sheet")
    assert "[Sheet: Marks]" in xlsx_text and "[Sheet: Interests]" in xlsx_text
    assert "AI | 92" in xlsx_text and "Robotics | High" in xlsx_text
    assert xls_type == "application/vnd.ms-excel"
    assert "[Sheet: Marks]" in xls_text and "[Sheet: Interests]" in xls_text
    assert "AI | 92.0" in xls_text and "Robotics" in xls_text


def test_docx_and_pptx_extract_text_and_tables():
    _, docx_text = main.inspect_uploaded_file("notes.docx", make_docx())
    _, pptx_text = main.inspect_uploaded_file("slides.pptx", make_pptx())

    assert "DOCX introduction" in docx_text
    assert "Course | AI and DS" in docx_text
    assert "PPTX slide title" in pptx_text
    assert "Metric | Value" in pptx_text
    assert "CGPA | 7.29" in pptx_text


def test_csv_tsv_and_plain_code_keep_all_rows_without_text_clipping():
    csv_text = "id,value\n" + "".join(f"{index},row-{index}\n" for index in range(700))
    tsv_text = "name\tvalue\nSample User\tAI\n"
    code = "# generated\n" + ("print('complete')\n" * 3_000)

    _, csv_extracted = main.inspect_uploaded_file("rows.csv", csv_text.encode())
    _, tsv_extracted = main.inspect_uploaded_file("rows.tsv", tsv_text.encode())
    _, code_extracted = main.inspect_uploaded_file("source.py", code.encode())

    assert "699 | row-699" in csv_extracted
    assert "Sample User | AI" in tsv_extracted
    assert code_extracted == code


def test_pdf_pages_after_old_100_page_cutoff_are_included(monkeypatch):
    monkeypatch.setattr(main, "_ocr_image", lambda image: "")
    monkeypatch.setattr(main, "get_ocr_status", lambda: {"ready": False})
    monkeypatch.setattr(main, "_find_tesseract", lambda: None)
    _, extracted = main.inspect_uploaded_file("many-pages.pdf", make_pdf(105))

    assert "[Page 100:" in extracted
    assert "[Page 101:" in extracted
    assert "[Page 105:" in extracted


def test_scanned_pdf_uses_local_renderer_and_ocr(monkeypatch):
    class Rendered:
        def to_pil(self):
            return Image.new("RGB", (20, 20), "white")

    class Page:
        def render(self, scale):
            assert scale == 2
            return Rendered()

    class PdfDocument:
        def __init__(self, raw_bytes):
            self.page = Page()

        def __getitem__(self, index):
            assert index == 0
            return self.page

    monkeypatch.setitem(sys.modules, "pypdfium2", types.SimpleNamespace(PdfDocument=PdfDocument))
    monkeypatch.setattr(main, "_ocr_image", lambda image: "Tamil/English scanned text")
    monkeypatch.setattr(main, "get_ocr_status", lambda: {"ready": True, "installed": True, "languages": ["eng", "tam"]})
    _, extracted = main.inspect_uploaded_file("scan.pdf", make_pdf())

    assert "[Page 1]" in extracted
    assert "Tamil/English scanned text" in extracted


def test_image_ocr_runs_locally_and_missing_tesseract_has_setup_message(monkeypatch):
    image = bytes_of(lambda target: Image.new("RGB", (16, 16), "white").save(target, format="PNG"))
    monkeypatch.setattr(main, "_ocr_image", lambda image_obj: "local OCR result")
    _, extracted = main.inspect_uploaded_file("scan.png", image)
    assert "local OCR result" in extracted

    monkeypatch.setattr(main, "_find_tesseract", lambda: None)
    status = main.get_ocr_status()
    assert not status["ready"]
    assert "setup_ocr.bat" in status["setup"]


def test_multipage_tiff_ocr_keeps_text_from_every_page(monkeypatch):
    target = io.BytesIO()
    Image.new("RGB", (8, 8), "red").save(
        target,
        format="TIFF",
        save_all=True,
        append_images=[Image.new("RGB", (8, 8), "blue")],
    )
    monkeypatch.setattr(main, "_ocr_image", lambda image: str(image.getpixel((0, 0))))
    _, extracted = main.inspect_uploaded_file("scans.tiff", target.getvalue())

    assert "OCR text [page 1]" in extracted
    assert "OCR text [page 2]" in extracted
    assert "(255, 0, 0)" in extracted and "(0, 0, 255)" in extracted


def test_supported_images_validate_the_real_format_and_unsupported_files_fail():
    raw = bytes_of(lambda target: Image.new("RGB", (5, 5), "red").save(target, format="BMP"))
    mime_type, _ = main.inspect_uploaded_file("photo.bmp", raw)
    assert mime_type == "image/bmp"
    try:
        main.inspect_uploaded_file("photo.jpg", raw)
    except ValueError as error:
        assert "does not match" in str(error)
    else:
        raise AssertionError("An image extension/content mismatch should fail")
    try:
        main.inspect_uploaded_file("table.xlsb", b"binary")
    except ValueError as error:
        assert "local reader" in str(error)
    else:
        raise AssertionError("Unsupported binary workbook format should fail")


def test_open_documents_ebooks_rtf_and_archives_are_read_locally():
    def make_zip(entries):
        target = io.BytesIO()
        with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for name, content in entries.items():
                archive.writestr(name, content)
        return target.getvalue()

    odt = make_zip({
        "content.xml": (
            '<office:document-content xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" '
            'xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0"><office:body><office:text>'
            '<text:p>Open document text</text:p></office:text></office:body></office:document-content>'
        )
    })
    ods = make_zip({
        "content.xml": (
            '<office:document-content xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" '
            'xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0" '
            'xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0"><office:body><office:spreadsheet>'
            '<table:table table:name="Scores"><table:table-row><table:table-cell><text:p>Math</text:p></table:table-cell>'
            '<table:table-cell><text:p>95</text:p></table:table-cell></table:table-row></table:table>'
            '</office:spreadsheet></office:body></office:document-content>'
        )
    })
    epub = make_zip({"OEBPS/chapter1.xhtml": "<html><body><h1>Chapter one</h1><p>Book facts</p></body></html>"})
    archive = make_zip({"notes.txt": "Archive note"})

    _, odt_text = main.inspect_uploaded_file("notes.odt", odt)
    _, ods_text = main.inspect_uploaded_file("marks.ods", ods)
    _, epub_text = main.inspect_uploaded_file("book.epub", epub)
    _, rtf_text = main.inspect_uploaded_file("notes.rtf", b"{\\rtf1 Hello\\par Local reader}")
    _, archive_text = main.inspect_uploaded_file("bundle.zip", archive)

    assert "Open document text" in odt_text
    assert "[Sheet: Scores]" in ods_text and "Math | 95" in ods_text
    assert "[Chapter: chapter1.xhtml]" in epub_text and "Book facts" in epub_text
    assert "Hello" in rtf_text and "Local reader" in rtf_text
    assert "[Archive: notes.txt]" in archive_text and "Archive note" in archive_text


def test_extraction_result_preserves_source_locators_and_local_media_timestamps(tmp_path, monkeypatch):
    text_result = main.extract_uploaded_file("notes.txt", b"first line\nsecond line")
    assert text_result.status == "ready"
    assert text_result.segments[0].location == "Lines 1–2"

    class Segment:
        start = 12.0
        end = 18.0
        text = "A useful local transcript."

    class Info:
        language = "en"

    class FakeModel:
        def transcribe(self, path, **kwargs):
            assert str(path).endswith("meeting.wav")
            return iter([Segment()]), Info()

    media_path = tmp_path / "meeting.wav"
    media_path.write_bytes(b"local fixture")
    monkeypatch.setattr(main, "load_local_speech_model", lambda: FakeModel())
    media_result = main.extract_uploaded_file("meeting.wav", media_path)
    assert media_result.status == "ready"
    assert "[Time 00:00:12–00:00:18]" in media_result.text
    assert media_result.metadata["language"] == "en"


def test_extraction_can_be_cancelled_before_reading(tmp_path):
    from threading import Event
    path = tmp_path / "notes.txt"
    path.write_text("should not be read", encoding="utf-8")
    cancelled = Event()
    cancelled.set()
    result = main.extract_uploaded_file("notes.txt", path, cancel_event=cancelled)
    assert result.status == "cancelled"
    assert "cancelled" in result.warnings[0].lower()


def test_large_text_path_is_read_without_reading_the_whole_file_at_once(tmp_path, monkeypatch):
    expected = ("Keep every line.\n" * 90_000)
    path = tmp_path / "large.txt"
    path.write_bytes(expected.encode("utf-8"))

    def reject_whole_file_read(_path):
        raise AssertionError("Staged text should be decoded in bounded reads.")

    monkeypatch.setattr(type(path), "read_bytes", reject_whole_file_read)
    result = main.extract_uploaded_file("large.txt", path)

    assert result.status == "ready"
    assert result.text == expected


def test_additive_database_migration_preserves_existing_chat_and_extracted_text(tmp_path, monkeypatch):
    database = tmp_path / "local_assistant.db"
    monkeypatch.setattr(main, "DB_PATH", database)
    monkeypatch.setattr(main, "LOCAL_DATA_DIR", tmp_path)
    legacy = sqlite3.connect(database)
    legacy.executescript("""
        CREATE TABLE chats (id INTEGER PRIMARY KEY, title TEXT NOT NULL, created_at TIMESTAMP);
        CREATE TABLE messages (
            id INTEGER PRIMARY KEY, chat_id INTEGER, role TEXT, content TEXT,
            attachments_json TEXT NOT NULL DEFAULT '[]', created_at TIMESTAMP
        );
        CREATE TABLE attachments (
            id INTEGER PRIMARY KEY, chat_id INTEGER, message_id INTEGER, file_name TEXT,
            stored_name TEXT, mime_type TEXT, size_bytes INTEGER, extracted_text TEXT NOT NULL DEFAULT '',
            created_at TIMESTAMP
        );
        INSERT INTO chats (id, title) VALUES (7, 'Keep this chat');
        INSERT INTO messages (id, chat_id, role, content) VALUES (9, 7, 'user', 'Use my old note.');
        INSERT INTO attachments (
            id, chat_id, message_id, file_name, stored_name, mime_type, size_bytes, extracted_text
        ) VALUES (11, 7, 9, 'notes.txt', 'notes.txt', 'text/plain', 18, 'Legacy extracted text.');
    """)
    legacy.commit()
    legacy.close()

    main.init_db()

    migrated = sqlite3.connect(database)
    assert migrated.execute("SELECT title FROM chats WHERE id = 7").fetchone() == ("Keep this chat",)
    assert migrated.execute("SELECT content FROM messages WHERE id = 9").fetchone() == ("Use my old note.",)
    attachment = migrated.execute(
        "SELECT extracted_text, extraction_json, processing_status, warnings_json "
        "FROM attachments WHERE id = 11"
    ).fetchone()
    migrated.close()
    assert attachment == ("Legacy extracted text.", "{}", "ready", "[]")


def test_long_attachment_splitting_preserves_every_character():
    text = "row-0001\n" + ("x" * 30_001) + "\nrow-end"
    chunks = main.split_attachment_text(text, max_chars=4_000)

    assert "".join(chunks) == text
    assert all(len(chunk) <= 4_000 for chunk in chunks)


def test_long_attachment_analysis_covers_every_chunk_locally(monkeypatch):
    seen = []

    def summarize(model, file_name, batch, question, index, total, system_context=""):
        seen.append((file_name, batch, question, index, total))
        return f"Evidence from section {index}"

    monkeypatch.setattr(main, "_summarize_attachment_batch", summarize)
    statuses_and_result = list(main.iter_analyze_long_attachments(
        "local-model", [{"file_name": "all-rows.csv", "text": "A" * 24_001}], "count rows"
    ))

    assert len(seen) == 3
    assert "".join(item[1] for item in seen) == "A" * 24_001
    assert [item[0] for item in statuses_and_result if item[0] == "status"]
    assert statuses_and_result[-1][0] == "result"
    assert len(statuses_and_result[-1][1]) == 3


def test_image_vision_fallback_is_explicit_and_supported_models_receive_image(monkeypatch):
    messages = [{"role": "system", "content": "system"}, {"role": "user", "content": "describe this"}]
    payload = {"text_files": [], "deferred_files": [], "images": [{"file_name": "chart.png", "image": "base64"}]}
    monkeypatch.setattr(main, "model_supports_vision", lambda model: False)
    prepared, notice = main.prepare_attachments_for_model(messages, payload, "text-only")
    assert "doesn't report image-vision support" in notice
    assert "images" not in prepared[-1]

    monkeypatch.setattr(main, "model_supports_vision", lambda model: True)
    prepared, notice = main.prepare_attachments_for_model(messages, payload, "vision-model")
    assert notice == ""
    assert prepared[-1]["images"] == ["base64"]


def test_streamed_long_attachment_analysis_reports_progress_and_uses_local_ollama(tmp_path, monkeypatch):
    data_dir = tmp_path / "local-data"
    data_dir.mkdir()
    monkeypatch.setattr(main, "LOCAL_DATA_DIR", data_dir)
    monkeypatch.setattr(main, "DB_PATH", data_dir / "local_assistant.db")
    monkeypatch.setattr(main, "ATTACHMENTS_DIR", data_dir / "attachments")
    main.init_db()
    chat_id = main.create_chat("Attachment analysis")
    monkeypatch.setattr(main, "resolve_model", lambda requested=None: "offline-model")
    monkeypatch.setattr(main, "model_supports_vision", lambda model: False)
    calls = []

    class FakeResponse:
        def __init__(self, stream=False):
            self.stream = stream

        def raise_for_status(self):
            return None

        def json(self):
            return {"message": {"content": "Evidence was checked."}}

        def iter_lines(self, decode_unicode=True):
            yield b'{"message":{"content":"Final local answer."}}'
            yield b'{"done":true,"done_reason":"stop"}'

        def close(self):
            return None

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

    def fake_post(url, json=None, **kwargs):
        calls.append((url, json, kwargs))
        return FakeResponse(stream=kwargs.get("stream", False))

    monkeypatch.setattr(main.requests, "post", fake_post)
    attachment_data = {
        "text_files": [],
        "deferred_files": [{"file_name": "large.csv", "text": "row-value\n" * 1_400}],
        "images": [],
    }
    events = list(main.stream_ollama_reply(
        chat_id,
        [{"role": "system", "content": "local system"}, {"role": "user", "content": "Analyze the attached rows."}],
        "offline-model",
        None,
        attachment_data=attachment_data,
    ))

    assert sum("/api/chat" in url and not kwargs.get("stream") for url, _, kwargs in calls) >= 2
    assert all(url.startswith(main.OLLAMA_URL) for url, _, _ in calls)
    assert any('event: tool_status' in event and 'Analyzing file sections locally' in event for event in events)
    assert any('event: token' in event and "Final local answer." in event for event in events)
    final_payload = next(payload for _, payload, kwargs in calls if kwargs.get("stream"))
    assert "Locally analyzed file evidence" in final_payload["messages"][-1]["content"]
    assert main.get_chat_history(chat_id)[-1][2] == "Final local answer."


def test_upload_limits_and_ocr_status_endpoint(app_client, monkeypatch):
    chat_id = app_client.post("/chats").json()["id"]
    uploads = [("files", (f"{index}.txt", b"ok", "text/plain")) for index in range(6)]
    response = app_client.post(f"/chats/{chat_id}/attachments", files=uploads)
    assert response.status_code == 400

    monkeypatch.setattr(main, "get_ocr_status", lambda: {"installed": False, "ready": False, "setup": "setup"})
    status = app_client.get("/attachments/status")
    assert status.status_code == 200
    assert status.json()["ocr"]["ready"] is False
    assert status.json()["limits"]["files"] == 5
    assert status.json()["limits"]["per_file_bytes"] is None
    assert status.json()["limits"]["batch_bytes"] is None


def test_upload_accepts_a_file_above_the_old_twenty_megabyte_limit(app_client):
    chat_id = app_client.post("/chats").json()["id"]
    large_text = b"x" * (20 * 1024 * 1024 + 1)
    response = app_client.post(
        f"/chats/{chat_id}/attachments",
        files={"files": ("large.txt", large_text, "text/plain")},
    )
    assert response.status_code == 200
    attachment = response.json()["attachments"][0]
    assert attachment["size_bytes"] == len(large_text)
    assert attachment["processing_status"] == "pending"
