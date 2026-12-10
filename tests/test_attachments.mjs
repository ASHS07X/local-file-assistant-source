import test from "node:test";
import assert from "node:assert/strict";
import { filterAttachmentFiles, SUPPORTED_ATTACHMENT_EXTENSIONS } from "../static/attachments.mjs";

function file(name, size = 10, lastModified = 1) {
    return { name, size, lastModified };
}

test("reader registry lists common document, media, archive, and code formats", () => {
    for (const extension of ["xlsx", "xls", "docx", "pptx", "pdf", "csv", "tsv", "jpeg", "tiff", "py", "odt", "epub", "zip", "mp3", "mp4"]) {
        assert.ok(SUPPORTED_ATTACHMENT_EXTENSIONS.has(extension));
    }
    const result = filterAttachmentFiles([file("marks.xlsx"), file("legacy.xls"), file("unknown.bin")], []);
    assert.equal(result.error, "");
    assert.deepEqual(result.files.map((item) => item.name), ["marks.xlsx", "legacy.xls", "unknown.bin"]);
    const extensionless = filterAttachmentFiles([file("Dockerfile"), file(".env"), file("README")], []);
    assert.equal(extensionless.error, "");
    assert.deepEqual(extensionless.files.map((item) => item.name), ["Dockerfile", ".env", "README"]);
});

test("unknown formats are queued for server-side classification and duplicates are skipped", () => {
    const first = file("notes.txt", 10, 7);
    const result = filterAttachmentFiles([file("bundle.xlsb"), first, file("notes.txt", 10, 7)], []);
    assert.equal(result.error, "");
    assert.deepEqual(result.files.map((item) => item.name), ["bundle.xlsb", "notes.txt"]);
    const withDuplicate = filterAttachmentFiles([first], result.files);
    assert.equal(withDuplicate.files.length, 2);
});

test("there is no arbitrary byte cap, while the five-file batch limit remains", () => {
    const largeFile = filterAttachmentFiles([file("big.pdf", 200 * 1024 * 1024)], []);
    assert.equal(largeFile.error, "");
    assert.equal(largeFile.files.length, 1);
    const tooMany = filterAttachmentFiles(
        Array.from({ length: 6 }, (_, index) => file(`${index}.txt`)),
        [],
    );
    assert.match(tooMany.error, /up to 5 files/);
});
