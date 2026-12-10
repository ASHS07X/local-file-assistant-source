export const SUPPORTED_ATTACHMENT_EXTENSIONS = new Set([
    "txt", "md", "markdown", "log", "json", "jsonl", "xml", "html", "htm", "yaml", "yml",
    "py", "ipynb", "js", "mjs", "cjs", "ts", "tsx", "jsx", "css", "scss", "sql", "java",
    "c", "h", "cpp", "hpp", "cs", "go", "rs", "php", "rb", "sh", "bash", "bat", "cmd",
    "ps1", "toml", "ini", "cfg", "conf", "properties", "env", "rst", "adoc", "vue", "svelte",
    "kt", "scala", "swift", "dart", "r", "m", "pl", "lua", "diff", "patch",
    "dockerfile", "makefile", "gnumakefile", "readme", "license",
    "pdf", "docx", "pptx", "xlsx", "xls", "odt", "ods", "odp", "rtf", "epub", "zip",
    "mp3", "wav", "m4a", "aac", "flac", "ogg", "opus", "mp4", "m4v", "mov", "mkv", "webm", "avi",
    "csv", "tsv", "png", "jpg", "jpeg", "webp", "bmp", "gif", "tif", "tiff",
]);

export function filterAttachmentFiles(chosenFiles, pendingFiles, {
    maxFiles = 5,
} = {}) {
    const nextFiles = [...pendingFiles];
    let error = "";
    for (const file of chosenFiles) {
        const duplicate = nextFiles.some((item) =>
            item.name === file.name && item.size === file.size && item.lastModified === file.lastModified
        );
        if (duplicate) continue;
        if (nextFiles.length >= maxFiles) {
            error = `Attach up to ${maxFiles} files per message.`;
            break;
        }
        nextFiles.push(file);
    }
    return { files: nextFiles, error };
}
