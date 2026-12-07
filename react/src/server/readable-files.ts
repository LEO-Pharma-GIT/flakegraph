import path from "node:path";

// Kept out of ./providers, which the browser imports: node:path here would
// ship a path polyfill to the client.

export const SUPPORTED_SUFFIXES = new Set([
  ".pdf",
  ".txt",
  ".md",
  ".markdown",
  ".html",
  ".htm",
  ".docx",
  ".png",
  ".jpg",
  ".jpeg",
  ".tif",
  ".tiff",
  ".bmp",
  ".webp",
  ".pptx",
  ".pptm",
  ".ppt",
  ".xlsx",
  // Data files, read for their tables (the Python package's adapters/files/common.py).
  ".csv",
  ".tsv",
  ".sav",
  ".zsav",
  ".por",
  ".dta",
  ".sas7bdat",
  ".xpt",
  ".parquet",
  ".feather",
  ".arrow",
  ".jsonl",
  ".ndjson",
  ".json",
  ".xls",
  ".ods",
]);

/**
 * Whether the pipeline reads a file of this name, as its own sources decide:
 * a supported extension, and not a macOS AppleDouble sidecar (`._<name>`),
 * which inherits its document's extension when files are copied.
 */
export function isReadableFileName(name: string): boolean {
  const base = path.posix.basename(name.replace(/\\/g, "/"));
  return !base.startsWith("._") && SUPPORTED_SUFFIXES.has(path.extname(base).toLowerCase());
}
