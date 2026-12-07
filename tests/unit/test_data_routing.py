# SPDX-License-Identifier: Apache-2.0
"""Data files reach the built-in parser whichever OCR provider is configured."""

from __future__ import annotations

from pathlib import Path

from kg_processor.adapters.files.common import SUPPORTED_SUFFIXES
from kg_processor.adapters.files.local import LocalFileSource
from kg_processor.adapters.ocr.data_routing import DataFileRoutingOcrProvider
from kg_processor.domain.documents import InputFile, ParsedDocument
from kg_processor.ports.ocr import OcrOptions


class _Refusing:
    """An OCR service that reads only what it is built for."""

    def __init__(self) -> None:
        self.parsed: list[str] = []

    def parse(self, file: InputFile, _options: OcrOptions) -> ParsedDocument:
        self.parsed.append(file.path.name)
        return ParsedDocument(
            file_id=file.id,
            checksum=file.checksum,
            source_uri=file.source_uri,
            mime_type=file.mime_type,
            pages=[],
        )


def test_a_data_file_is_read_by_the_builtin_parser_and_others_by_the_provider(
    tmp_path: Path,
) -> None:
    rows = ["id,region,visits"] + [f"{row},North,{row * 2}" for row in range(30)]
    (tmp_path / "visits.csv").write_text("\n".join(rows) + "\n")
    (tmp_path / "scan.pdf").write_bytes(b"%PDF-1.4")
    service = _Refusing()
    provider = DataFileRoutingOcrProvider(service)

    files = {file.path.name: file for file in LocalFileSource(tmp_path).list_files()}
    data = provider.parse(files["visits.csv"], OcrOptions())
    provider.parse(files["scan.pdf"], OcrOptions())

    assert [table.row_count for table in data.data_tables] == [30]
    assert service.parsed == ["scan.pdf"]


def test_the_console_lists_the_suffixes_the_pipeline_reads() -> None:
    root = Path(__file__).resolve().parents[2]
    source = (root / "react/src/server/readable-files.ts").read_text()
    listed = source.split("export const SUPPORTED_SUFFIXES = new Set([", 1)[1].split("]);", 1)[0]
    console = {line.strip().strip(",").strip('"') for line in listed.splitlines()}
    assert console >= SUPPORTED_SUFFIXES
