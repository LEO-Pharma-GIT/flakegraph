from __future__ import annotations

from pathlib import Path

import pytest

from kg_processor.adapters.ocr.staged import StagedFileOcr
from kg_processor.domain.documents import InputFile, ParsedAsset, ParsedDocument
from kg_processor.ports.ocr import OcrOptions


class _ReadingParser:
    """Records the path it was given and reads the file there, as builtin_text does."""

    def __init__(self) -> None:
        self.paths: list[Path] = []
        self.closed = False

    def parse(self, file: InputFile, options: OcrOptions) -> ParsedDocument:
        self.paths.append(file.path)
        return ParsedDocument(
            file_id=file.id,
            checksum=file.checksum,
            source_uri=file.source_uri,
            mime_type=file.mime_type,
            pages=[],
            provider_metadata={"text": file.path.read_text()},
        )

    def read_picture(self, file: InputFile, asset: ParsedAsset) -> bytes:
        return file.path.read_bytes()

    def close(self) -> None:
        self.closed = True


def _staged(name: str = "deck.pptx") -> InputFile:
    return InputFile(
        id="stage_file_1",
        path=Path(f"uploads/alice/{name}"),
        source_uri=f"@DB.SCHEMA.KG_DOCS/uploads/alice/{name}",
        checksum="abc",
        mime_type="application/octet-stream",
        size_bytes=5,
    )


def test_staged_file_is_fetched_once_for_parsing_and_its_pictures() -> None:
    fetched: list[str] = []

    def download(source_uri: str, directory: Path) -> Path:
        fetched.append(source_uri)
        target = directory / "deck.pptx.gz-restored"
        target.write_text("bytes")
        return target

    parser = _ReadingParser()
    closed: list[bool] = []
    ocr = StagedFileOcr(parser, download, on_close=lambda: closed.append(True))
    file = _staged()

    document = ocr.parse(file, OcrOptions())
    picture = ocr.read_picture(file, ParsedAsset(id="a1", kind="image"))

    assert fetched == ["@DB.SCHEMA.KG_DOCS/uploads/alice/deck.pptx"]
    assert parser.paths[0].name == "deck.pptx"
    assert document.source_uri == file.source_uri
    assert document.provider_metadata["text"] == "bytes"
    assert picture == b"bytes"
    local = parser.paths[0]
    ocr.close()
    assert not local.exists()
    assert parser.closed and closed == [True]


def test_staged_file_already_on_disk_is_parsed_in_place(tmp_path: Path) -> None:
    path = tmp_path / "notes.txt"
    path.write_text("here")
    parser = _ReadingParser()

    def download(_source_uri: str, _directory: Path) -> Path:
        raise AssertionError("a local file is not fetched")

    StagedFileOcr(parser, download).parse(_staged().model_copy(update={"path": path}), OcrOptions())

    assert parser.paths == [path]


def test_only_recent_copies_are_kept() -> None:
    def download(source_uri: str, directory: Path) -> Path:
        target = directory / "x"
        target.write_text(source_uri)
        return target

    parser = _ReadingParser()
    ocr = StagedFileOcr(parser, download)
    for index in range(6):
        ocr.parse(_staged(f"deck{index}.pptx"), OcrOptions())

    assert not parser.paths[0].exists()
    assert parser.paths[-1].exists()
    ocr.close()


def test_a_failed_fetch_leaves_nothing_behind() -> None:
    made: list[Path] = []

    def download(_source_uri: str, directory: Path) -> Path:
        made.append(directory)
        raise FileNotFoundError("gone")

    with pytest.raises(FileNotFoundError):
        StagedFileOcr(_ReadingParser(), download).parse(_staged(), OcrOptions())
    assert not made[0].exists()
