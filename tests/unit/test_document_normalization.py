from __future__ import annotations

from pathlib import Path

from kg_processor.application.document_normalization import (
    build_document_artifacts,
    ocr_trace_event,
)
from kg_processor.domain.documents import (
    InputFile,
    LayoutBlock,
    ParsedAsset,
    ParsedDocument,
    ParsedPage,
)


def test_build_document_artifacts_maps_pages_blocks_assets_and_trace() -> None:
    file = InputFile(
        id="file_1",
        path=Path("sample.pdf"),
        source_uri="file:///sample.pdf",
        checksum="abc",
        mime_type="application/pdf",
        size_bytes=123,
    )
    parsed = ParsedDocument(
        file_id="file_1",
        checksum="abc",
        source_uri="file:///sample.pdf",
        mime_type="application/pdf",
        pages=[
            ParsedPage(
                page_number=1,
                markdown="# Title",
                raw_text="Title",
                detected_language="en",
                blocks=[
                    LayoutBlock(
                        id="block_1",
                        page_number=1,
                        kind="heading",
                        text="Title",
                        bbox=(1.0, 2.0, 3.0, 4.0),
                        metadata={"level": 1},
                    )
                ],
            )
        ],
        assets=[
            ParsedAsset(
                id="asset_1",
                kind="image",
                page_number=1,
                uri="file:///figure.png",
                metadata={"caption": "Figure"},
            )
        ],
        provider_metadata={"provider": "test_ocr"},
    )

    artifacts = build_document_artifacts("graph", file, parsed, "ocr_cache_1", True)

    assert artifacts.document == {
        "id": "file_1",
        "graph_id": "graph",
        "file_id": "file_1",
        "checksum": "abc",
        "source_uri": "file:///sample.pdf",
        "mime_type": "application/pdf",
        "size_bytes": 123,
        "ocr_provider": "test_ocr",
        "kind": "document",
        "summary": None,
        "card": None,
        "related_file_ids": [],
        "folder": None,
        "provenance": "extracted",
    }
    assert artifacts.pages[0]["page_number"] == 1
    assert artifacts.pages[0]["detected_language"] == "en"
    assert artifacts.blocks == [
        {
            "id": "block_1",
            "graph_id": "graph",
            "file_id": "file_1",
            "page_number": 1,
            "kind": "heading",
            "text": "Title",
            "bbox": [1.0, 2.0, 3.0, 4.0],
            "metadata": {"level": 1},
        }
    ]
    assert artifacts.assets == [
        {
            "id": "asset_1",
            "graph_id": "graph",
            "file_id": "file_1",
            "kind": "image",
            "page_number": 1,
            "uri": "file:///figure.png",
            "metadata": {"caption": "Figure"},
        }
    ]
    assert artifacts.trace_event == {
        "stage": "ocr",
        "file_id": "file_1",
        "cache_id": "ocr_cache_1",
        "cache_hit": True,
        "provider": "test_ocr",
        "pages": 1,
        "assets": 1,
        "blocks": 1,
    }


def test_the_ocr_trace_says_how_a_documents_pictures_were_read() -> None:
    """Pictures the model could not read are counted where a run is looked into."""

    report = {"pictures": 3, "read": 1, "cached": 0, "failed": 1, "skipped": {"too_small": 1}}
    document = ParsedDocument(
        file_id="file_1",
        checksum="checksum",
        source_uri="file:///deck.pptx",
        mime_type="application/octet-stream",
        pages=[],
        provider_metadata={"provider": "builtin_text", "figure_reading": report},
    )
    file = InputFile(
        id="file_1",
        path=Path("deck.pptx"),
        source_uri="file:///deck.pptx",
        checksum="checksum",
        mime_type="application/octet-stream",
        size_bytes=1,
    )

    event = ocr_trace_event(file, document, "ocr_cache_1", False)

    assert event["figure_reading"] == report
