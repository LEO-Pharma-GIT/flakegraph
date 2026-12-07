"""Each document gets a catalogue card, written from its text and kept as its summary."""

from __future__ import annotations

import json

from kg_processor.application.content_kinds import annotate_documents
from kg_processor.application.document_cards import (
    DOCUMENT_CARD_STAGE,
    DOCUMENT_CARD_TASK,
    DocumentCard,
    card_event,
    card_outline,
    document_card_request,
    document_card_schema,
    document_pages,
    render_card,
)
from kg_processor.application.prompt_registry import get_prompt_template
from kg_processor.domain.graph import Chunk


def _chunk(page: int, index: int, content: str, start: int = 0) -> Chunk:
    return Chunk(
        id=f"chunk_{page}_{index}",
        file_id="file_1",
        page_number=page,
        chunk_index=index,
        content=content,
        start_offset=start,
        end_offset=start + len(content),
        token_count=len(content.split()),
        content_hash=f"hash_{page}_{index}",
    )


def test_overlapping_chunks_of_a_page_are_read_once() -> None:
    page = "Alpha beta gamma delta epsilon"
    chunks = [_chunk(1, 0, page[:16]), _chunk(1, 1, page[11:], start=11)]

    assert document_pages(chunks) == [(1, page)]


def test_a_short_document_is_shown_whole_and_a_long_one_by_page_openings() -> None:
    short = [_chunk(1, 0, "Short page one."), _chunk(2, 1, "Short page two.")]
    assert card_outline(short, 1000) == [
        {"page": 1, "text": "Short page one."},
        {"page": 2, "text": "Short page two."},
    ]

    long_pages = [_chunk(page, page, ("word " * 400).strip()) for page in range(1, 11)]
    outline = card_outline(long_pages, 2000)
    assert [item["page"] for item in outline] == list(range(1, 11))
    assert all(len(item["text"]) <= 202 for item in outline)
    assert outline[0]["text"].endswith(" …")


def test_the_request_names_the_document_and_carries_its_pages() -> None:
    request = document_card_request(
        [_chunk(1, 0, "Annual review of orchard yields.")],
        file_name="review.pdf",
        location="farms/review.pdf",
        max_characters=1000,
        model="model",
        timeout_seconds=30,
        seed=1,
    )

    payload = json.loads(request.user)
    assert payload["file_name"] == "review.pdf"
    assert payload["text"] == [{"page": 1, "text": "Annual review of orchard yields."}]
    assert request.task_name == "document_card"
    assert set(request.json_schema["properties"]) >= {"title", "key_findings", "method"}


def test_a_card_renders_as_labelled_lines_and_skips_empty_fields() -> None:
    card = DocumentCard(
        title="Orchard yields 2025",
        document_type="report",
        about="Yields of three orchards over one season.",
        places=["North valley", "  "],
        key_findings=["Yield rose 12% on irrigated plots.", ""],
    )

    assert render_card(card) == (
        "Title: Orchard yields 2025\n"
        "Type: report\n"
        "About: Yields of three orchards over one season.\n"
        "Places: North valley\n"
        "Key findings:\n"
        "- Yield rose 12% on irrigated plots."
    )


def test_a_document_row_takes_its_card_and_a_dataset_keeps_its_profile() -> None:
    rows = [
        {"file_id": "doc", "kind": "document", "source_uri": "a/report.pdf"},
        {"file_id": "sheet", "kind": "dataset", "source_uri": "a/sheet.csv"},
    ]
    trace = [
        card_event("doc", DocumentCard(title="Report", about="About things.")),
        {"stage": "dataset_profile", "document_id": "sheet", "kind": "other", "summary": "Rows."},
        {"stage": DOCUMENT_CARD_STAGE, "document_id": "sheet", "summary": "ignored"},
    ]

    annotated = {row["file_id"]: row for row in annotate_documents(rows, trace)}
    assert annotated["doc"]["summary"] == "Title: Report\nAbout: About things."
    assert annotated["sheet"]["summary"] == "Rows."


def test_a_card_records_organizations_by_role_samples_and_its_own_date() -> None:
    card = DocumentCard.model_validate(
        {
            "title": "Orchard yields 2025",
            "date": "2025-10",
            "period": "May to September 2025",
            "organizations": [
                {"name": "Field Lab", "role": "author"},
                {"name": "Valley Growers", "role": "commissioner"},
                {"name": "Seed Bank", "role": "source"},
            ],
            "samples": [
                {"group": "orchard owners", "count": 12},
                {"group": "plots", "count": None},
            ],
        }
    )

    assert render_card(card) == (
        "Title: Orchard yields 2025\n"
        "Date: 2025-10\n"
        "Period: May to September 2025\n"
        "Prepared by: Field Lab\n"
        "Prepared for: Valley Growers\n"
        "Sources cited: Seed Bank\n"
        "Sample: orchard owners (12); plots"
    )
    event = card_event("doc", card)
    assert json.loads(event["card_json"])["organizations"][2] == {
        "name": "Seed Bank",
        "role": "source",
    }
    roles = document_card_schema()["properties"]["organizations"]["items"]["properties"]["role"][
        "enum"
    ]
    assert roles == ["author", "commissioner", "subject", "source", "other"]


def test_a_document_row_keeps_its_card_record_as_json() -> None:
    rows = [{"file_id": "doc", "kind": "document", "source_uri": "a/report.pdf"}]
    trace = [card_event("doc", DocumentCard(title="Report", date="2024"))]

    [row] = annotate_documents(rows, trace)
    assert json.loads(row["card"])["date"] == "2024"
    assert annotate_documents([{"file_id": "other"}], trace)[0]["card"] is None


def test_a_card_that_says_nothing_is_no_record() -> None:
    trace = [card_event("doc", DocumentCard())]

    assert annotate_documents([{"file_id": "doc"}], trace)[0]["card"] is None


def test_a_card_records_where_its_date_comes_from() -> None:
    def dated(date: str, source: str) -> str:
        card = DocumentCard.model_validate(
            {"title": "Study 7", "date": date, "date_source": source}
        )
        return render_card(card).splitlines()[1]

    assert dated("2024-03", "document") == "Date: 2024-03 (stated in the document)"
    assert dated("2024-03-15", "file_name") == "Date: 2024-03-15 (from the file name)"
    assert dated("2024", "period_label") == "Date: 2024 (from a wave or period label)"
    # A card written before dates recorded their source reads as it did.
    assert render_card(DocumentCard(title="Study 7", date="2024")).splitlines()[1] == "Date: 2024"
    assert (
        json.loads(
            card_event("doc", DocumentCard(date="2024", date_source="file_name"))["card_json"]
        )["date_source"]
        == "file_name"
    )
    source = document_card_schema()["properties"]["date_source"]
    assert source["enum"] == ["document", "file_name", "period_label", ""]


def test_the_prompt_asks_for_every_field_of_the_card() -> None:
    prompt = get_prompt_template(DOCUMENT_CARD_TASK).text

    for field in document_card_schema()["properties"]:
        assert f"\n{field} - " in prompt, field
    # Only a credit makes an author; norms and benchmarks an organization supplies make it a source.
    assert "Only a credit makes an author" in prompt
