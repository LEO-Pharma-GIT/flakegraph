"""A large batch's diagnostics fit Snowflake's 128 MB limit on one value.

A 100-file batch made hundreds of thousands of model calls. Its whole
per-window trace rode in one KG_EXTRACTION_TRACE payload and every call in one
KG_GRAPH_METRICS value, and the write failed after the extraction had finished.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from test_distributed_execution import _settings

from kg_processor.adapters.writers.snowflake_direct import build_snowflake_rows
from kg_processor.application.consumption import PERSISTED_EVENT_LIMIT
from kg_processor.application.graph_filter import EntityFilterResult, RelationFilterResult
from kg_processor.application.graph_merge import GraphAssemblyResult
from kg_processor.application.pipeline import KgProcessorPipeline, graph_extraction_trace
from kg_processor.domain.graph import ExtractionResult, GraphWriteBatch
from kg_processor.factories import build_pipeline

_SUMMARY = {"stage": "graph_extraction", "entities": 2, "relations": 1}


def _metadata(steps: int, decisions: int) -> dict[str, Any]:
    return {
        "strategy": "two_pass",
        "window_count": steps,
        "trace": [
            {"stage": "entity_extraction", "window_id": f"w{index}", "accepted_records": 3}
            for index in range(steps)
        ],
        "resolution_decisions": [
            {
                "left_id": f"a{index}",
                "right_id": f"b{index}",
                "same_entity": index % 2 == 0,
                "reason": "same compound name",
            }
            for index in range(decisions)
        ],
    }


def test_every_window_step_and_decision_becomes_its_own_trace_row() -> None:
    """Nothing recorded is dropped; the summary keeps the rest of the metadata."""

    events = graph_extraction_trace(dict(_SUMMARY), _metadata(steps=3, decisions=2))

    summary, *rest = events
    assert summary == {
        **_SUMMARY,
        "metadata": {"strategy": "two_pass", "window_count": 3},
        "extraction_steps": 3,
        "resolution_decisions": 2,
    }
    assert [event["stage"] for event in rest] == [
        "entity_extraction",
        "entity_extraction",
        "entity_extraction",
        "resolution_decision",
        "resolution_decision",
    ]
    assert [event.get("window_id") for event in rest[:3]] == ["w0", "w1", "w2"]
    assert rest[3] == {
        "stage": "resolution_decision",
        "left_id": "a0",
        "right_id": "b0",
        "same_entity": True,
        "reason": "same compound name",
    }


def test_metadata_without_steps_yields_the_summary_alone() -> None:
    """Extractors that record no steps keep their metadata unchanged."""

    assert graph_extraction_trace(dict(_SUMMARY), {"strategy": "single_pass"}) == [
        {
            **_SUMMARY,
            "metadata": {"strategy": "single_pass"},
            "extraction_steps": 0,
            "resolution_decisions": 0,
        }
    ]


def test_a_step_without_a_stage_is_kept_under_a_named_stage() -> None:
    """Rows are grouped by stage, so an unnamed item still gets one."""

    events = graph_extraction_trace(dict(_SUMMARY), {"trace": [{"window_id": "w0"}, "note"]})

    assert events[1:] == [
        {"stage": "graph_extraction_step", "detail": {"window_id": "w0"}},
        {"stage": "graph_extraction_step", "detail": "note"},
    ]


def _write_batch(pipeline: KgProcessorPipeline, trace: list[dict[str, Any]]) -> GraphWriteBatch:
    batch, _ = pipeline._build_write_batch(
        files_seen=1,
        documents_processed=1,
        document_rows=[
            {
                "file_id": "file-a",
                "source_uri": "synthetic://a",
                "checksum": "s",
                "mime_type": "application/pdf",
            }
        ],
        page_rows=[],
        block_rows=[],
        asset_rows=[],
        chunks=[],
        extraction=ExtractionResult(),
        entities=[],
        relations=[],
        entity_filter=EntityFilterResult([], []),
        relation_filter=RelationFilterResult([], []),
        assembly=GraphAssemblyResult([], [], [], [], [], []),
        descriptions_merged=0,
        communities=[],
        findings=[],
        trace=trace,
        ocr_cache_hits=0,
        extraction_cache_hit=False,
    )
    return batch


def test_a_large_batch_writes_no_oversized_value(tmp_path: Path) -> None:
    """Rows stay small however many calls the batch made, and totals count them all."""

    pipeline = build_pipeline(_settings(tmp_path))
    calls = PERSISTED_EVENT_LIMIT * 3
    for index in range(calls):
        pipeline.consumption.record(
            stage="graph_extraction",
            operation="completion",
            provider="fake",
            model="fake",
            file_id=f"file-{index}",
        )
    trace = graph_extraction_trace(dict(_SUMMARY), _metadata(steps=20_000, decisions=5_000))

    rows = build_snowflake_rows(_write_batch(pipeline, trace))

    consumption = rows["KG_GRAPH_METRICS"][0]["METRICS"]["consumption"]  # type: ignore[index]
    assert consumption["totals"]["calls"] == calls
    assert consumption["by_stage"]["graph_extraction"]["calls"] == calls
    assert len(consumption["events"]) == PERSISTED_EVENT_LIMIT
    assert consumption["event_count"] == calls
    assert consumption["events_truncated"] is True
    stages = [row["STAGE"] for row in rows["KG_EXTRACTION_TRACE"]]
    assert stages.count("entity_extraction") == 20_000
    assert stages.count("resolution_decision") == 5_000
    largest = max(
        len(json.dumps(row[column]))
        for table in ("KG_EXTRACTION_TRACE", "KG_GRAPH_METRICS", "KG_RUN_REPORT")
        for row in rows[table]
        for column in ("PAYLOAD", "METRICS", "REPORT")
        if column in row
    )
    assert largest < 1_000_000
    pipeline.close()


def test_steps_the_trace_already_holds_are_not_repeated() -> None:
    """Document context is traced before extraction and also sits in its metadata."""

    context = {"stage": "dataset_profile", "document_id": "d1", "columns": ["dose"]}
    window = {"stage": "entity_extraction", "window_id": "w0"}

    events = graph_extraction_trace(
        dict(_SUMMARY),
        {"trace": [dict(context), window]},
        already_recorded=[context],
    )

    assert events[1:] == [window]
    assert events[0]["extraction_steps"] == 1


def test_a_discarded_window_is_recorded_once(tmp_path: Path) -> None:
    """Window steps now sit in the trace and in the extractor's metadata alike."""

    window = {
        "stage": "entity_extraction",
        "window_id": "w0",
        "document_id": "file-a",
        "chunk_ids": ["chunk-a"],
        "input_records": 4,
        "accepted_records": 0,
        "record_actions": {"rejected": 4},
    }
    pipeline = build_pipeline(_settings(tmp_path))
    trace = graph_extraction_trace(dict(_SUMMARY), {"trace": [window]})
    batch, _ = pipeline._build_write_batch(
        files_seen=1,
        documents_processed=1,
        document_rows=[
            {
                "file_id": "file-a",
                "source_uri": "synthetic://a",
                "checksum": "s",
                "mime_type": "application/pdf",
            }
        ],
        page_rows=[],
        block_rows=[],
        asset_rows=[],
        chunks=[],
        extraction=ExtractionResult(provider_metadata={"trace": [dict(window)]}),
        entities=[],
        relations=[],
        entity_filter=EntityFilterResult([], []),
        relation_filter=RelationFilterResult([], []),
        assembly=GraphAssemblyResult([], [], [], [], [], []),
        descriptions_merged=0,
        communities=[],
        findings=[],
        trace=trace,
        ocr_cache_hits=0,
        extraction_cache_hit=False,
    )

    assert [row.window_id for row in batch.discarded_windows] == ["w0"]
    pipeline.close()
