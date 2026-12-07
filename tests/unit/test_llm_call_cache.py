"""The per-call LLM cache: keys, replay, and failures that must not end a call."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from llm_fakes import CountingLlm
from test_distributed_execution import _settings

from kg_processor.adapters.cache.snowflake import (
    SnowflakeCache,
    build_enrichment_cache_insert_statement,
)
from kg_processor.adapters.files.local import LocalFileSource
from kg_processor.adapters.llm.fake import FakeLlmProvider
from kg_processor.application.cache_keys import llm_adapter_options
from kg_processor.application.enrichment_cache import CachedEnrichmentLlmProvider
from kg_processor.application.progress import NullProgressSink
from kg_processor.config.settings import CacheSettings, LlmSettings
from kg_processor.domain.distributed import TaskStage
from kg_processor.domain.extraction import ExtractionObservations
from kg_processor.domain.stages import ExtractedDocumentShard
from kg_processor.factories import build_distributed_pipeline
from kg_processor.ports.cache import EnrichmentCacheKey
from kg_processor.ports.llm import StructuredCompletionRequest, StructuredCompletionResult


class _Counting(FakeLlmProvider):
    def __init__(self) -> None:
        self.calls = 0

    def complete_structured(
        self, request: StructuredCompletionRequest
    ) -> StructuredCompletionResult:
        self.calls += 1
        return super().complete_structured(request)


class _MemoryCache:
    def __init__(self) -> None:
        self.rows: dict[str, dict[str, object]] = {}
        self.keys: list[EnrichmentCacheKey] = []

    def get_enrichment_result(self, key: EnrichmentCacheKey) -> dict[str, object] | None:
        return self.rows.get(key.id)

    def put_enrichment_result(self, key: EnrichmentCacheKey, result: dict[str, object]) -> None:
        self.keys.append(key)
        self.rows[key.id] = result


class _BrokenCache:
    def get_enrichment_result(self, key: EnrichmentCacheKey) -> dict[str, object] | None:
        raise RuntimeError("warehouse unavailable")

    def put_enrichment_result(self, key: EnrichmentCacheKey, result: dict[str, object]) -> None:
        raise RuntimeError("warehouse unavailable")


def _request(user: str = "Alice Smith works at Acme Corp.") -> StructuredCompletionRequest:
    return StructuredCompletionRequest(
        task_name="entity_extraction",
        model="fake",
        system="Extract entities.",
        user=user,
        json_schema={"type": "object"},
    )


def _cached(cache: Any, delegate: Any, **options: Any) -> CachedEnrichmentLlmProvider:
    return CachedEnrichmentLlmProvider(
        delegate, cache, graph_id="g1", provider="fake", model="fake", **options
    )


def test_a_repeated_request_is_answered_from_the_cache() -> None:
    delegate, cache = _Counting(), _MemoryCache()
    llm = _cached(cache, delegate)

    first = llm.complete_structured(_request())
    again = llm.complete_structured(_request())
    llm.complete_structured(_request("Bob Jones works at Beta Corp."))

    assert delegate.calls == 2
    assert again == first
    assert [key.stage for key in cache.keys] == ["entity_extraction", "entity_extraction"]


def test_an_unreadable_cache_never_fails_the_call() -> None:
    delegate = _Counting()

    result = _cached(_BrokenCache(), delegate).complete_structured(_request())

    assert delegate.calls == 1
    assert result.payload


def test_adapter_options_join_the_key_only_when_the_adapter_has_any() -> None:
    plain, first, second = _MemoryCache(), _MemoryCache(), _MemoryCache()
    _cached(plain, _Counting()).complete_structured(_request())
    _cached(
        first, _Counting(), adapter_options={"endpoint": "https://a.example"}
    ).complete_structured(_request())
    _cached(
        second, _Counting(), adapter_options={"endpoint": "https://b.example"}
    ).complete_structured(_request())
    unchanged = _Counting()
    _cached(plain, unchanged, adapter_options={}).complete_structured(_request())

    assert len({plain.keys[0].id, first.keys[0].id, second.keys[0].id}) == 3
    assert unchanged.calls == 0


@pytest.mark.parametrize(
    ("provider", "expected"),
    [
        ("snowflake_cortex", {}),
        (
            "azure_openai",
            {"endpoint": "https://a.example/v1", "max_output_tokens": 1000, "api_version": "v1"},
        ),
    ],
)
def test_adapter_options_leave_credentials_out(provider: str, expected: dict[str, Any]) -> None:
    settings = LlmSettings(
        endpoint="https://a.example/v1/",
        max_output_tokens=1000,
        api_version="v1",
        api_key="synthetic-secret",
    )

    assert llm_adapter_options(provider, settings) == expected


class _Cursor:
    def __init__(self, log: list[tuple[str, list[object]]]) -> None:
        self.log = log

    def __enter__(self) -> _Cursor:
        return self

    def __exit__(self, *_: object) -> None:
        return None

    def execute(self, sql: str, params: list[object]) -> None:
        self.log.append((sql, params))


def test_snowflake_stores_a_response_with_an_insert_that_skips_known_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Concurrent windows insert rows; MERGEs on one table would run one at a time."""

    log: list[tuple[str, list[object]]] = []
    cache = SnowflakeCache.__new__(SnowflakeCache)
    monkeypatch.setattr(
        cache,
        "_connections",
        type("C", (), {"cursor": lambda *_a, **_k: _Cursor(log)})(),
        raising=False,
    )
    key = EnrichmentCacheKey(
        id="k1",
        graph_id="g1",
        stage="entity_extraction",
        llm_provider="p",
        model="m",
        options_hash="h",
    )

    cache.put_enrichment_result(key, {"entities": []})

    ((sql, params),) = log
    assert sql == build_enrichment_cache_insert_statement()
    assert sql.startswith("INSERT INTO KG_ENRICHMENT_CACHE")
    assert "MERGE" not in sql
    assert params == ["k1", "g1", "entity_extraction", "p", "m", "h", '{"entities":[]}', "k1"]


def test_distributed_windows_and_local_finalize_replay_paid_calls(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A retried extraction window or finalize answers from the per-call cache."""

    settings = _settings(tmp_path).model_copy(
        update={"cache": CacheSettings(provider="local", path=tmp_path / "cache")}
    )
    inputs = tmp_path / "input"
    inputs.mkdir()
    (inputs / "source.txt").write_text(
        "Alpha Corp partners with Beta Ltd. Alpha Corporation acquired Gamma Labs."
    )
    llm = CountingLlm()
    monkeypatch.setattr("kg_processor.factories.build_llm_provider", lambda *_args: llm)
    stages = {
        TaskStage.PREPARE_DOCUMENT,
        TaskStage.EXTRACT_ENTITY_WINDOW,
        TaskStage.EXTRACT_RELATION_WINDOW,
        TaskStage.FINALIZE_GRAPH,
    }
    pipeline = build_distributed_pipeline(settings, stages, progress_sink=NullProgressSink())
    try:
        prepared = pipeline.prepare_documents(LocalFileSource(inputs).list_files())

        def attempt() -> tuple[int, Any, Any, Any]:
            before = llm.structured_calls
            entities = pipeline.extract_window_entities(prepared)
            relations = pipeline.extract_window_relations(prepared, entities.entities)
            shard = ExtractedDocumentShard(
                prepared=prepared,
                observations=ExtractionObservations(
                    entities=entities.entities,
                    relations=relations.relations,
                    chunk_count=len(prepared.chunks),
                    window_count=1,
                ),
            )
            batch = pipeline.finalize_document_shards([shard], write=False)
            return llm.structured_calls - before, entities, relations, batch

        first_calls, *first = attempt()
        retry_calls, *retry = attempt()
    finally:
        pipeline.close()

    assert first_calls > 0
    assert retry_calls == 0
    assert retry[:2] == first[:2]
    # The run report differs only in timings and in the calls metered.
    assert retry[2].model_dump(exclude={"run_report"}) == first[2].model_dump(
        exclude={"run_report"}
    )
