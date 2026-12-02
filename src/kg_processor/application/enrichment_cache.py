# SPDX-License-Identifier: Apache-2.0
"""Durable per-call cache for extraction, document-context and enrichment LLM calls."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Mapping
from typing import Any, TypeVar

from pydantic import BaseModel

from kg_processor.domain.ids import sha256_hex, stable_id
from kg_processor.ports.cache import EnrichmentCacheKey, PipelineCache
from kg_processor.ports.llm import (
    CommunitySummaryRequest,
    CommunitySummaryResult,
    DescriptionMergeRequest,
    DescriptionMergeResult,
    LlmCapabilities,
    LlmProvider,
    StructuredCompletionRequest,
    StructuredCompletionResult,
)

_ResultT = TypeVar("_ResultT", bound=BaseModel)
_LOGGER = logging.getLogger(__name__)


class CachedEnrichmentLlmProvider:
    """Checkpoint each successful LLM response under a key derived from its request.

    A request carries its prompt, schema, model and sampling settings, so the same
    window in a retried batch finds its earlier answer however the files were
    grouped. Only responses are stored; a call that raises stores nothing and runs
    again next time. The cache is an optimization: when it cannot be read or
    written the call proceeds as if it were absent.
    """

    def __init__(
        self,
        delegate: LlmProvider,
        cache: PipelineCache,
        *,
        graph_id: str,
        provider: str,
        model: str,
        adapter_options: Mapping[str, Any] | None = None,
    ) -> None:
        self.delegate = delegate
        self.cache = cache
        self.graph_id = graph_id
        self.provider = provider
        self.model = model
        self.adapter_options = dict(adapter_options or {})

    def capabilities(self) -> LlmCapabilities:
        """Delegate structured-output capability discovery."""

        return self.delegate.capabilities()

    def complete_structured(
        self,
        request: StructuredCompletionRequest,
    ) -> StructuredCompletionResult:
        """Cache a strict structured completion: extraction windows and enrichment batches."""

        return self._cached_model_result(
            request.task_name,
            request.model_dump(mode="json"),
            StructuredCompletionResult,
            lambda: self.delegate.complete_structured(request),
        )

    def merge_entity_description(
        self,
        request: DescriptionMergeRequest,
    ) -> DescriptionMergeResult:
        """Cache a provider-native entity-description merge."""

        return self._cached_model_result(
            "description_merge",
            request.model_dump(mode="json"),
            DescriptionMergeResult,
            lambda: self.delegate.merge_entity_description(request),
        )

    def summarize_community(self, request: CommunitySummaryRequest) -> CommunitySummaryResult:
        """Cache a provider-native community report."""

        return self._cached_model_result(
            "community_report",
            request.model_dump(mode="json"),
            CommunitySummaryResult,
            lambda: self.delegate.summarize_community(request),
        )

    def _cached_model_result(
        self,
        stage: str,
        payload: dict[str, Any],
        result_type: type[_ResultT],
        produce: Callable[[], _ResultT],
    ) -> _ResultT:
        # Adapter options join the key only when the adapter has any, so keys
        # stored for providers without them stay valid.
        keyed = {**payload, "_adapter": self.adapter_options} if self.adapter_options else payload
        options_hash = sha256_hex(json.dumps(keyed, sort_keys=True, separators=(",", ":")))
        key = EnrichmentCacheKey(
            id=stable_id(
                "enrichment_cache",
                self.graph_id,
                stage,
                self.provider,
                self.model,
                options_hash,
            ),
            graph_id=self.graph_id,
            stage=stage,
            llm_provider=self.provider,
            model=self.model,
            options_hash=options_hash,
        )
        try:
            cached = self.cache.get_enrichment_result(key)
        except Exception:
            _LOGGER.warning("LLM cache read failed for %s; calling the model", stage, exc_info=True)
            cached = None
        if cached is not None:
            return result_type.model_validate(cached)
        result = produce()
        try:
            self.cache.put_enrichment_result(key, result.model_dump(mode="json"))
        except Exception:
            _LOGGER.warning("LLM cache write failed for %s; result not kept", stage, exc_info=True)
        return result
