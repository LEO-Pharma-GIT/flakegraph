# SPDX-License-Identifier: Apache-2.0
"""Show a model short record ids in place of stored ones, and read them back.

A stored id is a prefix and 32 hex characters, some thirty tokens of noise that a
model has to copy exactly. A relation names two entities and a chunk, so its ids
were a third of what the model wrote, and an entity list was mostly ids.
"""

from __future__ import annotations

import functools
import json
import re
from collections import defaultdict
from collections.abc import Callable
from typing import Any

from kg_processor.ports.llm import StructuredCompletionRequest, StructuredCompletionResult

# A whole JSON string that is one stored id. Text quoted from a document keeps
# whatever it says: its own quotation marks are escaped.
_STORED_ID = re.compile(r'(?<!\\)"((?:[a-z]+_)*([a-z]+)_[0-9a-f]{32})"')


def with_short_ids[ProviderT](
    complete: Callable[[ProviderT, StructuredCompletionRequest], StructuredCompletionResult],
) -> Callable[[ProviderT, StructuredCompletionRequest], StructuredCompletionResult]:
    """Send a structured request with short ids and restore the stored ones in its answer.

    Ids are numbered in the order the prompt first names them, so a request
    always reads the same. Callers, caches and traces see stored ids only.
    """

    @functools.wraps(complete)
    def completed(
        provider: ProviderT, request: StructuredCompletionRequest
    ) -> StructuredCompletionResult:
        shorter, stored = _shortened(request)
        result = complete(provider, shorter)
        return result.model_copy(update={"payload": _restored(result.payload, stored)})

    return completed


def _shortened(
    request: StructuredCompletionRequest,
) -> tuple[StructuredCompletionRequest, dict[str, str]]:
    """Rewrite a request's ids; return it with the stored id behind each short one."""

    schema = json.dumps(request.json_schema, ensure_ascii=False)
    short: dict[str, str] = {}
    counts: dict[str, int] = defaultdict(int)

    def handle(match: re.Match[str]) -> str:
        stored, kind = match.groups()
        while stored not in short:
            counts[kind] += 1
            candidate = f"{kind}{counts[kind]}"
            # A document may use the same word for something of its own.
            if f'"{candidate}"' not in request.user:
                short[stored] = candidate
        return f'"{short[stored]}"'

    prefix = _STORED_ID.sub(handle, request.user[: request.shared_prefix_chars])
    rest = _STORED_ID.sub(handle, request.user[request.shared_prefix_chars :])
    schema = _STORED_ID.sub(handle, schema)
    if not short:
        return request, {}
    return (
        request.model_copy(
            update={
                "user": prefix + rest,
                "json_schema": json.loads(schema),
                "shared_prefix_chars": len(prefix),
            }
        ),
        {candidate: stored for stored, candidate in short.items()},
    )


def _restored(value: Any, stored: dict[str, str]) -> Any:
    """Put stored ids back wherever an answer's whole value is a short one."""

    if isinstance(value, dict):
        return {key: _restored(item, stored) for key, item in value.items()}
    if isinstance(value, list):
        return [_restored(item, stored) for item in value]
    return stored.get(value, value) if isinstance(value, str) else value
