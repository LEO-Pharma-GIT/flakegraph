"""Protect stored ids behind the short ones a model reads and writes."""

from __future__ import annotations

import json
from typing import Any

from kg_processor.adapters.llm.short_ids import with_short_ids
from kg_processor.domain.ids import stable_id
from kg_processor.ports.llm import StructuredCompletionRequest, StructuredCompletionResult

_SOUP = stable_id("entity_mention", "soup")
_SPOON = stable_id("entity_mention", "spoon")
_CHUNK = stable_id("chunk", 1)


class _Provider:
    """Answer with whatever the test prepared, keeping the request it was sent."""

    def __init__(self, answer: dict[str, Any]) -> None:
        self.answer = answer
        self.request: StructuredCompletionRequest | None = None

    @with_short_ids
    def complete_structured(
        self, request: StructuredCompletionRequest
    ) -> StructuredCompletionResult:
        """Record the request and return the prepared answer."""

        self.request = request
        return StructuredCompletionResult(payload=self.answer)


def _request(payload: dict[str, Any], *ids: str, shared: int = 0) -> StructuredCompletionRequest:
    return StructuredCompletionRequest(
        task_name="t",
        model="m",
        system="s",
        user=json.dumps(payload, ensure_ascii=False),
        json_schema={"properties": {"id": {"type": "string", "enum": list(ids)}}},
        shared_prefix_chars=shared,
    )


def test_the_model_sees_short_ids_and_the_caller_stored_ones() -> None:
    """Rewrite prompt and schema alike, and restore every id in the answer."""

    provider = _Provider(
        {"relations": [{"source": "mention2", "chunk": "chunk1", "quote": "mention2 is hot"}]}
    )
    original = _request(
        {"chunks": [{"id": _CHUNK}], "entities": [{"id": _SOUP}, {"id": _SPOON}]}, _SPOON, _SOUP
    )

    result = provider.complete_structured(original)

    assert provider.request is not None
    assert json.loads(provider.request.user) == {
        "chunks": [{"id": "chunk1"}],
        "entities": [{"id": "mention1"}, {"id": "mention2"}],
    }
    assert provider.request.json_schema["properties"]["id"]["enum"] == ["mention2", "mention1"]
    # Only a whole value is an id; the words of a quote are the document's.
    assert result.payload == {
        "relations": [{"source": _SPOON, "chunk": _CHUNK, "quote": "mention2 is hot"}]
    }
    assert _SOUP in original.user


def test_a_document_keeps_its_own_words() -> None:
    """Leave ids inside document text alone, and avoid names the document uses."""

    text = f'the file "{_CHUNK}" and {_SOUP}'
    provider = _Provider({"id": "mention1"})

    result = provider.complete_structured(
        _request({"text": text, "name": "mention1", "id": _SOUP}, _SOUP)
    )

    assert provider.request is not None
    assert json.loads(provider.request.user) == {
        "text": text,
        "name": "mention1",
        "id": "mention2",
    }
    assert result.payload == {"id": "mention1"}


def test_the_shared_prefix_still_ends_where_it_did() -> None:
    """Keep the cache breakpoint at the same place in the shorter prompt."""

    payload = {"ontology": _CHUNK, "id": _SOUP}
    user = json.dumps(payload)
    provider = _Provider({})

    provider.complete_structured(_request(payload, shared=user.index(', "id"')))

    assert provider.request is not None
    shared = provider.request.user[: provider.request.shared_prefix_chars]
    assert shared == '{"ontology": "chunk1"'


def test_a_request_without_ids_is_sent_unchanged() -> None:
    """Pass a prompt that names no record through as it is."""

    provider = _Provider({"id": "mention1"})
    request = _request({"text": "soup"})

    assert provider.complete_structured(request).payload == {"id": "mention1"}
    assert provider.request is request
