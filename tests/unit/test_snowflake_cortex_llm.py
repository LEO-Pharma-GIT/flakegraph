from __future__ import annotations

import httpx
import pytest
from snowflake_fakes import CONFIG, FakeCortexServer, completion_reply, sse_reply

from kg_processor.adapters.llm.openai_common import ChatResponseError
from kg_processor.adapters.llm.snowflake_cortex import (
    SnowflakeCortexLlmProvider,
    _completion_from_events,
    _completion_from_message_events,
    _snowflake_json_schema,
)
from kg_processor.adapters.snowflake_cortex_rest import CortexRestError
from kg_processor.ports.llm import (
    CommunitySummaryRequest,
    DescriptionMergeRequest,
    ImageInput,
    RefusedChatResponseError,
    StructuredCompletionRequest,
    TruncatedChatResponseError,
)


def _extraction_request(**overrides: object) -> StructuredCompletionRequest:
    fields: dict[str, object] = {
        "task_name": "entity_extraction",
        "model": "llama3.3-70b",
        "system": "Extract grounded entities.",
        "user": "Document text",
        "json_schema": {
            "type": "object",
            "properties": {
                "records": {"type": "array", "maxItems": 10, "items": {"type": "string"}}
            },
            "required": ["records"],
        },
        "prompt_metadata": {"prompt_revision": "entity@1"},
    }
    fields.update(overrides)
    return StructuredCompletionRequest.model_validate(fields)


def test_snowflake_cortex_sends_a_structured_completion_to_the_rest_endpoint() -> None:
    """Cortex should receive the joined prompt, sampling settings, and a strict schema."""

    server = FakeCortexServer(
        completion_reply(
            {"records": ["Alice"]},
            usage={"prompt_tokens": 9, "completion_tokens": 3, "total_tokens": 12},
        )
    )
    provider = _provider(server)

    result = provider.complete_structured(_extraction_request())

    request = server.requests[0]
    assert request.method == "POST"
    assert str(request.url) == (
        "https://example-account.snowflakecomputing.com/api/v2/cortex/inference:complete"
    )
    assert request.headers["Authorization"] == "Bearer token-0"
    assert "text/event-stream" in request.headers["Accept"]
    body = server.bodies[0]
    assert body["model"] == "llama3.3-70b"
    assert body["messages"] == [
        {"role": "user", "content": "Extract grounded entities.\n\nDocument text"}
    ]
    assert body["temperature"] == 0.0
    # The request's budget and room to think, at what Cortex allows.
    assert body["max_tokens"] == 8192
    assert body["stream"] is True
    assert body["response_format"]["type"] == "json"
    schema = body["response_format"]["schema"]
    assert schema["required"] == ["records"]
    assert schema["additionalProperties"] is False
    assert "maxItems" not in schema["properties"]["records"]
    assert result.payload == {"records": ["Alice"]}
    assert result.usage.prompt_tokens == 9
    assert result.usage.completion_tokens == 3
    assert result.usage.total_tokens == 12
    assert result.provider_metadata["usage"] == {
        "prompt_tokens": 9,
        "completion_tokens": 3,
        "total_tokens": 12,
    }
    assert result.provider_metadata["model"] == "llama3.3-70b"
    assert result.provider_metadata["prompt_revision"] == "entity@1"
    provider.close()
    assert server.credentials.closed


def test_snowflake_cortex_applies_the_requested_completion_timeout() -> None:
    """The port contract's per-request timeout must bound the HTTP call.

    A stalled completion otherwise holds an extraction thread for the whole
    retry budget instead of failing the one attempt.
    """

    server = FakeCortexServer(completion_reply({"records": []}))

    _provider(server).complete_structured(_extraction_request(timeout_seconds=42))

    assert server.requests[0].extensions["timeout"]["read"] == 42


def test_snowflake_cortex_bounds_enrichment_calls_without_a_request_timeout() -> None:
    """Enrichment carries no per-request timeout, so the adapter's own applies."""

    server = FakeCortexServer(completion_reply({"description": "Grounded."}))
    provider = SnowflakeCortexLlmProvider(
        CONFIG, "llama3.3-70b", timeout_seconds=77, client=server.client()
    )

    provider.merge_entity_description(
        DescriptionMergeRequest(
            entity_name="Alice",
            entity_type="PERSON",
            descriptions=["Alice is present."],
            evidence=[],
        )
    )

    assert server.requests[0].extensions["timeout"]["read"] == 77


def test_snowflake_cortex_regenerates_after_output_validation_failure() -> None:
    """Cortex's 422 for schema-invalid model output enters the shared repair loop."""

    server = FakeCortexServer(
        httpx.Response(
            422,
            json={"message": "json mode output validation error: invalid JSON"},
        ),
        completion_reply({"records": ["Alice"]}, usage={"total_tokens": 5}),
    )

    result = _provider(server).complete_structured(_extraction_request())

    assert len(server.requests) == 2
    assert result.payload == {"records": ["Alice"]}
    assert result.provider_metadata["format_repair_attempts"] == 1


def test_snowflake_cortex_reports_truncation_instead_of_regenerating() -> None:
    """A reply cut at the output limit truncates identically when repeated."""

    server = FakeCortexServer(
        sse_reply(
            {
                "model": "llama3.3-70b",
                "choices": [{"delta": {"content": '{"records": ["Al'}, "finish_reason": "length"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 4096},
            }
        )
    )

    with pytest.raises(TruncatedChatResponseError) as caught:
        _provider(server).complete_structured(_extraction_request())

    assert len(server.requests) == 1
    assert caught.value.usage.completion_tokens == 4096  # type: ignore[attr-defined]


def test_snowflake_cortex_fails_permanent_errors_without_retrying() -> None:
    """A missing grant cannot be fixed by asking again, and the error says what to fix."""

    server = FakeCortexServer(
        httpx.Response(403, json={"message": "Not Authorized", "code": "399504"})
    )

    with pytest.raises(CortexRestError, match="CORTEX_USER") as caught:
        _provider(server).complete_structured(_extraction_request())

    assert len(server.requests) == 1
    assert caught.value.status_code == 403
    assert "completion with model llama3.3-70b" in str(caught.value)


def test_snowflake_cortex_summarizes_community() -> None:
    server = FakeCortexServer(
        completion_reply(
            {
                "title": "Acme",
                "summary": "Acme community",
                "rating": 8,
                "rating_explanation": "Important because Alice anchors Acme.",
                "findings": [{"summary": "Finding", "explanation": "Because"}],
                "suggested_questions": ["Who anchors Acme?"],
            },
            usage={"prompt_tokens": 100, "completion_tokens": 20},
        )
    )

    summary = _provider(server).summarize_community(
        CommunitySummaryRequest(title_seed="Acme", members=["Alice", "Acme"], relations=[])
    )

    body = server.bodies[0]
    assert body["max_tokens"] == 2048
    assert body["temperature"] == 0
    assert body["response_format"]["schema"]["required"] == [
        "title",
        "summary",
        "rating",
        "rating_explanation",
        "findings",
        "suggested_questions",
    ]
    assert summary.title == "Acme"
    assert summary.rating == 8
    assert summary.findings == [("Finding", "Because")]
    assert summary.suggested_questions == ["Who anchors Acme?"]
    assert summary.usage.total_tokens == 120
    assert summary.provider_metadata["prompt_name"] == "community_report"


def test_snowflake_cortex_clamps_out_of_range_community_rating() -> None:
    """Do not let one provider rating violate the Community domain contract."""

    server = FakeCortexServer(
        completion_reply(
            {
                "title": "Acme",
                "summary": "Acme community",
                "rating": 99,
                "rating_explanation": "Provider exceeded the scale.",
                "findings": [],
                "suggested_questions": [],
            }
        )
    )

    summary = _provider(server).summarize_community(
        CommunitySummaryRequest(title_seed="Acme", members=["Acme"], relations=[])
    )

    assert summary.rating == 10.0


def test_snowflake_cortex_merges_entity_description() -> None:
    server = FakeCortexServer(
        completion_reply(
            {"description": "Alice Smith works at Acme Corp."},
            usage={"prompt_tokens": 40, "completion_tokens": 8, "total_tokens": 48},
        )
    )

    result = _provider(server).merge_entity_description(
        DescriptionMergeRequest(
            entity_name="Alice Smith",
            entity_type="PERSON",
            descriptions=["Alice is present.", "Alice works at Acme Corp."],
            evidence=["Alice Smith works at Acme Corp."],
        )
    )

    body = server.bodies[0]
    assert "merge observed descriptions" in body["messages"][0]["content"]
    assert body["response_format"]["schema"]["required"] == ["description"]
    assert result.description == "Alice Smith works at Acme Corp."
    assert result.usage.total_tokens == 48
    assert result.provider_metadata["usage"]["total_tokens"] == 48
    assert result.provider_metadata["prompt_name"] == "entity_description_merge"


def test_snowflake_cortex_drops_null_enrichment_strings() -> None:
    description_server = FakeCortexServer(completion_reply({"description": None}))
    description = _provider(description_server).merge_entity_description(
        DescriptionMergeRequest(
            entity_name="Alice",
            entity_type="PERSON",
            descriptions=["Alice is present."],
            evidence=[],
        )
    )
    summary_server = FakeCortexServer(
        completion_reply(
            {
                "title": None,
                "summary": None,
                "rating": None,
                "rating_explanation": None,
                "findings": [{"summary": None, "explanation": None}],
                "suggested_questions": [None, "Valid question?"],
            }
        )
    )
    summary = _provider(summary_server).summarize_community(
        CommunitySummaryRequest(title_seed="Fallback", members=[], relations=[])
    )

    assert description.description == ""
    assert summary.title == "Fallback"
    assert summary.summary == ""
    assert summary.rating_explanation == ""
    assert summary.findings == [("", "")]
    assert summary.suggested_questions == ["Valid question?"]


def test_snowflake_cortex_reads_a_non_streamed_reply() -> None:
    """A single JSON body is read the same way as a stream of deltas."""

    completion, metadata = _completion_from_events(
        [
            {
                "model": "mistral-large2",
                "choices": [{"message": {"content": '{"ok": true}'}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 4, "completion_tokens": 2},
            }
        ]
    )

    assert completion.content == '{"ok": true}'
    assert completion.usage.total_tokens == 6
    assert metadata == {
        "model": "mistral-large2",
        "usage": {"prompt_tokens": 4, "completion_tokens": 2},
    }


def test_snowflake_cortex_reads_content_list_deltas() -> None:
    completion, _metadata = _completion_from_events(
        [
            {"choices": [{"delta": {"content_list": [{"type": "text", "text": '{"ok":'}]}}]},
            {"choices": [{"delta": {"content_list": [{"type": "text", "text": " true}"}]}}]},
        ]
    )

    assert completion.content == '{"ok": true}'


def test_snowflake_cortex_reports_billed_usage_for_an_empty_reply() -> None:
    """An empty reply was still billed, so its usage travels with the failure."""

    with pytest.raises(ChatResponseError, match="no content") as caught:
        _completion_from_events(
            [{"choices": [{"delta": {"content": ""}}], "usage": {"prompt_tokens": 30}}]
        )

    assert caught.value.usage.prompt_tokens == 30


def test_snowflake_cortex_removes_only_unsupported_schema_constraints() -> None:
    """Project full contracts onto Cortex's documented JSON Schema subset."""

    schema = _snowflake_json_schema(
        {
            "type": "object",
            "properties": {
                "name": {"type": "string", "maxLength": 160},
                "score": {"type": "number", "minimum": 0, "maximum": 1},
                "items": {
                    "type": "array",
                    "maxItems": 10,
                    "items": {"type": "string"},
                },
            },
            "required": ["name", "score", "items"],
        }
    )

    assert schema["additionalProperties"] is False
    assert schema["required"] == ["name", "score", "items"]
    assert schema["properties"]["name"] == {"type": "string"}
    assert schema["properties"]["score"] == {"type": "number"}
    assert schema["properties"]["items"] == {
        "type": "array",
        "items": {"type": "string"},
    }


def test_snowflake_cortex_leaves_generated_ids_out_of_schema_enums() -> None:
    """Cortex runs away decoding long id enums; types and verdicts stay enumerated."""

    ids = ["relation_observation_" + "a" * 32, "relation_observation_" + "b" * 32]
    schema = _snowflake_json_schema(
        {
            "type": "object",
            "properties": {
                "decisions": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "relation_id": {"type": "string", "enum": ids},
                            "verdict": {"type": "string", "enum": ["supported", "insufficient"]},
                            "type": {"type": "string", "enum": ["PERSON", "ORGANIZATION"]},
                        },
                        "required": ["relation_id", "verdict", "type"],
                    },
                }
            },
            "required": ["decisions"],
        }
    )

    item = schema["properties"]["decisions"]["items"]["properties"]
    assert item["relation_id"] == {"type": "string"}
    assert item["verdict"]["enum"] == ["supported", "insufficient"]
    assert item["type"]["enum"] == ["PERSON", "ORGANIZATION"]


def test_snowflake_cortex_sends_a_nullable_field_as_its_value_type() -> None:
    """Cortex refuses anyOf with null, so a nullable field is sent as its type."""

    schema = _snowflake_json_schema(
        {
            "type": "object",
            "properties": {
                "canonical_name": {
                    "anyOf": [{"type": "string"}, {"type": "null"}],
                    "title": "Name",
                },
                "either": {"anyOf": [{"type": "string"}, {"type": "number"}]},
            },
            "required": ["canonical_name", "either"],
        }
    )

    assert schema["properties"]["canonical_name"] == {"type": "string", "title": "Name"}
    assert schema["properties"]["either"] == {"anyOf": [{"type": "string"}, {"type": "number"}]}


def _provider(server: FakeCortexServer) -> SnowflakeCortexLlmProvider:
    """Build an adapter bound to a deterministic fake Cortex endpoint."""

    return SnowflakeCortexLlmProvider(CONFIG, "llama3.3-70b", client=server.client())


def _message_reply(text: str, *, stop_reason: str = "end_turn") -> httpx.Response:
    """A Messages API reply streamed the way Cortex streams it."""

    middle = len(text) // 2
    return sse_reply(
        {
            "type": "message_start",
            "message": {
                "model": "claude-sonnet-5-5",
                "content": [],
                "usage": {"input_tokens": 11, "output_tokens": 1},
            },
        },
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "text_delta", "text": text[:middle]},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "text_delta", "text": text[middle:]},
        },
        {
            "type": "message_delta",
            "delta": {"stop_reason": stop_reason},
            "usage": {"output_tokens": 7},
        },
        {"type": "message_stop"},
    )


def test_snowflake_cortex_sends_a_claude_request_to_the_messages_api() -> None:
    """Claude goes to the Messages API with its system prompt, pictures and schema."""

    server = FakeCortexServer(_message_reply('{"records": ["Alice"]}'))
    provider = SnowflakeCortexLlmProvider(CONFIG, "claude-sonnet-5-5", client=server.client())

    result = provider.complete_structured(
        _extraction_request(
            model="claude-sonnet-5-5",
            images=[ImageInput(media_type="image/png", data_base64="aGVsbG8=")],
        )
    )

    assert str(server.requests[0].url) == (
        "https://example-account.snowflakecomputing.com/api/v2/cortex/v1/messages"
    )
    body = server.bodies[0]
    assert body["model"] == "claude-sonnet-5-5"
    # Marked for caching: every window of a stage sends the same system prompt.
    assert body["system"] == [
        {
            "type": "text",
            "text": "Extract grounded entities.",
            "cache_control": {"type": "ephemeral"},
        }
    ]
    assert body["messages"] == [
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": "image/png", "data": "aGVsbG8="},
                },
                {"type": "text", "text": "Document text"},
            ],
        }
    ]
    assert body["stream"] is True
    # The request's budget plus room to think, under the Messages API ceiling.
    assert body["max_tokens"] == 4096 + 16384
    schema = body["output_config"]["format"]["schema"]
    assert body["output_config"]["format"]["type"] == "json_schema"
    assert schema["additionalProperties"] is False
    assert "maxItems" not in schema["properties"]["records"]
    assert "response_format" not in body
    assert "temperature" not in body
    assert result.payload == {"records": ["Alice"]}
    assert result.usage.prompt_tokens == 11
    assert result.usage.completion_tokens == 7
    assert result.provider_metadata["model"] == "claude-sonnet-5-5"
    assert provider.capabilities().supports_images


def test_snowflake_cortex_caches_the_opening_every_window_shares() -> None:
    """The ontology that opens each window's message is cached with the system prompt."""

    server = FakeCortexServer(_message_reply('{"records": []}'))
    provider = SnowflakeCortexLlmProvider(CONFIG, "claude-haiku-5-5", client=server.client())
    shared = 'INPUT_JSON:\n{"entity_types": ["PERSON"]'

    provider.complete_structured(
        _extraction_request(
            model="claude-haiku-5-5",
            user=f'{shared}, "chunks": ["Alice"]}}',
            shared_prefix_chars=len(shared),
        )
    )

    assert server.bodies[0]["messages"][0]["content"] == [
        {"type": "text", "text": shared, "cache_control": {"type": "ephemeral"}},
        {"type": "text", "text": ', "chunks": ["Alice"]}'},
    ]


def test_snowflake_cortex_counts_cached_prompt_tokens_as_prompt() -> None:
    """Cortex leaves cache reads and writes out of input_tokens; they are still prompt."""

    completion, metadata = _completion_from_message_events(
        [
            {
                "type": "message",
                "content": [{"type": "text", "text": "{}"}],
                "usage": {
                    "input_tokens": 50,
                    "cache_creation_input_tokens": 1000,
                    "cache_read_input_tokens": 9000,
                    "output_tokens": 20,
                },
            }
        ]
    )

    assert completion.usage.prompt_tokens == 10_050
    assert completion.usage.total_tokens == 10_070
    assert metadata["usage"]["cache_read_input_tokens"] == 9000


def test_snowflake_cortex_refuses_pictures_for_a_model_outside_claude() -> None:
    server = FakeCortexServer(completion_reply({"records": []}))

    with pytest.raises(ValueError, match="only with a Claude model"):
        _provider(server).complete_structured(
            _extraction_request(images=[ImageInput(media_type="image/png", data_base64="aA==")])
        )
    assert server.requests == []


def test_snowflake_cortex_names_a_claude_refusal_as_declined() -> None:
    server = FakeCortexServer(_message_reply("", stop_reason="refusal"))
    provider = SnowflakeCortexLlmProvider(CONFIG, "claude-sonnet-5-5", client=server.client())

    with pytest.raises(RefusedChatResponseError):
        provider.complete_structured(_extraction_request(model="claude-sonnet-5-5"))


def test_snowflake_cortex_reads_a_whole_claude_message() -> None:
    completion, metadata = _completion_from_message_events(
        [
            {
                "type": "message",
                "model": "claude-haiku-5-5",
                "content": [
                    {"type": "thinking", "thinking": "count"},
                    {"type": "text", "text": '{"ok": true}'},
                ],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 5, "output_tokens": 3},
            }
        ]
    )

    assert completion.content == '{"ok": true}'
    assert completion.finish_reason == "end_turn"
    assert completion.usage.total_tokens == 8
    assert metadata["model"] == "claude-haiku-5-5"


def test_snowflake_cortex_sends_claude_enrichment_with_its_system_prompt() -> None:
    server = FakeCortexServer(_message_reply('{"description": "A merged description."}'))
    provider = SnowflakeCortexLlmProvider(CONFIG, "claude-sonnet-5-5", client=server.client())

    result = provider.merge_entity_description(
        DescriptionMergeRequest(
            entity_name="Alice", entity_type="PERSON", descriptions=["One.", "Two."], evidence=[]
        )
    )

    body = server.bodies[0]
    assert body["system"]
    assert isinstance(body["messages"][0]["content"], str)
    assert body["output_config"]["format"]["schema"]["required"] == ["description"]
    assert result.description == "A merged description."
