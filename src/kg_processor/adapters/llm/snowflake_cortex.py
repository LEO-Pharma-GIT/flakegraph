# SPDX-License-Identifier: Apache-2.0
"""Snowflake Cortex LLM adapter using the Cortex REST completion endpoint."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from kg_processor.adapters.llm.openai_common import (
    ChatCompletion,
    ChatResponseError,
    community_summary_result,
    complete_json_object_with_retry,
    complete_structured_with_retry,
    optional_string,
)
from kg_processor.adapters.llm.short_ids import with_short_ids
from kg_processor.adapters.snowflake import ConnectorFactory, SnowflakeConnectionConfig
from kg_processor.adapters.snowflake_cortex_rest import (
    COMPLETE_PATH,
    MESSAGES_PATH,
    CortexRestClient,
)
from kg_processor.application.prompt_registry import (
    community_report_prompt,
    entity_description_merge_prompt,
    prompt_metadata,
)
from kg_processor.application.structured_output import strict_json_schema
from kg_processor.domain.consumption import TokenUsage
from kg_processor.ports.llm import (
    DEFAULT_LLM_TIMEOUT_SECONDS,
    CommunitySummaryRequest,
    CommunitySummaryResult,
    DescriptionMergeRequest,
    DescriptionMergeResult,
    LlmCapabilities,
    StructuredCompletionRequest,
    StructuredCompletionResult,
)

# Snowflake's structured-output implementation supports JSON Schema structure,
# enums, and references, but deliberately rejects these validation constraints.
# FlakeGraph removes them only from the transport schema and still validates the
# response against its complete Pydantic contract after the provider call.
_UNSUPPORTED_SNOWFLAKE_SCHEMA_KEYWORDS = {
    "contains",
    "exclusiveMaximum",
    "exclusiveMinimum",
    "format",
    "maxContains",
    "maximum",
    "maxItems",
    "maxLength",
    "maxProperties",
    "minContains",
    "minimum",
    "minItems",
    "minLength",
    "minProperties",
    "multipleOf",
    "patternProperties",
    "propertyNames",
    "uniqueItems",
}
# A generated identifier: a lowercase prefix, then a long hexadecimal digest.
_OPAQUE_ID = re.compile(r"^[a-z][a-z0-9_]*_[0-9a-f]{12,}$")
# What Cortex allows a reply on ``inference:complete``, and on the Messages API.
_COMPLETE_MAX_OUTPUT_TOKENS = 8192
_MESSAGES_MAX_OUTPUT_TOKENS = 64000
# Anthropic's name for a declined reply, and the shared loop's.
_STOP_REASONS = {"refusal": "content_filter"}
_DATA_URI = re.compile(r"^data:(?P<media_type>[^;,]+);base64,(?P<data>.+)$", re.S)
# A Messages API cache breakpoint. Cortex caches the prompt up to each marked
# block and bills a later call that repeats it at the cache-read rate: the
# system prompt and the ontology repeat in every window of a run.
_CACHE_BREAKPOINT = {"type": "ephemeral"}


def _uses_messages(model: str) -> bool:
    """Whether Cortex serves this model only through the Messages API."""

    return model.startswith("claude-")


class SnowflakeCortexLlmProvider:
    """Execute provider-neutral LLM tasks through the Cortex REST APIs.

    Claude models go to Cortex's Messages API, the only endpoint that serves
    Claude 5.x: it takes a system prompt, pictures, and a JSON Schema the model
    is decoded against. Other models go to ``inference:complete``, the REST form
    of ``AI_COMPLETE``, which enforces its ``{"type": "json", "schema": ...}``
    response format for every model Cortex serves. The OpenAI-style chat endpoint
    ignores a response format outside the Claude and OpenAI families, so it is
    not used.
    """

    def __init__(
        self,
        config: SnowflakeConnectionConfig,
        default_model: str,
        connector_factory: ConnectorFactory | None = None,
        timeout_seconds: int = DEFAULT_LLM_TIMEOUT_SECONDS,
        client: CortexRestClient | None = None,
    ) -> None:
        """Configure the credentials, default model, and enrichment request timeout.

        Extraction requests carry their own timeout through the shared port
        contract. Graph enrichment calls do not, so they use this value.
        """

        self.config = config
        self.default_model = default_model
        self.connector_factory = connector_factory
        self.timeout_seconds = timeout_seconds
        self._client = client or CortexRestClient.from_config(config, connector_factory)

    def close(self) -> None:
        """Release retained HTTP connections and any session held for credentials."""

        self._client.close()

    def capabilities(self) -> LlmCapabilities:
        """Describe the Cortex capabilities available to extraction orchestration.

        Native strict output is enabled through Cortex response formats; seed
        support is omitted because Cortex model behavior is model-specific.
        """

        if _uses_messages(self.default_model):
            return LlmCapabilities(
                supports_seed=False,
                max_output_tokens=_MESSAGES_MAX_OUTPUT_TOKENS,
                supports_images=True,
            )
        return LlmCapabilities(
            supports_seed=False,
            max_output_tokens=_COMPLETE_MAX_OUTPUT_TOKENS,
        )

    @with_short_ids
    def complete_structured(
        self,
        request: StructuredCompletionRequest,
    ) -> StructuredCompletionResult:
        """Execute a shared strict request and normalize Cortex output metadata.

        Cortex model-output validation failures participate in the same bounded,
        schema-preserving repair loop as other LLM adapters. Permanent Snowflake
        input, access, or configuration errors fail immediately. Model usage from
        the successful attempt remains in provider metadata while only the
        schema-conforming object is returned as the task payload.
        """

        if request.images and not _uses_messages(request.model):
            raise ValueError(
                f"snowflake_cortex reads pictures only with a Claude model, not {request.model}"
            )
        successful_metadata: dict[str, Any] = {}

        def send(
            messages: list[dict[str, Any]],
            _response_format: dict[str, object],
            max_tokens: int,
            _seed: int | None,
        ) -> ChatCompletion:
            """Run one Cortex attempt and expose its reply to the shared parser."""

            system = "\n\n".join(
                str(message["content"]) for message in messages if message["role"] == "system"
            )
            user = [message["content"] for message in messages if message["role"] != "system"]
            completion, metadata = self._complete(
                model=request.model,
                system=system,
                user=user[0] if len(user) == 1 else "\n\n".join(map(str, user)),
                temperature=request.temperature,
                max_tokens=max_tokens,
                schema=_snowflake_json_schema(request.json_schema),
                timeout_seconds=request.timeout_seconds,
                shared_prefix=request.user[: request.shared_prefix_chars],
            )
            successful_metadata.clear()
            successful_metadata.update(metadata)
            return completion

        result = complete_structured_with_retry(
            request,
            provider_name="snowflake_cortex",
            max_output_tokens=(
                _MESSAGES_MAX_OUTPUT_TOKENS
                if _uses_messages(request.model)
                else _COMPLETE_MAX_OUTPUT_TOKENS
            ),
            supports_seed=False,
            send=send,
        )
        return StructuredCompletionResult(
            payload=result.payload,
            usage=result.usage,
            provider_metadata={
                **result.provider_metadata,
                "model": successful_metadata.get("model", request.model),
                "usage": successful_metadata.get("usage"),
            },
        )

    def merge_entity_description(
        self,
        request: DescriptionMergeRequest,
    ) -> DescriptionMergeResult:
        """Merge entity descriptions with Cortex structured output."""

        prompt = entity_description_merge_prompt(request)
        payload, metadata = self._complete_enrichment_with_retry(
            system=prompt.system,
            user=prompt.user,
            max_tokens=1024,
            schema=_description_merge_schema(),
        )
        return DescriptionMergeResult(
            description=optional_string(payload.get("description")),
            usage=_metadata_usage(metadata),
            provider_metadata={
                "provider": "snowflake_cortex",
                "model": metadata.get("model", self.default_model),
                "usage": metadata.get("usage"),
                **prompt_metadata(prompt),
            },
        )

    def summarize_community(self, request: CommunitySummaryRequest) -> CommunitySummaryResult:
        """Generate a community report with Cortex structured output."""

        prompt = community_report_prompt(request)
        payload, metadata = self._complete_enrichment_with_retry(
            system=prompt.system,
            user=prompt.user,
            max_tokens=2048,
            schema=_community_schema(),
        )
        return community_summary_result(
            payload,
            request,
            usage=_metadata_usage(metadata),
            provider_metadata={
                "provider": "snowflake_cortex",
                "model": metadata.get("model", self.default_model),
                "usage": metadata.get("usage"),
                **prompt_metadata(prompt),
            },
        )

    def _complete_enrichment_with_retry(
        self,
        *,
        system: str,
        user: str,
        max_tokens: int,
        schema: dict[str, object],
    ) -> tuple[dict[str, object], dict[str, Any]]:
        """Retry transient Cortex structured-output validation failures."""

        metadata: dict[str, Any] = {}

        def send() -> ChatCompletion:
            completion, attempt_metadata = self._complete(
                model=self.default_model,
                system=system,
                user=user,
                temperature=0,
                max_tokens=max_tokens,
                schema=schema,
                timeout_seconds=self.timeout_seconds,
            )
            metadata.clear()
            metadata.update(attempt_metadata)
            return completion

        payload, usage = complete_json_object_with_retry(send, model=self.default_model)
        return payload, {**metadata, "token_usage": usage}

    def _complete(
        self,
        *,
        model: str,
        system: str,
        user: str | list[dict[str, Any]],
        temperature: float,
        max_tokens: int,
        schema: dict[str, object],
        timeout_seconds: int,
        shared_prefix: str = "",
    ) -> tuple[ChatCompletion, dict[str, Any]]:
        """Send one completion and separate the reply from Cortex usage metadata.

        On ``inference:complete`` the prompt travels as one user message, which
        is what ``AI_COMPLETE`` makes of a string prompt, so the model reads the
        same thing over REST as over SQL. Metadata stays apart from the reply so
        traces can show usage and model details without leaking provider
        response shapes. On the Messages API the system prompt, and the opening
        of the user message every window shares, are marked for caching.
        """

        if _uses_messages(model):
            # Claude 5.x refuses ``temperature`` outright ("deprecated for this
            # model"), so the request's sampling setting is not sent.
            body: dict[str, object] = {
                "model": model,
                "max_tokens": max_tokens,
                "messages": [{"role": "user", "content": _messages_content(user, shared_prefix)}],
                "output_config": {"format": {"type": "json_schema", "schema": schema}},
                "stream": True,
            }
            if system:
                body["system"] = [
                    {"type": "text", "text": system, "cache_control": _CACHE_BREAKPOINT}
                ]
            events = self._client.post(
                MESSAGES_PATH,
                body,
                timeout_seconds=timeout_seconds,
                operation=f"completion with model {model}",
            )
            return _completion_from_message_events(events)
        if not isinstance(user, str):
            raise ValueError(f"snowflake_cortex sends {model} text only")
        prompt = f"{system}\n\n{user}" if system else user
        events = self._client.post(
            COMPLETE_PATH,
            {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": temperature,
                "max_tokens": max_tokens,
                "response_format": {"type": "json", "schema": schema},
                "stream": True,
            },
            timeout_seconds=timeout_seconds,
            operation=f"completion with model {model}",
        )
        return _completion_from_events(events)


def _messages_content(
    user: str | list[dict[str, Any]],
    shared_prefix: str = "",
) -> str | list[dict[str, Any]]:
    """A user message as Messages API content: its pictures first, then its text.

    The shared loop writes pictures as OpenAI ``image_url`` data URIs. Anthropic
    takes base64 image blocks and reads best with pictures ahead of the question.
    A text message that opens with ``shared_prefix`` is sent as two blocks, the
    first marked for caching, so the next window reads it from the cache.
    """

    if isinstance(user, str):
        if shared_prefix and user.startswith(shared_prefix) and len(user) > len(shared_prefix):
            return [
                {"type": "text", "text": shared_prefix, "cache_control": _CACHE_BREAKPOINT},
                {"type": "text", "text": user[len(shared_prefix) :]},
            ]
        return user
    images: list[dict[str, Any]] = []
    texts: list[dict[str, Any]] = []
    for part in user:
        if part.get("type") == "text":
            texts.append({"type": "text", "text": part["text"]})
            continue
        url = part.get("image_url", {}).get("url", "")
        match = _DATA_URI.match(url)
        if match is None:
            raise ValueError("snowflake_cortex sends pictures only as base64 data")
        images.append(
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": match["media_type"],
                    "data": match["data"],
                },
            }
        )
    return [*images, *texts]


def _read_message(
    message: Mapping[str, Any],
    parts: list[str],
    usage: dict[str, Any],
) -> str:
    """Collect a message's text blocks and usage; return its stop reason, if any."""

    if isinstance(message.get("usage"), Mapping):
        usage.update(message["usage"])
    for block in message.get("content") or []:
        if isinstance(block, Mapping) and block.get("type") == "text":
            parts.append(str(block.get("text", "")))
    reason = message.get("stop_reason")
    return reason if isinstance(reason, str) else ""


def _completion_from_message_events(
    events: list[dict[str, Any]],
) -> tuple[ChatCompletion, dict[str, Any]]:
    """Assemble one Messages API reply from its stream, or from a whole message.

    The stream reports input tokens when it starts and output tokens when it
    ends. Thinking is not part of the reply; only text blocks are.
    """

    parts: list[str] = []
    usage: dict[str, Any] = {}
    stop_reason = ""
    model: str | None = None
    for event in events:
        kind = event.get("type")
        if kind in {"message_start", "message"}:
            message = event.get("message") if kind == "message_start" else event
            if isinstance(message, Mapping):
                model = message.get("model") if isinstance(message.get("model"), str) else model
                stop_reason = _read_message(message, parts, usage) or stop_reason
        elif kind == "content_block_delta":
            delta = event.get("delta")
            if isinstance(delta, Mapping) and delta.get("type") == "text_delta":
                parts.append(str(delta.get("text", "")))
        elif kind == "message_delta":
            stop_reason = (
                _read_message(
                    {"stop_reason": (event.get("delta") or {}).get("stop_reason"), **event},
                    parts,
                    usage,
                )
                or stop_reason
            )
    finish_reason = _STOP_REASONS.get(stop_reason, stop_reason)
    usage_payload = dict(usage) or None
    token_usage = TokenUsage.from_provider_payload(_prompt_with_cache(usage_payload))
    content = "".join(parts)
    if not content.strip():
        raise ChatResponseError(
            "Snowflake Cortex completion returned no content "
            f"(finish_reason={finish_reason or 'unknown'})",
            usage=token_usage,
            finish_reason=finish_reason,
        )
    metadata: dict[str, Any] = {"usage": usage_payload}
    if model is not None:
        metadata["model"] = model
    return (
        ChatCompletion(content=content, usage=token_usage, finish_reason=finish_reason),
        metadata,
    )


def _prompt_with_cache(usage: Mapping[str, Any] | None) -> Mapping[str, Any] | None:
    """Count tokens written to or read from the cache as prompt tokens.

    Anthropic's ``input_tokens`` leaves them out. They are still prompt the
    model read and Cortex billed, so a run's consumption keeps counting them;
    the raw usage, with the split, stays in the call's metadata.
    """

    if not usage:
        return usage
    cached = sum(
        value
        for key in ("cache_creation_input_tokens", "cache_read_input_tokens")
        if isinstance(value := usage.get(key), int) and not isinstance(value, bool)
    )
    if not cached:
        return usage
    prompt = usage.get("input_tokens")
    return {**usage, "input_tokens": (prompt if isinstance(prompt, int) else 0) + cached}


def _completion_from_events(
    events: list[dict[str, Any]],
) -> tuple[ChatCompletion, dict[str, Any]]:
    """Assemble one reply from streamed deltas or a single non-streamed body.

    Usage is read before the content is validated, because a reply with no
    usable content was still billed. Cortex sends an empty usage object on
    intermediate events and the counts on a later one, so the last non-empty
    usage wins.
    """

    parts: list[str] = []
    raw_usage: Mapping[str, Any] | None = None
    finish_reason = ""
    model: str | None = None
    for event in events:
        if isinstance(event.get("model"), str):
            model = event["model"]
        usage = event.get("usage")
        if isinstance(usage, Mapping) and usage:
            raw_usage = usage
        choice = _first_choice(event)
        if choice is None:
            continue
        reason = choice.get("finish_reason")
        if isinstance(reason, str) and reason:
            finish_reason = reason
        parts.append(_choice_text(choice))
    usage_payload = dict(raw_usage) if raw_usage is not None else None
    token_usage = TokenUsage.from_provider_payload(usage_payload)
    content = "".join(parts)
    if not content.strip():
        raise ChatResponseError(
            "Snowflake Cortex completion returned no content "
            f"(finish_reason={finish_reason or 'unknown'})",
            usage=token_usage,
            finish_reason=finish_reason,
        )
    metadata: dict[str, Any] = {"usage": usage_payload}
    if model is not None:
        metadata["model"] = model
    return (
        ChatCompletion(content=content, usage=token_usage, finish_reason=finish_reason),
        metadata,
    )


def _first_choice(event: Mapping[str, Any]) -> Mapping[str, Any] | None:
    choices = event.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], Mapping):
        return choices[0]
    return None


def _choice_text(choice: Mapping[str, Any]) -> str:
    """Read the text of one choice, streamed as a delta or returned whole."""

    for key in ("delta", "message"):
        part = choice.get(key)
        if isinstance(part, Mapping):
            content = part.get("content")
            if isinstance(content, str):
                return content
            content_list = part.get("content_list")
            if isinstance(content_list, list):
                return "".join(
                    item["text"]
                    for item in content_list
                    if isinstance(item, Mapping) and isinstance(item.get("text"), str)
                )
    messages = choice.get("messages")
    return messages if isinstance(messages, str) else ""


def _description_merge_schema() -> dict[str, object]:
    return {
        "type": "object",
        "properties": {
            "description": {"type": "string"},
        },
        "required": ["description"],
        "additionalProperties": False,
    }


def _community_schema() -> dict[str, object]:
    finding = {
        "type": "object",
        "properties": {
            "summary": {"type": "string"},
            "explanation": {"type": "string"},
        },
        "required": ["summary", "explanation"],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {
            "title": {"type": "string"},
            "summary": {"type": "string"},
            "rating": {"type": "number"},
            "rating_explanation": {"type": "string"},
            "findings": {"type": "array", "items": finding},
            "suggested_questions": {"type": "array", "items": {"type": "string"}},
        },
        "required": [
            "title",
            "summary",
            "rating",
            "rating_explanation",
            "findings",
            "suggested_questions",
        ],
        "additionalProperties": False,
    }


def _snowflake_json_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Create a strict schema containing only constraints Snowflake supports.

    The shared schema is copied before normalization because it is also used for
    local validation, cache fingerprints, and other provider adapters. This
    provider-specific projection prevents Snowflake limitations from weakening
    those contracts globally.
    """

    normalized = strict_json_schema(schema)
    _remove_unsupported_snowflake_constraints(normalized)
    _remove_id_enums(normalized)
    _drop_null_alternatives(normalized)
    return normalized


def _remove_unsupported_snowflake_constraints(value: object) -> None:
    """Recursively remove documented unsupported Cortex schema keywords in place."""

    if isinstance(value, dict):
        schema_maps = ("properties", "$defs", "definitions", "patternProperties")
        for map_name in schema_maps:
            schema_map = value.get(map_name)
            if isinstance(schema_map, dict):
                for child_schema in schema_map.values():
                    _remove_unsupported_snowflake_constraints(child_schema)
        for keyword in _UNSUPPORTED_SNOWFLAKE_SCHEMA_KEYWORDS:
            value.pop(keyword, None)
        for key, child in value.items():
            if key in schema_maps:
                continue
            _remove_unsupported_snowflake_constraints(child)
    elif isinstance(value, list):
        for child in value:
            _remove_unsupported_snowflake_constraints(child)


def _drop_null_alternatives(value: object) -> None:
    """Replace, in place, every ``anyOf`` of one schema and ``null`` by that schema.

    Cortex refuses a schema with a nullable field outright ("'type' missing?"),
    which failed every entity-resolution call. Without the null alternative the
    model fills the field, and the caller's contract accepts a value as it
    accepts null.
    """

    if isinstance(value, dict):
        alternatives = value.get("anyOf")
        if isinstance(alternatives, list):
            kept = [item for item in alternatives if item != {"type": "null"}]
            if len(kept) == 1 and len(kept) < len(alternatives) and isinstance(kept[0], dict):
                del value["anyOf"]
                value.update(kept[0])
        for child in value.values():
            _drop_null_alternatives(child)
    elif isinstance(value, list):
        for child in value:
            _drop_null_alternatives(child)


def _remove_id_enums(value: object) -> None:
    """Drop, in place, every enum whose values are all generated ids.

    Cortex decodes a schema's enums under constraint, and a list of long opaque
    ids - the relations and mentions a verification batch judges - sends it into
    output that never closes: a batch of thirty verdicts ran past 8,192 tokens
    and failed validation, so every relation was lost. The caller checks the ids
    in a reply against those it sent either way. Enums of types and verdicts stay.
    """

    if isinstance(value, dict):
        values = value.get("enum")
        if (
            isinstance(values, list)
            and values
            and all(isinstance(item, str) and _OPAQUE_ID.match(item) for item in values)
        ):
            del value["enum"]
        for child in value.values():
            _remove_id_enums(child)
    elif isinstance(value, list):
        for child in value:
            _remove_id_enums(child)


def _metadata_usage(metadata: Mapping[str, Any]) -> TokenUsage:
    """Read the usage accumulated across an enrichment call's retries."""

    usage = metadata.get("token_usage")
    return usage if isinstance(usage, TokenUsage) else TokenUsage()
