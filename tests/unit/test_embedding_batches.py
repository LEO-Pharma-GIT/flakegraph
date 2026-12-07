"""Remote embedding adapters send a call's batches a bounded number at a time, in order."""

from __future__ import annotations

import json
from threading import Lock
from time import sleep
from typing import Any

import httpx
import pytest
from snowflake_fakes import CONFIG, FakeCortexServer

from kg_processor.adapters.embeddings.openai_compatible import OpenAICompatibleEmbeddingProvider
from kg_processor.adapters.embeddings.snowflake_cortex import SnowflakeCortexEmbeddingProvider
from kg_processor.config.settings import Settings
from kg_processor.factories import build_embedding_provider
from kg_processor.ports.embeddings import EmbedOptions

_TEXTS = [f"text {index}" for index in range(23)]
_OPTIONS = EmbedOptions(model="embed", dimension=1, batch_size=2)
_EXPECTED = [[float(index)] for index in range(23)]
_HTTPX_CLIENT = httpx.Client


class _Endpoint:
    """Embed ``text N`` as ``[N]``, answering early batches last and counting overlap."""

    def __init__(self) -> None:
        self._lock = Lock()
        self.calls = 0
        self.current = 0
        self.peak = 0

    def vectors(self, texts: list[str]) -> list[list[float]]:
        with self._lock:
            self.calls += 1
            slow = self.calls % 3 == 1
            self.current += 1
            self.peak = max(self.peak, self.current)
        sleep(0.03 if slow else 0.005)
        with self._lock:
            self.current -= 1
        return [[float(text.split()[1])] for text in texts]


def _openai(endpoint: _Endpoint, monkeypatch: pytest.MonkeyPatch, concurrency: int) -> Any:
    def handle(request: httpx.Request) -> httpx.Response:
        vectors = endpoint.vectors(json.loads(request.content)["input"])
        return httpx.Response(
            200, json={"data": [{"index": i, "embedding": v} for i, v in enumerate(vectors)]}
        )

    monkeypatch.setattr(
        httpx, "Client", lambda: _HTTPX_CLIENT(transport=httpx.MockTransport(handle))
    )
    return OpenAICompatibleEmbeddingProvider(
        "https://embed.invalid/v1", "test-key", concurrency=concurrency
    )


def _cortex(endpoint: _Endpoint, _monkeypatch: pytest.MonkeyPatch, concurrency: int) -> Any:
    def reply(request: httpx.Request) -> httpx.Response:
        vectors = endpoint.vectors(json.loads(request.content)["text"])
        return httpx.Response(
            200, json={"data": [{"index": i, "embedding": [v]} for i, v in enumerate(vectors)]}
        )

    return SnowflakeCortexEmbeddingProvider(
        CONFIG, client=FakeCortexServer(reply).client(), concurrency=concurrency
    )


@pytest.mark.parametrize("build", [_openai, _cortex], ids=["openai_compatible", "cortex"])
def test_concurrent_batches_return_the_serial_vectors_in_order(
    build: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    serial_endpoint, concurrent_endpoint = _Endpoint(), _Endpoint()

    serial = build(serial_endpoint, monkeypatch, 1).embed(_TEXTS, _OPTIONS)
    concurrent = build(concurrent_endpoint, monkeypatch, 3).embed(_TEXTS, _OPTIONS)

    assert serial == concurrent == _EXPECTED
    assert serial_endpoint.peak == 1
    assert concurrent_endpoint.calls == 12
    assert 1 < concurrent_endpoint.peak <= 3


def test_the_factory_takes_the_concurrency_from_the_provider_concurrency_setting() -> None:
    settings = Settings.load(
        env={},
        overrides={
            "embedding": {
                "provider": "openai_compatible",
                "endpoint": "https://embed.invalid/v1",
                "api_key": "test-key",
            },
            "graph": {"finalization_provider_concurrency": 5},
        },
    )

    provider = build_embedding_provider(settings)

    assert isinstance(provider, OpenAICompatibleEmbeddingProvider)
    assert provider.concurrency == 5
    provider.close()
