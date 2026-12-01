# SPDX-License-Identifier: Apache-2.0
"""A run that cannot detect its communities stops before it spends anything.

Community detection is the last stage of a build. Leiden's packages are an
optional GPL extra, so a worker image built without them used to read and
extract every document and only then fail, writing nothing.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from kg_processor.application.community_detection import require_community_algorithm
from kg_processor.cli import app
from kg_processor.config.settings import Settings
from kg_processor.factories import build_pipeline


@pytest.fixture
def without_leiden(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make igraph and leidenalg unimportable, whether or not they are installed."""

    monkeypatch.setitem(sys.modules, "igraph", None)
    monkeypatch.setitem(sys.modules, "leidenalg", None)


def _settings(tmp_path: Path, algorithm: str) -> Settings:
    return Settings.load(
        env={},
        overrides={
            "job": {"graph_id": "graph"},
            "ocr": {"provider": "builtin_text"},
            "llm": {"provider": "fake"},
            "embedding": {"provider": "hash", "dimension": 8},
            "writer": {"provider": "local_artifacts", "output_path": str(tmp_path / "out")},
            "cache": {"provider": "none"},
            "graph": {"community_algorithm": algorithm},
        },
    )


@pytest.mark.usefixtures("without_leiden")
def test_louvain_needs_no_optional_package() -> None:
    require_community_algorithm("louvain")


@pytest.mark.usefixtures("without_leiden")
def test_missing_leiden_is_reported_with_its_install_hint() -> None:
    with pytest.raises(ImportError, match=r"flakegraph\[leiden\]"):
        require_community_algorithm("leiden")


@pytest.mark.usefixtures("without_leiden")
def test_a_pipeline_configured_for_missing_leiden_cannot_be_built(tmp_path: Path) -> None:
    """Local runs, Snowflake batches and fleet runs all build one before their first document."""

    with pytest.raises(ImportError, match=r"flakegraph\[leiden\]"):
        build_pipeline(_settings(tmp_path, "leiden"))
    build_pipeline(_settings(tmp_path, "louvain")).close()


@pytest.mark.usefixtures("without_leiden")
def test_the_worker_refuses_before_it_claims_any_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No lease or file is claimed, so the queue is left exactly as submitted."""

    claimed: list[Any] = []
    monkeypatch.setattr("kg_processor.factories.build_job_manager", claimed.append)
    config = tmp_path / "worker.yaml"
    config.write_text("graph:\n  community_algorithm: leiden\n", encoding="utf-8")

    result = CliRunner().invoke(app, ["worker", "--config", str(config), "--progress", "none"])

    assert isinstance(result.exception, ImportError), result.output
    assert "flakegraph[leiden]" in str(result.exception)
    assert claimed == []
