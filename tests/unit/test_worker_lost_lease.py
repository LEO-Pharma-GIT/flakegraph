# SPDX-License-Identifier: Apache-2.0
"""A Snowflake worker whose batch is cancelled stops instead of finishing it.

Cancelling a run marks its files CANCELLED. The worker holding a batch used to
notice only when the batch ended, hours of model calls later, and then threw
the results away. Its heartbeat now sees the loss and ends the process.
"""

from __future__ import annotations

import json
import os
import threading
import time
from typing import Any
from unittest.mock import Mock

import pytest

from kg_processor import cli
from kg_processor.application.lease_heartbeat import LeaseLostError
from kg_processor.config.settings import Settings
from kg_processor.domain.jobs import JobFileClaim


class _Exited(Exception):
    pass


def test_stopping_for_a_lost_lease_exits_at_once_and_says_why(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    codes: list[int] = []

    def exit_now(code: int) -> None:
        codes.append(code)
        raise _Exited

    monkeypatch.setattr(os, "_exit", exit_now)

    with pytest.raises(_Exited):
        cli._stop_worker_for_lost_lease(LeaseLostError("job-file heartbeat is no longer owned"))

    assert codes == [cli.LEASE_LOST_EXIT_CODE]
    event = json.loads(capsys.readouterr().err.strip())
    assert event == {
        "event": "lease_lost",
        "message": "job-file heartbeat is no longer owned",
        "exit_code": cli.LEASE_LOST_EXIT_CODE,
    }


def test_a_cancelled_batch_stops_the_worker_while_the_pipeline_is_still_running(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings.load(
        env={},
        overrides={
            "job": {
                "job_id": "job_1",
                "graph_id": "graph",
                "use_file_queue": True,
                "lease_owner": "worker_1",
                "lease_seconds": 3,
            }
        },
    )
    claims = [JobFileClaim(job_id="job_1", graph_id="graph", file_id="file_1")]
    job_manager = Mock()
    job_manager.claim_job_files.side_effect = [claims, []]
    job_manager.worker_owns_entire_file_queue.return_value = False
    # The run was cancelled: the rows are no longer this worker's.
    job_manager.heartbeat_job_files.side_effect = LeaseLostError("no longer owned")

    stopped = threading.Event()
    codes: list[int] = []

    def exit_now(code: int) -> None:
        codes.append(code)
        stopped.set()

    class _LongBatch:
        """Stands in for hours of extraction; returns only when the worker is stopped."""

        def run(self) -> Any:
            assert stopped.wait(30), "the worker kept running a cancelled batch"
            raise RuntimeError("process ended")

        def close(self) -> None:
            pass

    monkeypatch.setattr(os, "_exit", exit_now)
    monkeypatch.setattr("kg_processor.factories.build_pipeline", lambda *_, **__: _LongBatch())

    started = time.monotonic()
    with pytest.raises(RuntimeError):
        cli._run_file_queue_worker(settings, job_manager)

    assert codes == [cli.LEASE_LOST_EXIT_CODE]
    # One heartbeat interval (a third of the lease), not the batch's length.
    assert time.monotonic() - started < 10
