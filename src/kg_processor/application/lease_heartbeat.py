# SPDX-License-Identifier: Apache-2.0
"""Background lease heartbeats for long-running claimed work.

Snowflake leases make crash recovery possible, but long OCR/LLM batches need a
separate heartbeat so another worker does not reclaim an actively processed
batch just because it exceeded the original lease window.
"""

from __future__ import annotations

import threading
from collections.abc import Callable

# One blip is recoverable; three in a row means the lease is not ours to keep.
_MAX_CONSECUTIVE_FAILURES = 3


class LeaseLostError(RuntimeError):
    """The leased work now belongs to someone else, or to no one.

    Raised when a lease refresh matches no row: the work was cancelled,
    finished elsewhere, or reclaimed after the lease ran out. Unlike a failed
    refresh, this is an answer, not a blip, and no later refresh can succeed.
    """


class LeaseHeartbeat:
    """Context manager that heartbeats a leased job on a daemon thread."""

    def __init__(
        self,
        heartbeat: Callable[[], None],
        interval_seconds: float,
        on_lost: Callable[[LeaseLostError], None] | None = None,
    ) -> None:
        """``on_lost`` runs once, on the heartbeat thread, when the lease is gone.

        Work done after that point can never be published, so a caller passes
        whatever stops it; without one the loss surfaces at
        :meth:`raise_if_unhealthy` when the work ends.
        """

        if interval_seconds <= 0:
            raise ValueError("heartbeat interval must be positive")
        self.heartbeat = heartbeat
        self.interval_seconds = interval_seconds
        self.on_lost = on_lost
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.last_error: Exception | None = None
        self.failed_heartbeats = 0
        self.consecutive_failures = 0

    def __enter__(self) -> LeaseHeartbeat:
        self._thread = threading.Thread(
            target=self._run,
            name="flakegraph-lease-heartbeat",
            daemon=True,
        )
        self._thread.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: object,
    ) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=self.interval_seconds)

    def _run(self) -> None:
        while not self._stop.wait(self.interval_seconds):
            try:
                self.heartbeat()
                self.consecutive_failures = 0
            except LeaseLostError as exc:
                self.last_error = exc
                self.failed_heartbeats += 1
                self.consecutive_failures = _MAX_CONSECUTIVE_FAILURES
                # A refresh still in flight when the work ends finds rows the
                # worker has just completed; that is not a loss.
                if self.on_lost is not None and not self._stop.is_set():
                    self.on_lost(exc)
                return
            except Exception as exc:  # pragma: no cover - thread timing guard
                # Lease refresh failures are often transient network or
                # Snowflake availability blips. Keep the worker alive and keep
                # retrying so a short heartbeat issue does not hide the actual
                # pipeline result at context-manager exit.
                self.last_error = exc
                self.failed_heartbeats += 1
                self.consecutive_failures += 1

    def raise_if_unhealthy(self) -> None:
        """Stop completion after repeated lease-refresh failures.

        A single network blip remains recoverable. Repeated failures mean the
        worker can no longer establish ownership and must not publish potentially
        duplicated results as if its lease were healthy.
        """

        if self.consecutive_failures < _MAX_CONSECUTIVE_FAILURES:
            return
        raise RuntimeError(
            f"lease heartbeat failed {self.consecutive_failures} consecutive times"
        ) from self.last_error


def heartbeat_interval_seconds(lease_seconds: int) -> int:
    """Choose a heartbeat interval that is frequent but bounded."""

    if lease_seconds <= 0:
        raise ValueError("lease_seconds must be positive")
    # Heartbeat at one third of the lease, capped to a minute so long leases
    # still produce useful liveness signals, and floored at one second for tests
    # and intentionally short leases.
    return max(1, min(60, lease_seconds // 3))
