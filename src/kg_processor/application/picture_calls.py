# SPDX-License-Identifier: Apache-2.0
"""When to stop sending pictures to a model that does not take them.

A server that speaks a common protocol does not say whether its model sees
images; one that does not answers each picture with a client error. Pictures and
pages are read by default, so a deployment with such a model would otherwise
pay for a rejected call per page of every document.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from threading import Lock

# One picture may be refused for what it is; this many with none answered are
# refused for what they are.
_REJECTIONS = 3
# "Too many requests" and "timed out" are client errors too, and pass.
_PASSING_STATUSES = frozenset({408, 409, 425, 429})


class PictureRejections:
    """Whether a document's pictures are still worth sending, over calls made at once."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._rejected = 0
        self._answered = False

    @property
    def given_up(self) -> bool:
        """Whether the model has refused several pictures and answered none."""

        return not self._answered and self._rejected >= _REJECTIONS

    @contextmanager
    def watch(self) -> Iterator[None]:
        """Note how a call for a picture ends: answered, or the request refused."""

        try:
            yield
        except Exception as exc:
            status = getattr(getattr(exc, "response", None), "status_code", None)
            if (
                isinstance(status, int)
                and 400 <= status < 500  # noqa: PLR2004 - HTTP client errors.
                and status not in _PASSING_STATUSES
            ):
                with self._lock:
                    self._rejected += 1
            raise
        self._answered = True
