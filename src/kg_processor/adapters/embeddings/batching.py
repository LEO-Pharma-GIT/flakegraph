# SPDX-License-Identifier: Apache-2.0
"""Send an adapter's embedding batches a bounded number at a time, keeping input order."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

from kg_processor.application.ordered_map import bounded_map


def embed_in_batches(
    texts: list[str],
    batch_size: int,
    concurrency: int,
    embed_batch: Callable[[list[str]], list[list[float]]],
) -> list[list[float]]:
    """Embed ``texts`` in ``batch_size`` slices with up to ``concurrency`` requests in flight.

    Vectors come back in input order whatever order the requests finish in. A
    concurrency of one, or a single batch, sends the requests one by one on the
    calling thread as before.
    """

    batches = [texts[start : start + batch_size] for start in range(0, len(texts), batch_size)]
    if concurrency <= 1 or len(batches) <= 1:
        return [vector for batch in batches for vector in embed_batch(batch)]
    with ThreadPoolExecutor(
        max_workers=min(concurrency, len(batches)), thread_name_prefix="embedding"
    ) as pool:
        return [
            vector
            for vectors in bounded_map(pool, embed_batch, batches, buffersize=concurrency)
            for vector in vectors
        ]
