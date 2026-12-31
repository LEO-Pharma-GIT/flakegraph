# SPDX-License-Identifier: Apache-2.0
"""Parse staged Snowflake files with a parser that reads the document's bytes.

A file listed from a Snowflake stage is named by its stage path; Cortex Parse
Document reads it there, but the built-in parser - and the pictures it reports -
need the bytes on the worker's disk. This decorator fetches a staged file the
first time a parser asks for it and keeps the copy while that document is
prepared, because its pictures are read from the same file after parsing.
"""

from __future__ import annotations

import shutil
import tempfile
import threading
from collections import OrderedDict
from collections.abc import Callable
from contextlib import AbstractContextManager
from pathlib import Path

from kg_processor.domain.documents import InputFile, ParsedAsset, ParsedDocument
from kg_processor.ports.ocr import (
    OcrOptions,
    OcrProvider,
    PagesNotRenderedError,
    PageSource,
    PictureSource,
    RenderedPages,
)

# A document is parsed and then its pictures are read, while other workers'
# documents may be in between; the copies of this many recent files are kept.
_KEPT_FILES = 4

StageDownload = Callable[[str, Path], Path]


class StagedFileOcr:
    """Give the wrapped parser a local copy of each staged file it reads."""

    def __init__(
        self,
        provider: OcrProvider,
        download: StageDownload,
        on_close: Callable[[], None] | None = None,
    ) -> None:
        self.provider = provider
        self._download = download
        self._on_close = on_close
        self._lock = threading.Lock()
        self._copies: OrderedDict[str, tuple[Path, Path]] = OrderedDict()

    def parse(self, file: InputFile, options: OcrOptions) -> ParsedDocument:
        """Parse a local copy; the document keeps the file's stage identity."""

        return self.provider.parse(self._local(file), options)

    def read_picture(self, file: InputFile, asset: ParsedAsset) -> bytes:
        """Return a reported picture's bytes from the same local copy."""

        if not isinstance(self.provider, PictureSource):
            raise ValueError(f"{type(self.provider).__name__} cannot return pictures")
        return self.provider.read_picture(self._local(file), asset)

    def draws_pages(self, file: InputFile) -> bool:
        """Whether this worker can draw a file of this format, which its name tells."""

        return isinstance(self.provider, PageSource) and self.provider.draws_pages(file)

    def rendered_pages(
        self, file: InputFile, max_side_px: int
    ) -> AbstractContextManager[RenderedPages]:
        """Draw the pages of the same local copy."""

        if not isinstance(self.provider, PageSource):
            raise PagesNotRenderedError("parser_cannot_draw_pages")
        return self.provider.rendered_pages(self._local(file), max_side_px)

    def close(self) -> None:
        """Remove every local copy and release the wrapped parser."""

        with self._lock:
            for directory, _path in self._copies.values():
                shutil.rmtree(directory, ignore_errors=True)
            self._copies.clear()
        close = getattr(self.provider, "close", None)
        if callable(close):
            close()
        if self._on_close is not None:
            self._on_close()

    def _local(self, file: InputFile) -> InputFile:
        """The file with its path on this worker's disk, fetched once while kept."""

        if file.path.is_file():
            return file
        with self._lock:
            kept = self._copies.get(file.source_uri)
            if kept is not None and kept[1].is_file():
                self._copies.move_to_end(file.source_uri)
                return file.model_copy(update={"path": kept[1]})
            directory = Path(tempfile.mkdtemp(prefix="flakegraph-staged-"))
            try:
                downloaded = self._download(file.source_uri, directory)
            except BaseException:
                shutil.rmtree(directory, ignore_errors=True)
                raise
            # The document's own name, so a parser that routes by suffix sees it.
            local = directory / file.path.name
            if downloaded != local:
                downloaded.replace(local)
            self._copies[file.source_uri] = (directory, local)
            while len(self._copies) > _KEPT_FILES:
                _uri, (old, _path) = self._copies.popitem(last=False)
                shutil.rmtree(old, ignore_errors=True)
        return file.model_copy(update={"path": local})
