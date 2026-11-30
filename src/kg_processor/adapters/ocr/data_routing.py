# SPDX-License-Identifier: Apache-2.0
"""Send data files to the built-in parser whichever OCR provider is configured.

A data file - a CSV or TSV file, and the other formats in
``ports.ocr.BUILTIN_DATA_SUFFIXES`` - is read for its tables, which only the
built-in parser keeps (``application.data_tables``). An OCR service reads
pixels and layout; given a data file it either refuses it or reads it as a
picture of text and loses its tables. Every provider other than the built-in
one is therefore wrapped so data files reach the built-in parser and every
other file the provider configured.
"""

from __future__ import annotations

from kg_processor.adapters.ocr.builtin_text import BuiltinTextOcrProvider
from kg_processor.domain.documents import InputFile, ParsedAsset, ParsedDocument
from kg_processor.ports.ocr import BUILTIN_DATA_SUFFIXES, OcrOptions, OcrProvider, PictureSource


class DataFileRoutingOcrProvider:
    """An OCR provider that leaves data files to the built-in parser."""

    def __init__(self, provider: OcrProvider, builtin: OcrProvider | None = None) -> None:
        self.provider = provider
        # The built-in parser, or one that gives it a local copy of a staged file.
        self.builtin: OcrProvider = builtin or BuiltinTextOcrProvider()

    def parse(self, file: InputFile, options: OcrOptions) -> ParsedDocument:
        """Parse a data file with the built-in parser and any other file as configured."""

        if file.path.suffix.lower() in BUILTIN_DATA_SUFFIXES:
            return self.builtin.parse(file, options)
        return self.provider.parse(file, options)

    def read_picture(self, file: InputFile, asset: ParsedAsset) -> bytes:
        """Return a picture's bytes from whichever parser reported it."""

        if isinstance(self.provider, PictureSource):
            try:
                return self.provider.read_picture(file, asset)
            except ValueError:
                pass
        if not isinstance(self.builtin, PictureSource):
            raise ValueError(f"{type(self.builtin).__name__} cannot return pictures")
        return self.builtin.read_picture(file, asset)

    def close(self) -> None:
        """Release both parsers' resources."""

        for parser in (self.provider, self.builtin):
            close = getattr(parser, "close", None)
            if callable(close):
                close()
