# SPDX-License-Identifier: Apache-2.0
"""Windows metafiles (EMF, WMF) drawn as PNG, so that a vision model can read them.

Office stores a pasted table, chart or drawing as a metafile: a list of drawing
commands no image model decodes. LibreOffice draws it, under the same
precautions as a legacy deck (see ``legacy_office``). It is optional on a
worker; without it these pictures stay unread and are counted so.
"""

from __future__ import annotations

import io
import json
import tempfile
import threading
from pathlib import Path

from kg_processor.adapters.ocr.legacy_office import run_soffice, soffice_command
from kg_processor.ports.ocr import UnreadablePictureError

VECTOR_SUFFIXES = {
    "image/x-emf": ".emf",
    "image/emf": ".emf",
    "image/x-wmf": ".wmf",
    "image/wmf": ".wmf",
}
DRAWING_TIMEOUT_SECONDS = 60
# LibreOffice sets the drawing on an A4 page and exports the whole page, at 96
# dots per inch unless told otherwise, where a table's text cannot be read. The
# page is drawn this large instead and cut to what is on it.
_PAGE_WIDTH_PX = 3000
_PAGE_HEIGHT_PX = 4243
_MARGIN_PX = 12
# A document's pictures are read several at a time; one LibreOffice at a time
# keeps a worker's memory where it was.
_DRAWING = threading.Lock()


def drawn_picture(payload: bytes, content_type: str) -> bytes:
    """Draw a metafile and return it as PNG, cut to its content.

    Raises ``UnreadablePictureError`` when the worker has no LibreOffice, and
    ``ValueError`` when the metafile does not convert.
    """

    command = soffice_command()
    if not command:
        raise UnreadablePictureError("drawing a metafile needs LibreOffice on the worker")
    with _DRAWING, tempfile.TemporaryDirectory(prefix="kg-picture-") as folder:
        source = Path(folder) / f"picture{VECTOR_SUFFIXES[content_type]}"
        source.write_bytes(payload)
        page = run_soffice(
            command, source, target=_png_target(), timeout=DRAWING_TIMEOUT_SECONDS
        ).read_bytes()
    return _cut_to_content(page)


def _png_target() -> str:
    size = {
        "PixelWidth": {"type": "long", "value": str(_PAGE_WIDTH_PX)},
        "PixelHeight": {"type": "long", "value": str(_PAGE_HEIGHT_PX)},
    }
    return f"png:draw_png_Export:{json.dumps(size, separators=(',', ':'))}"


def _cut_to_content(page: bytes) -> bytes:
    """The drawn page on white, without the empty paper around the drawing."""

    from PIL import Image, ImageChops  # noqa: PLC0415 - only pictures pay for the imaging library.

    with Image.open(io.BytesIO(page)) as opened:
        drawn = opened.convert("RGBA")
    image = Image.new("RGBA", drawn.size, "white")
    image.alpha_composite(drawn)
    flat = image.convert("RGB")
    box = ImageChops.difference(flat, Image.new("RGB", flat.size, "white")).getbbox()
    if box is not None:
        left, top, right, bottom = box
        flat = flat.crop(
            (
                max(0, left - _MARGIN_PX),
                max(0, top - _MARGIN_PX),
                min(flat.width, right + _MARGIN_PX),
                min(flat.height, bottom + _MARGIN_PX),
            )
        )
    buffer = io.BytesIO()
    flat.save(buffer, format="PNG")
    return buffer.getvalue()
