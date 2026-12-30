# SPDX-License-Identifier: Apache-2.0
"""Vector pictures (EMF, WMF, SVG) drawn as PNG, so that a vision model can read them.

Office stores a pasted table, chart or drawing as a metafile and a logo or icon
as SVG: lists of drawing commands no image model decodes. LibreOffice draws
them, under the same precautions as a legacy deck (see ``legacy_office``). It is
optional on a worker; without it these pictures stay unread and are counted so.
"""

from __future__ import annotations

import io
import json
import re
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
    "image/svg+xml": ".svg",
}
# An SVG can name files and addresses for the program that draws it to open. A
# drawing from a document has no business doing so: only references within the
# file and pictures written into it are drawn.
_INSIDE = rb"\#|data:image/(?:png|jpe?g|gif)[;,]"
_SVG_REACHES_OUT_RE = re.compile(
    rb"<!DOCTYPE|<!ENTITY|<\?xml-stylesheet|@import"
    rb"|(?:href|src)\s*=\s*[\"']\s*(?!\s|" + _INSIDE + rb")"
    rb"|url\(\s*[\"']?\s*(?!\s|[\"']|" + _INSIDE + rb")",
    re.IGNORECASE,
)
DRAWING_TIMEOUT_SECONDS = 60
# LibreOffice sets a metafile on an A4 page and exports the whole page, at 96
# dots per inch unless told otherwise, where a table's text cannot be read. The
# page is drawn this large instead and cut to what is on it. An SVG's page is
# the drawing itself, so it is drawn in its own proportions, this long at most.
_PAGE_WIDTH_PX = 3000
_PAGE_HEIGHT_PX = 4243
_SVG_SIDE_PX = 2000
_VIEW_BOX_RE = re.compile(
    rb"""<svg\b[^>]*?\bviewBox\s*=\s*["']\s*[-+.\de]+[\s,]+[-+.\de]+[\s,]+([.\d]+)[\s,]+([.\d]+)\s*["']"""
)
_MARGIN_PX = 12
# A document's pictures are read several at a time; one LibreOffice at a time
# keeps a worker's memory where it was.
_DRAWING = threading.Lock()


def drawn_picture(payload: bytes, content_type: str) -> bytes:
    """Draw a vector picture and return it as PNG, cut to its content.

    Raises ``UnreadablePictureError`` when the worker has no LibreOffice, an
    SVG refers to something outside itself or nothing shows on white, and
    ``ValueError`` when the picture does not convert.
    """

    command = soffice_command()
    if not command:
        raise UnreadablePictureError("drawing a vector picture needs LibreOffice on the worker")
    size = (_PAGE_WIDTH_PX, _PAGE_HEIGHT_PX)
    if VECTOR_SUFFIXES[content_type] == ".svg":
        if _reaches_out(payload):
            raise UnreadablePictureError("the SVG refers to something outside itself")
        size = _svg_size(payload)
    with _DRAWING, tempfile.TemporaryDirectory(prefix="kg-picture-") as folder:
        source = Path(folder) / f"picture{VECTOR_SUFFIXES[content_type]}"
        source.write_bytes(payload)
        page = run_soffice(
            command, source, target=_png_target(*size), timeout=DRAWING_TIMEOUT_SECONDS
        ).read_bytes()
    return _cut_to_content(page)


def _reaches_out(svg: bytes) -> bool:
    """Whether an SVG refers to anything outside itself, or cannot be told not to."""

    # Compressed, or in an encoding whose references the pattern would not see.
    if svg.startswith(b"\x1f\x8b") or b"\0" in svg:
        return True
    return _SVG_REACHES_OUT_RE.search(svg) is not None


def _svg_size(svg: bytes) -> tuple[int, int]:
    """How large to draw an SVG: in the proportions of its view box, else square."""

    found = _VIEW_BOX_RE.search(svg)
    try:
        width, height = (float(side) for side in found.groups()) if found else (1.0, 1.0)
        scale = _SVG_SIDE_PX / max(width, height)
        return max(1, round(width * scale)), max(1, round(height * scale))
    except (ValueError, ZeroDivisionError, OverflowError):
        return _SVG_SIDE_PX, _SVG_SIDE_PX


def _png_target(width: int, height: int) -> str:
    size = {
        "PixelWidth": {"type": "long", "value": str(width)},
        "PixelHeight": {"type": "long", "value": str(height)},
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
    if box is None:
        # Empty, or white and made to stand on a coloured slide.
        raise UnreadablePictureError("nothing shows of the picture on white")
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
