"""Windows metafiles in Office files are drawn as PNG before a model reads them."""

from __future__ import annotations

import io
import shutil
import stat
import struct
from pathlib import Path

import pytest
from PIL import Image, ImageDraw
from test_builtin_office_structure import para, sp, write_pptx
from test_presentation_formats import picture

from kg_processor.adapters.ocr.builtin_text import BuiltinTextOcrProvider
from kg_processor.adapters.ocr.legacy_office import SOFFICE_ENV
from kg_processor.adapters.ocr.vector_pictures import drawn_picture
from kg_processor.domain.documents import InputFile, ParsedAsset
from kg_processor.ports.ocr import OcrOptions, UnreadablePictureError


def metafile() -> bytes:
    """A small EMF: one filled black rectangle on a 200 by 100 pixel drawing."""

    def record(kind: int, body: bytes) -> bytes:
        return struct.pack("<II", kind, 8 + len(body)) + body

    select_black = record(37, struct.pack("<I", 0x80000004))
    rectangle = record(43, struct.pack("<4i", 20, 20, 180, 80))
    end = record(14, struct.pack("<III", 0, 16, 20))
    records = select_black + rectangle + end
    size = 88 + len(records)
    bounds = struct.pack("<4i", 0, 0, 200, 100)
    frame = struct.pack("<4i", 0, 0, 5292, 2646)
    counts = struct.pack("<IIIIHHIII", 0x464D4520, 0x10000, size, 4, 1, 0, 0, 0, 0)
    device = struct.pack("<4i", 1920, 1080, 508, 286)
    return struct.pack("<II", 1, 88) + bounds + frame + counts + device + records


def fake_soffice(tmp_path: Path, exit_code: int = 0) -> Path:
    """A stand-in for soffice that writes a page with a black box in its middle."""

    page = Image.new("RGBA", (600, 800), (0, 0, 0, 0))
    ImageDraw.Draw(page).rectangle((200, 300, 399, 399), fill=(0, 0, 0, 255))
    page.save(tmp_path / "page.png")
    script = tmp_path / "fake-soffice"
    script.write_text(
        "#!/bin/sh\n"
        f'echo "$@" >> "{tmp_path / "soffice.log"}"\n'
        f"[ {exit_code} -eq 0 ] || exit {exit_code}\n"
        'out=""; prev=""\n'
        'for arg in "$@"; do [ "$prev" = "--outdir" ] && out="$arg"; prev="$arg"; done\n'
        f'cp "{tmp_path / "page.png"}" "$out/picture.png"\n'
    )
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return script


def test_a_metafile_is_drawn_on_white_and_cut_to_its_content(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(SOFFICE_ENV, str(fake_soffice(tmp_path)))

    with Image.open(io.BytesIO(drawn_picture(metafile(), "image/x-emf"))) as drawn:
        assert drawn.format == "PNG"
        assert drawn.size == (224, 124)
        assert drawn.getpixel((0, 0)) == (255, 255, 255)
        assert drawn.getpixel((112, 62)) == (0, 0, 0)

    call = (tmp_path / "soffice.log").read_text()
    assert "PixelWidth" in call and call.strip().endswith("picture.emf")


def test_a_metafile_needs_libreoffice_and_one_that_works(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(SOFFICE_ENV, raising=False)
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    with pytest.raises(UnreadablePictureError, match="LibreOffice"):
        drawn_picture(metafile(), "image/x-emf")

    monkeypatch.setenv(SOFFICE_ENV, str(fake_soffice(tmp_path, exit_code=1)))
    with pytest.raises(ValueError, match="could not convert the picture"):
        drawn_picture(metafile(), "image/x-emf")


def deck_with_metafile(path: Path) -> tuple[InputFile, ParsedAsset]:
    write_pptx(
        path,
        [
            (
                sp(para("Orbit survey wave 3"), x=0, y=0) + picture(),
                [("rIdImg", "image", "../media/image1.emf")],
            )
        ],
        parts={"ppt/media/image1.emf": metafile()},
    )
    file = InputFile(
        id="file_deck",
        path=path,
        source_uri=path.as_uri(),
        checksum="deck",
        mime_type="application/vnd.openxmlformats-officedocument.presentationml.presentation",
        size_bytes=path.stat().st_size,
    )
    (asset,) = BuiltinTextOcrProvider().parse(file, OcrOptions()).assets
    return file, asset


def test_a_decks_metafile_comes_back_as_png(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    file, asset = deck_with_metafile(tmp_path / "deck.pptx")
    assert asset.metadata["content_type"] == "image/x-emf"
    monkeypatch.setenv(SOFFICE_ENV, str(fake_soffice(tmp_path)))

    assert BuiltinTextOcrProvider().read_picture(file, asset).startswith(b"\x89PNG")


@pytest.mark.skipif(not shutil.which("soffice"), reason="LibreOffice is not installed")
def test_a_real_metafile_is_drawn_by_libreoffice() -> None:
    with Image.open(io.BytesIO(drawn_picture(metafile(), "image/x-emf"))) as drawn:
        assert drawn.width > drawn.height
        centre = drawn.convert("L").getpixel((drawn.width // 2, drawn.height // 2))
    assert centre == 0
