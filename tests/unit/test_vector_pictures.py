"""Vector pictures in Office files are drawn as PNG before a model reads them."""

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


SVG = (
    b'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="20"'
    b' height="10"><defs><path id="p" d="M0 0h9v9z"/></defs><use xlink:href="#p"/>'
    b'<rect width="9" height="9" fill="url(#g)"/><image href="data:image/png;base64,AA=="/></svg>'
)


def test_a_picture_kept_only_as_svg_is_read_and_drawn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    alone = (
        "<a:blip><a:extLst><a:ext uri='{96DAC541-7B7A-43D3-8B79-37D633B846F1}'>"
        "<asvg:svgBlip xmlns:asvg='http://schemas.microsoft.com/office/drawing/2016/SVG/main'"
        " r:embed='rIdImg'/></a:ext></a:extLst></a:blip>"
    )
    path = tmp_path / "deck.pptx"
    write_pptx(
        path,
        [
            (
                picture().replace('<a:blip r:embed="rIdImg"/>', alone),
                [("rIdImg", "image", "../media/image1.svg")],
            )
        ],
        parts={"ppt/media/image1.svg": SVG},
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
    assert asset.metadata["content_type"] == "image/svg+xml"

    monkeypatch.setenv(SOFFICE_ENV, str(fake_soffice(tmp_path)))
    assert BuiltinTextOcrProvider().read_picture(file, asset).startswith(b"\x89PNG")
    assert (tmp_path / "soffice.log").read_text().strip().endswith("picture.svg")


@pytest.mark.parametrize(
    "outside",
    [
        SVG.replace(b"#p", b"file:///etc/hosts"),
        SVG.replace(b"#p", b" http://example.test/a.svg"),
        SVG.replace(b"url(#g)", b"url( 'https://example.test/g')"),
        SVG.replace(b"image/png;base64", b"image/svg+xml;base64"),
        SVG.replace(b"<defs>", b"<style>@import 'a.css';</style><defs>"),
        b'<!DOCTYPE svg [<!ENTITY a SYSTEM "file:///etc/hosts">]>' + SVG,
        SVG.decode().encode("utf-16"),
        b"\x1f\x8b" + SVG,
    ],
)
def test_an_svg_that_refers_outside_itself_is_never_drawn(
    outside: bytes, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(SOFFICE_ENV, str(fake_soffice(tmp_path)))
    with pytest.raises(UnreadablePictureError, match="outside itself"):
        drawn_picture(outside, "image/svg+xml")
    assert not (tmp_path / "soffice.log").exists()


@pytest.mark.parametrize(
    ("view_box", "size"),
    [
        (b"0 0 40 10", ("2000", "500")),
        (b"-5,-5,10,20", ("1000", "2000")),
        (b"0 0 0 0", ("2000", "2000")),
    ],
)
def test_an_svg_is_drawn_in_its_own_proportions(
    view_box: bytes, size: tuple[str, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(SOFFICE_ENV, str(fake_soffice(tmp_path)))
    drawn_picture(SVG.replace(b"<svg ", b'<svg viewBox="' + view_box + b'" '), "image/svg+xml")
    call = (tmp_path / "soffice.log").read_text()
    assert f'"PixelWidth":{{"type":"long","value":"{size[0]}"}}' in call
    assert f'"PixelHeight":{{"type":"long","value":"{size[1]}"}}' in call


def test_a_drawing_that_shows_nothing_on_white_is_not_sent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = fake_soffice(tmp_path)
    Image.new("RGB", (60, 80), "white").save(tmp_path / "page.png")
    monkeypatch.setenv(SOFFICE_ENV, str(script))
    with pytest.raises(UnreadablePictureError, match="nothing shows"):
        drawn_picture(SVG, "image/svg+xml")
