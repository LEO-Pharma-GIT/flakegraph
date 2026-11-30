"""Macro-enabled (.pptm) and legacy binary (.ppt) PowerPoint decks are read, not skipped.

Every fixture here is built in code from invented names and numbers.
"""

from __future__ import annotations

import shutil
import stat
import subprocess
import tempfile
import zipfile
from collections.abc import Iterator
from pathlib import Path

import pytest
from test_builtin_office_structure import para, png_bytes, sp, write_pptx

from kg_processor.adapters.files.common import SUPPORTED_SUFFIXES
from kg_processor.adapters.files.local import LocalFileSource
from kg_processor.adapters.ocr import legacy_office
from kg_processor.adapters.ocr.builtin_text import BuiltinTextOcrProvider, read_image_bytes
from kg_processor.adapters.ocr.fallback import FallbackOcrProvider
from kg_processor.adapters.ocr.legacy_office import LegacyOfficeUnavailableError
from kg_processor.domain.documents import InputFile, ParsedDocument
from kg_processor.ports.ocr import OCR_SUPPORTED_SUFFIXES, OcrOptions

MACRO_MAIN = "application/vnd.ms-powerpoint.presentation.macroEnabled.main+xml"
VBA_BYTES = b'Attribute VB_Name = "Module1"\nSub AutoOpen()\nEnd Sub\n'


def picture(rid: str = "rIdImg") -> str:
    return (
        '<p:pic><p:nvPicPr><p:cNvPr id="4" name="Chart image" descr="Orbit chart"/>'
        "<p:cNvPicPr/><p:nvPr/></p:nvPicPr>"
        f'<p:blipFill><a:blip r:embed="{rid}"/></p:blipFill>'
        '<p:spPr><a:xfrm><a:off x="0" y="2000000"/><a:ext cx="100" cy="100"/></a:xfrm></p:spPr>'
        "</p:pic>"
    )


def write_deck(path: Path) -> None:
    write_pptx(
        path,
        [
            (sp(para("Orbit survey wave 3"), x=0, y=0, ph='<p:ph type="title"/>'), []),
            (
                sp(para("Share of respondents: 42%"), x=0, y=0) + picture(),
                [("rIdImg", "image", "../media/image1.png")],
            ),
        ],
        parts={"ppt/media/image1.png": png_bytes()},
    )


def write_macro_deck(path: Path) -> None:
    """A .pptx package turned macro-enabled: its main content type and a VBA part."""

    plain = path.with_suffix(".plain.pptx")
    write_deck(plain)
    with zipfile.ZipFile(plain) as source, zipfile.ZipFile(path, "w") as target:
        for item in source.infolist():
            data = source.read(item.filename)
            if item.filename == "[Content_Types].xml":
                data = data.replace(
                    b"</Types>",
                    f'<Override PartName="/ppt/presentation.xml" ContentType="{MACRO_MAIN}"/>'
                    '<Default Extension="bin" ContentType="application/vnd.ms-office.vbaProject"/>'
                    "</Types>".encode(),
                )
            target.writestr(item, data)
        target.writestr("ppt/vbaProject.bin", VBA_BYTES)
    plain.unlink()


def parse(path: Path) -> tuple[ParsedDocument, BuiltinTextOcrProvider]:
    provider = BuiltinTextOcrProvider()
    return provider.parse(LocalFileSource(path.parent).list_files()[0], OcrOptions()), provider


def texts(document: ParsedDocument) -> str:
    return "\n".join(page.markdown for page in document.pages)


@pytest.fixture(autouse=True)
def fresh_conversions() -> Iterator[None]:
    legacy_office._CONVERSIONS.clear()
    yield
    legacy_office._CONVERSIONS.clear()


def test_every_source_and_the_builtin_parser_take_both_formats() -> None:
    assert {".pptm", ".ppt"} <= SUPPORTED_SUFFIXES
    assert {".pptm", ".ppt"} <= OCR_SUPPORTED_SUFFIXES["builtin_text"]
    # MinerU reads neither, so a fallback never routes these decks to it.
    assert not {".pptm", ".ppt"} & OCR_SUPPORTED_SUFFIXES["mineru_api"]


def test_a_macro_enabled_deck_reads_like_a_pptx_and_its_macro_part_is_never_read(
    tmp_path: Path,
) -> None:
    deck = tmp_path / "docs" / "Orbit wave 3.pptm"
    deck.parent.mkdir()
    write_macro_deck(deck)

    document, provider = parse(deck)

    assert [page.page_number for page in document.pages] == [1, 2]
    assert "Orbit survey wave 3" in texts(document)
    assert "42%" in texts(document)
    assert "AutoOpen" not in texts(document)
    assert all(
        "vba" not in str(asset.metadata.get("member", "")).lower() for asset in document.assets
    )
    (asset,) = document.assets
    file = LocalFileSource(deck.parent).list_files()[0]
    assert provider.read_picture(file, asset) == png_bytes()
    assert read_image_bytes(deck, asset) == png_bytes()


def write_fake_soffice(tmp_path: Path, deck: Path, *, exit_code: int = 0, sleep: int = 0) -> Path:
    """A stand-in for soffice that writes ``deck`` as its conversion and logs its argv."""

    script = tmp_path / "fake-soffice"
    log = tmp_path / "soffice.log"
    script.write_text(
        "#!/bin/sh\n"
        f'echo "$@" >> "{log}"\n'
        f"sleep {sleep}\n"
        f"if [ {exit_code} -ne 0 ]; then\n"
        f"  echo 'source file could not be loaded' >&2; exit {exit_code}\n"
        "fi\n"
        'out=""; prev=""\n'
        'for arg in "$@"; do [ "$prev" = "--outdir" ] && out="$arg"; prev="$arg"; done\n'
        f'cp "{deck}" "$out/deck.pptx"\n'
    )
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return script


def test_a_legacy_deck_is_converted_once_and_read_through_the_pptx_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    converted = tmp_path / "converted.pptx"
    write_deck(converted)
    monkeypatch.setenv(legacy_office.SOFFICE_ENV, str(write_fake_soffice(tmp_path, converted)))
    deck = tmp_path / "docs" / "-rf Orbit 'wave' 2.ppt"
    deck.parent.mkdir()
    deck.write_bytes(b"\xd0\xcf\x11\xe0 invented legacy deck")

    document, provider = parse(deck)

    assert "Orbit survey wave 3" in texts(document)
    assert document.mime_type == "application/vnd.ms-powerpoint"
    (asset,) = document.assets
    file = LocalFileSource(deck.parent).list_files()[0]
    assert provider.read_picture(file, asset) == png_bytes()
    calls = (tmp_path / "soffice.log").read_text().splitlines()
    # One conversion served the pages and the picture, run on a copy with a
    # fixed name in its own profile.
    assert len(calls) == 1
    assert "--headless" in calls[0] and "--convert-to pptx" in calls[0]
    assert "-env:UserInstallation=file://" in calls[0]
    assert calls[0].endswith("/deck.ppt")
    assert "Orbit" not in calls[0]


def test_a_legacy_deck_without_libreoffice_fails_with_how_to_read_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(legacy_office.SOFFICE_ENV, raising=False)
    monkeypatch.setattr(shutil, "which", lambda name: None)
    deck = tmp_path / "docs" / "Orbit wave 2.ppt"
    deck.parent.mkdir()
    deck.write_bytes(b"\xd0\xcf\x11\xe0 invented legacy deck")
    file = LocalFileSource(deck.parent).list_files()[0]

    with pytest.raises(LegacyOfficeUnavailableError, match="KG_INSTALL_LIBREOFFICE"):
        BuiltinTextOcrProvider().parse(file, OcrOptions())

    class Secondary:
        def parse(
            self, file: InputFile, options: OcrOptions
        ) -> ParsedDocument:  # pragma: no cover - must not be reached
            raise AssertionError("a legacy deck was routed to the secondary parser")

    fallback = FallbackOcrProvider(
        BuiltinTextOcrProvider(),
        Secondary(),
        primary_name="builtin_text",
        secondary_name="other",
        min_characters_per_page=80,
        max_sparse_page_ratio=0.2,
        max_unbroken_text_ratio=0.5,
        max_fragmented_text_ratio=0.15,
        max_unspaced_page_ratio=0.25,
    )
    with pytest.raises(LegacyOfficeUnavailableError):
        fallback.parse(file, OcrOptions())


def test_a_failed_or_stuck_conversion_is_an_error_and_leaves_nothing_behind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    converted = tmp_path / "converted.pptx"
    write_deck(converted)
    deck = tmp_path / "docs" / "Orbit wave 2.ppt"
    deck.parent.mkdir()
    deck.write_bytes(b"\xd0\xcf\x11\xe0 invented legacy deck")
    file = LocalFileSource(deck.parent).list_files()[0]
    before = set(Path(tempfile.gettempdir()).glob("kg-ppt-*"))

    monkeypatch.setenv(
        legacy_office.SOFFICE_ENV, str(write_fake_soffice(tmp_path, converted, exit_code=1))
    )
    with pytest.raises(ValueError, match="could not be loaded"):
        BuiltinTextOcrProvider().parse(file, OcrOptions())

    monkeypatch.setattr(legacy_office, "CONVERSION_TIMEOUT_SECONDS", 1)
    monkeypatch.setenv(
        legacy_office.SOFFICE_ENV, str(write_fake_soffice(tmp_path, converted, sleep=5))
    )
    with pytest.raises(ValueError, match="within 1 s"):
        BuiltinTextOcrProvider().parse(file, OcrOptions())

    assert set(Path(tempfile.gettempdir()).glob("kg-ppt-*")) == before


FLAT_PRESENTATION = """<?xml version="1.0" encoding="UTF-8"?>
<office:document xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0"
 xmlns:draw="urn:oasis:names:tc:opendocument:xmlns:drawing:1.0"
 xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0"
 xmlns:svg="urn:oasis:names:tc:opendocument:xmlns:svg-compatible:1.0"
 office:version="1.3" office:mimetype="application/vnd.oasis.opendocument.presentation">
 <office:body><office:presentation>
  <draw:page draw:name="p1"><draw:frame svg:x="1cm" svg:y="1cm" svg:width="20cm" svg:height="3cm">
   <draw:text-box><text:p>Orbit survey wave 3</text:p></draw:text-box></draw:frame></draw:page>
  <draw:page draw:name="p2"><draw:frame svg:x="1cm" svg:y="1cm" svg:width="20cm" svg:height="3cm">
   <draw:text-box><text:p>Share of respondents: 42%</text:p></draw:text-box></draw:frame>
  </draw:page>
 </office:presentation></office:body></office:document>
"""


@pytest.mark.skipif(not shutil.which("soffice"), reason="LibreOffice is not installed")
def test_a_real_legacy_deck_is_read_through_libreoffice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(legacy_office.SOFFICE_ENV, raising=False)
    source = tmp_path / "deck.fodp"
    source.write_text(FLAT_PRESENTATION)
    docs = tmp_path / "docs"
    docs.mkdir()
    # LibreOffice writes the legacy binary deck the test then reads back.
    subprocess.run(
        [
            "soffice",
            "--headless",
            f"-env:UserInstallation={(tmp_path / 'profile').as_uri()}",
            "--convert-to",
            "ppt",
            "--outdir",
            str(docs),
            str(source),
        ],
        check=True,
        capture_output=True,
        timeout=300,
    )

    document, _ = parse(docs / "deck.ppt")

    assert [page.page_number for page in document.pages] == [1, 2]
    assert "Orbit survey wave 3" in texts(document)
    assert "42%" in texts(document)
