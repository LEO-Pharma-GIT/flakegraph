# SPDX-License-Identifier: Apache-2.0
"""Legacy binary PowerPoint decks (``.ppt``) read through a ``.pptx`` conversion.

The parser reads Office packages, which a ``.ppt`` is not: LibreOffice converts
the deck to ``.pptx`` and the ``.pptx`` path reads it. LibreOffice is optional
on a worker (the image installs it with ``KG_INSTALL_LIBREOFFICE``). Without it
a ``.ppt`` fails with a reason saying so, rather than being dropped unseen.

The conversion treats the deck as untrusted input:

- it runs on a copy with a fixed name, so a file name never reaches the
  command line;
- it gets its own LibreOffice profile and home folder, and a time limit;
- it runs under LibreOffice's default macro security, which runs no
  unsigned macro, and a headless conversion has no prompt to allow one.

A deck's pictures are read from the same conversion that its pages were parsed
from, because parsing and picture reading happen in one task. Each process
keeps its few most recent conversions, keyed by the file's path, size and
modification time.
"""

from __future__ import annotations

import atexit
import os
import shutil
import subprocess
import tempfile
import threading
from collections import OrderedDict
from pathlib import Path

LEGACY_PRESENTATION_SUFFIX = ".ppt"
SOFFICE_ENV = "KG_SOFFICE"
CONVERSION_TIMEOUT_SECONDS = 300
MAX_LEGACY_SOURCE_BYTES = 200 * 1024 * 1024
_KEPT_CONVERSIONS = 4
# One LibreOffice at a time, whatever it converts, keeps a worker's memory where it was.
_SOFFICE = threading.Lock()


class LegacyOfficeUnavailableError(ValueError):
    """No LibreOffice on this worker to convert a legacy ``.ppt`` deck."""


def soffice_command() -> str | None:
    """The LibreOffice executable to convert with: ``KG_SOFFICE``, else the first on PATH."""

    configured = os.environ.get(SOFFICE_ENV, "").strip()
    if configured:
        return configured
    return shutil.which("soffice") or shutil.which("libreoffice")


class _Conversions:
    """The most recent conversions of this process, each in its own temporary folder."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entries: OrderedDict[tuple[str, int, int], tuple[Path, Path]] = OrderedDict()
        atexit.register(self.clear)

    def pptx(self, source: Path) -> Path:
        stat = source.stat()
        key = (str(source.resolve()), stat.st_size, stat.st_mtime_ns)
        with self._lock:
            entry = self._entries.get(key)
            if entry is not None and entry[1].is_file():
                self._entries.move_to_end(key)
                return entry[1]
            folder = Path(tempfile.mkdtemp(prefix="kg-ppt-"))
            try:
                converted = _convert(source, folder)
            except BaseException:
                shutil.rmtree(folder, ignore_errors=True)
                raise
            self._entries[key] = (folder, converted)
            while len(self._entries) > _KEPT_CONVERSIONS:
                _, (old, _) = self._entries.popitem(last=False)
                shutil.rmtree(old, ignore_errors=True)
            return converted

    def clear(self) -> None:
        with self._lock:
            for folder, _ in self._entries.values():
                shutil.rmtree(folder, ignore_errors=True)
            self._entries.clear()


_CONVERSIONS = _Conversions()


def converted_pptx(source: Path) -> Path:
    """Return a ``.pptx`` conversion of the legacy deck at ``source``.

    Raises ``LegacyOfficeUnavailableError`` when the worker has no LibreOffice,
    and ``ValueError`` when the deck is too large or does not convert.
    """

    return _CONVERSIONS.pptx(source)


def _convert(source: Path, folder: Path) -> Path:
    command = soffice_command()
    if not command:
        raise LegacyOfficeUnavailableError(
            "Legacy .ppt decks are converted with LibreOffice, which this worker does not have: "
            "save the deck as .pptx, or run workers built with KG_INSTALL_LIBREOFFICE=true "
            f"(or set {SOFFICE_ENV} to a soffice executable)."
        )
    if source.stat().st_size > MAX_LEGACY_SOURCE_BYTES:
        raise ValueError(f"Legacy deck exceeds the {MAX_LEGACY_SOURCE_BYTES} byte source limit")
    deck = folder / "deck.ppt"
    shutil.copyfile(source, deck)
    converted = run_soffice(command, deck, target="pptx", timeout=CONVERSION_TIMEOUT_SECONDS)
    deck.unlink(missing_ok=True)
    return converted


def run_soffice(command: str, source: Path, *, target: str, timeout: int) -> Path:
    """Convert ``source`` with LibreOffice and return the new file beside it, in ``out``.

    ``target`` is what ``--convert-to`` takes: an extension, with an export
    filter and its options after a colon when they matter. The source's folder
    is the conversion's own: its LibreOffice profile and home live there too.
    Raises ``ValueError`` when the file does not convert.
    """

    folder = source.parent
    profile = folder / "profile"
    output = folder / "out"
    profile.mkdir()
    output.mkdir()
    environment = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": str(folder),
        "TMPDIR": str(folder),
        "LANG": os.environ.get("LANG", "C.UTF-8"),
    }
    try:
        with _SOFFICE:
            completed = subprocess.run(
                [
                    command,
                    "--headless",
                    "--norestore",
                    "--nologo",
                    "--nodefault",
                    "--nolockcheck",
                    f"-env:UserInstallation={profile.as_uri()}",
                    "--convert-to",
                    target,
                    "--outdir",
                    str(output),
                    str(source),
                ],
                capture_output=True,
                timeout=timeout,
                env=environment,
                cwd=folder,
                check=False,
            )
    except subprocess.TimeoutExpired as error:
        raise ValueError(
            f"LibreOffice did not convert the {source.stem} within {timeout} s"
        ) from error
    except OSError as error:
        raise LegacyOfficeUnavailableError(f"LibreOffice could not be started: {error}") from error
    converted = output / f"{source.stem}.{target.partition(':')[0]}"
    if completed.returncode != 0 or not converted.is_file():
        detail = (completed.stderr or completed.stdout or b"").decode("utf-8", "replace").strip()
        raise ValueError(
            f"LibreOffice could not convert the {source.stem} "
            f"(exit {completed.returncode}): {detail[-300:]}"
        )
    return converted
