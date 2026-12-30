# SPDX-License-Identifier: Apache-2.0
"""Which part of a deck a slide stands in.

A deck is read slide by slide, but a slide rarely repeats what the divider
above it said: after "Garden visit: Norway" come six slides that never name
Norway, inside a deck about another country. Two things a deck's file states
place a slide: the named sections its author sorted the slides into, and the
divider slides, which use a layout made for them - a cover, a breaker, a section
header - and hold a title and little else.
"""

from __future__ import annotations

import re

# A divider holds a title and perhaps a presenter or a date; a slide with more
# text than this has something to say of its own, whatever its layout.
_MAX_DIVIDER_WORDS = 20
_MAX_TITLE_CHARS = 120
# Templates number the copies of a layout: "1_Breaker".
_COPY_NUMBER = re.compile(r"^(?:\d+_)+")
_COVER_LAYOUT = re.compile(r"cover\b|title(?: slide| page)?$|front ?page")
_BREAKER_LAYOUT = re.compile(r"\b(?:breaker|divider|section|chapter|separator|transition)\b")
# What PowerPoint calls the slides above the first section an author named.
_UNNAMED_SECTIONS = {
    "",
    "default section",
    "untitled section",
    "standardabschnitt",
    "abschnitt ohne titel",
    "section par défaut",
    "section sans titre",
    "sección predeterminada",
    "sección sin título",
    "sezione predefinita",
    "sezione senza titolo",
    "standardafsnit",
    "standardavsnitt",
    "standaardsectie",
    "seção padrão",
}

COVER = 1
BREAKER = 2


def divider_rank(layout_name: str, layout_type: str, text: str) -> int:
    """How far up a slide divides its deck: a cover above a breaker, 0 for neither."""

    if not text or len(text.split()) > _MAX_DIVIDER_WORDS:
        return 0
    name = _COPY_NUMBER.sub("", layout_name.strip()).strip().lower()
    if layout_type == "secHead" or _BREAKER_LAYOUT.search(name):
        return BREAKER
    if layout_type == "title" or _COVER_LAYOUT.match(name):
        return COVER
    return 0


class SlideSections:
    """The sections above each slide of a deck, taken in the order they are shown."""

    def __init__(self, named: dict[str, str]) -> None:
        # One section over the whole deck tells no slide from another.
        self._named = named if len(set(named.values())) > 1 else {}
        self._section = ""
        self._dividers: dict[int, str] = {}
        self._first = True

    def above(self, slide: str, rank: int, title: str) -> list[str]:
        """The sections a slide stands under, outermost first; a divider then opens its own."""

        section = " ".join(self._named.get(slide, "").split())
        if section != self._section:
            self._section = section
            self._dividers = {}
        if rank:
            self._dividers = {at: held for at, held in self._dividers.items() if at < rank}
        path = [] if section.casefold() in _UNNAMED_SECTIONS else [section]
        for _, held in sorted(self._dividers.items()):
            if held.casefold() not in {name.casefold() for name in path}:
                path.append(held)
        # The first slide is the deck's own title, which the file's name already gives.
        if rank and not self._first:
            self._dividers[rank] = " ".join(title.split())[:_MAX_TITLE_CHARS]
        self._first = False
        return path
