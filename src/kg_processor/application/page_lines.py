# SPDX-License-Identifier: Apache-2.0
"""What of a page's reading is worth keeping beside the page's own text.

A model that sees a page tells well what belongs to what - which line of a chart
is which orchard, which heading a box stands under - and is less sure of what a
parser takes from the file exactly: a long run of values, a date worked out from
where a marker stands. So a reading is held against the page before any of it
is kept:

- a line the page already says is left out;
- a line that restates one of the page's charts or tables gives way to the
  file's own values, under the name the reading gives them where the file has
  none;
- a line that dates what the parser has dated from a calendar's columns, or that
  gives a date only the place of a marker under a time axis could give, is left
  out;
- the long form a reading gives an abbreviation is taken out unless the document
  gives it;
- a country that a document in English never mentions, most often a flag taken
  for another one, is not taken from a picture.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Literal

from pydantic import ValidationError

from kg_processor.application.country_names import countries_named, mentions_country
from kg_processor.domain.documents import ParsedPage
from kg_processor.domain.tables import (
    CALENDAR_HEADING,
    ChartData,
    TableData,
    is_placeholder_series_name,
)

# Raised when a change here makes the same reading keep other lines: a cached
# document holds what was kept.
PAGE_LINES_REVISION = 1

# A line is said already when this share of its words stand in one line of the page.
_SAID_SHARE = 0.8
# A line dates a calendar's entry when it holds this share of the entry's words.
_ENTRY_SHARE = 0.7
# Fewer values than this do not tell which column of a table a line restates.
_FEWEST_VALUES = 3
# The share of a line's values that must be found, in order, in the column.
_MATCHED_SHARE = 0.75
# How many of a line's values may be passed over to find a column's next one.
_REACH = 3
# More places the document never names than this make a page of flags, which
# stand nowhere in words, rather than a flag mistaken.
_MOST_MISTAKEN_PLACES = 2
# What is left of a line once a place is taken out must still say something.
_SHORTEST_LINE = 30

# Words English runs on and its neighbours do not share, and the share of a
# text's words they make up at least where it is in English, even on slides.
_ENGLISH_WORDS = frozenset(
    ("the", "and", "with", "are", "from", "this", "that", "which", "their", "has")
)
_ENGLISH_SHARE = 0.025

_WORD_RE = re.compile(r"[^\W_]+(?:[.,]\d+)*")
_COMMON = (
    "the and are for with that this from has have was were its their not per into which under "
    "also page chart table shows states section titled value values listed includes include"
)
_COMMON_WORDS = frozenset(_COMMON.split())
_DATE_RE = re.compile(
    r"\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\b|\bQ[1-4]\b|\b20\d\d\b", re.I
)
_NUMBER_RE = re.compile(r"(?<![\w.,])[-+]?\d+(?:[.,]\d+)*(?![.,]?\w)")
_THOUSANDS_RE = re.compile(r"[-+]?[1-9]\d{0,2}(?:[.,]\d{3})+")
# Numbers that count people or name a point in time or a rank, not what is plotted.
_NOT_VALUES_RE = re.compile(
    r"\((?:n|N|p) ?[=<][^)]*\)"
    r"|\b(?:day|week|month|quarter|year|wave|phase|page|top|bottom)[ -]?[-+]?\d+\b",
    re.I,
)
_VERB_RE = re.compile(
    r"\b(?:shows?|displays?|has|have|had|reports?|is|are|was|were|starts?|reach(?:es)?|goes"
    r"|gives?|stands?|with|at|from)\b"
)
# Words that say how a chart looks rather than what it is of.
_LOOKS = (
    "the and for with that this chart graph line bar bars column columns row value values "
    "percentage share representing displays shows group measuring color colour green blue dark "
    "light grey gray red orange yellow"
)
_CHART_WORDS = frozenset(_LOOKS.split())

LeftOut = Literal[
    "already_said", "restates_table", "dated_by_parser", "dated_by_eye", "place_not_in_document"
]


@dataclass
class KeptReading:
    """The lines of a reading that add to its page, and why others do not."""

    lines: list[str] = field(default_factory=list)
    # What the page is about, when neither its text nor the file's name says so.
    subject: str | None = None
    left_out: Counter[LeftOut] = field(default_factory=Counter)
    # Lines given the file's own values.
    corrected: int = 0


def keep_what_adds(
    subject: str, lines: Sequence[str], page: ParsedPage, *, document_text: str, file_name: str
) -> KeptReading:
    """Hold a page's reading against the page and its document, and keep what adds to them.

    ``document_text`` is all the document says, its file name included.
    """

    kept = KeptReading()
    text = page.markdown or page.raw_text
    mistaken = _places_not_in(" \n".join([subject, *lines]), document_text)
    entries = _calendar_entries(text)
    tables = _page_tables(page)
    said = [set(_words(line)) for line in text.splitlines() if line.strip()]
    printed = _periods(text) if _has_time_axis(text) else None
    written = _spaced(document_text)
    for read in dict.fromkeys(lines):
        line = _without_guessed_forms(read, written)
        if _dates_an_entry(line, entries):
            kept.left_out["dated_by_parser"] += 1
            continue
        if printed is not None and _dates_by_eye(line, printed):
            kept.left_out["dated_by_eye"] += 1
            continue
        placed = _without_places(line, mistaken)
        if placed is None:
            kept.left_out["place_not_in_document"] += 1
            continue
        aligned = _with_file_values(placed, tables)
        if aligned is None:
            kept.left_out["restates_table"] += 1
            continue
        if _said_already(aligned, said):
            kept.left_out["already_said"] += 1
            continue
        kept.corrected += aligned != placed
        kept.lines.append(aligned)
    known = " ".join([text, file_name, *page.sections])
    if not any(name in subject for name in mistaken):
        kept.subject = _new_subject(subject, set(_words(known)))
    return kept


def _words(text: str) -> list[str]:
    """The words of a text that carry meaning: numbers, and words of three letters or more."""

    return [
        word
        for word in _WORD_RE.findall(text.lower())
        if (len(word) >= 3 or any(character.isdigit() for character in word))  # noqa: PLR2004
        and word not in _COMMON_WORDS
    ]


def _said_already(line: str, said: list[set[str]]) -> bool:
    """Whether one line of the page holds nearly all the words of this one.

    Words scattered over the page do not say it: that they belong together is
    what the reading adds.
    """

    words = _words(line)
    return any(
        sum(word in held for word in words) >= _SAID_SHARE * len(words) for held in said if words
    )


def _new_subject(subject: str, known: set[str]) -> str | None:
    """What a page is about, when it names something not known."""

    name = " ".join(subject.split()).strip(" .")
    if "not shown" in name.lower() or all(word in known for word in _words(name)):
        return None
    return name


# --- places -----------------------------------------------------------------


def _places_not_in(reading: str, document_text: str) -> list[str]:
    """The names of countries a reading gives that its document never mentions.

    Readings are in English, and countries are known by their English and their
    own names. A document in a third language may well mention one that is not
    found in it ("Allemagne"), so there no place is called mistaken.
    """

    mistaken = {
        code: names
        for code, names in countries_named(reading).items()
        if not mentions_country(document_text, code)
    }
    if len(mistaken) > _MOST_MISTAKEN_PLACES or (mistaken and not _in_english(document_text)):
        return []
    # The longest first, so that no part of a name is left standing.
    return sorted((name for names in mistaken.values() for name in names), key=len, reverse=True)


def _in_english(text: str) -> bool:
    words = re.findall(r"[^\W\d_]+", text.lower())
    return sum(word in _ENGLISH_WORDS for word in words) >= max(1, _ENGLISH_SHARE * len(words))


def _without_places(line: str, places: list[str]) -> str | None:
    """A line without the places given; None when it says nothing without them.

    A place that only adds where something is ("... in Norway.") is taken out of
    its line. Anywhere else the line is about the place, and goes with it.
    """

    for place in places:
        name = rf"(?<!\w){re.escape(place)}(?!\w)"
        if not re.search(name, line):
            continue
        line = re.sub(
            rf"(?:,|\s+(?:in|for|of|from))\s+(?:the\s+)?{name}(?=\s*(?:[.;:)]|$)|\s+(?!and\b|or\b))",
            "",
            line,
        )
        if re.search(name, line) or len(line) < _SHORTEST_LINE:
            return None
    return line


# --- calendars --------------------------------------------------------------


def _calendar_entries(text: str) -> list[set[str]]:
    """The words of each thing the parser dated from a calendar's columns."""

    entries: list[set[str]] = []
    listing = False
    for line in text.splitlines():
        if line == CALENDAR_HEADING:
            listing = True
        elif listing and line.startswith("- "):
            entries.append(set(_words(line.rpartition(": ")[0])))
        else:
            listing = False
    return [entry for entry in entries if entry]


def _dates_an_entry(line: str, entries: list[set[str]]) -> bool:
    if not entries or not _DATE_RE.search(line):
        return False
    words = set(_words(line))
    return any(len(entry & words) >= _ENTRY_SHARE * len(entry) for entry in entries)


_MONTHS = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")
_MONTH = (
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?"
    r"|sept?(?:ember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\.?"
)
_PART = r"(?:[qh][1-4]|[1-4][qh])"
_YEAR = r"(?:(?:19|20)\d\d|['\u2019]?\d\d)"
_LONG_YEAR = r"(?:19|20)\d\d"
_PERIOD_RE = re.compile(
    rf"(?<![^\W_])(?P<part>{_MONTH}|{_PART})"
    rf"(?:[ ,/-]*(?:\d{{1,2}}(?:st|nd|rd|th)?,? +)?(?:of )?(?P<year>{_YEAR}))?(?![^\W_])"
    rf"|(?<![^\W_])(?P<first_year>{_LONG_YEAR})[ /-]+(?P<then>{_MONTH}|{_PART})(?![^\W_])",
    re.I,
)
_NUMERIC_DATE_RE = re.compile(
    rf"(?<!\d)(?:\d{{1,2}}[./-])?(?P<month>\d{{1,2}})[./ -](?P<year>{_LONG_YEAR})(?!\d)"
    rf"|(?<!\d)(?P<first_year>{_LONG_YEAR})[./-](?P<then>\d{{1,2}})(?!\d)"
)
_AXIS_LABEL_RE = re.compile(rf"(?:{_MONTH}|{_PART}|{_LONG_YEAR})(?:[ '\u2019/-]*\d{{2,4}})?", re.I)
# So many months, quarters or years standing alone head a time axis.
_FEWEST_AXIS_LABELS = 4
# A line with this many values reads a series over time, whose dates are its labels.
_SERIES_VALUES = 3

_Period = tuple[str, str]


def _period(part: str, year: str | None) -> _Period:
    """A month, quarter or half and its year, written one way."""

    name = part.lower().strip(".")
    known = name[:3] if name[:3] in _MONTHS else "".join(sorted(name, reverse=True))
    return known, (year or "").strip("'\u2019")[-2:]


def _periods(text: str) -> set[_Period]:
    """The months, quarters and halves a text prints, each with its year where it has one."""

    found = set()
    for line in re.split(r"[\n|]", text):
        for match in _PERIOD_RE.finditer(line):
            if match["part"]:
                found.add(_period(match["part"], match["year"]))
            else:
                found.add(_period(match["then"], match["first_year"]))
        for match in _NUMERIC_DATE_RE.finditer(line):
            month = int(match["month"] or match["then"])
            if 1 <= month <= len(_MONTHS):
                found.add((_MONTHS[month - 1], (match["year"] or match["first_year"])[-2:]))
    return found


def _has_time_axis(text: str) -> bool:
    """Whether months, quarters or years stand alone on the page, as they head a time axis."""

    labels: list[str] = []
    for cell in re.split(r"[\n|]", text):
        rest = _AXIS_LABEL_RE.sub(" ", cell)
        if cell.strip() and not rest.strip(" ,/-"):
            labels.extend(match.group().lower() for match in _AXIS_LABEL_RE.finditer(cell))
    return len(labels) >= _FEWEST_AXIS_LABELS


def _dates_by_eye(line: str, printed: set[_Period]) -> bool:
    """Whether a line gives a date the page prints nowhere, so read off a marker's place."""

    read = {
        _period(match["part"] or match["then"], match["year"] or match["first_year"])
        for match in _PERIOD_RE.finditer(line)
        # "may" is a verb more often than a month without its year.
        if not (match["part"] and match["part"] == "may" and not match["year"])
    }
    if not read or all(period[1] and period in printed for period in read):
        return False
    values = _NUMBER_RE.findall(_PERIOD_RE.sub(" ", _NOT_VALUES_RE.sub(" ", line)))
    return len(values) < _SERIES_VALUES


# --- abbreviations ------------------------------------------------------------

_SHORT = r"[A-Z][A-Z0-9&/-]{1,7}"
_SHORT_THEN_LONG_RE = re.compile(rf"(?<![^\W_])(?P<short>{_SHORT})s? \((?P<long>[^()\d]{{5,80}})\)")
_LONG_THEN_SHORT_RE = re.compile(
    rf"(?P<before>(?:[^\W\d_][\w'\u2019-]* ){{1,7}}[^\W\d_][\w'\u2019-]*) \((?P<short>{_SHORT})s?\)"
)
# The share of an abbreviation's letters that must open a word of its long form.
_SPELLED_SHARE = 0.6


def _spaced(text: str) -> str:
    """A text as its words alone, so that a phrase is found however it is written."""

    return f" {' '.join(re.findall(r'[^\W_]+', text.lower()))} "


def _without_guessed_forms(line: str, document: str) -> str:
    """A line without the long forms that its document never gives an abbreviation.

    A model spells one out from what it knows, and the guess reads as the page's.
    """

    def short_first(found: re.Match[str]) -> str:
        guessed = _spells(found["long"], found["short"]) and _spaced(found["long"]) not in document
        return found["short"] if guessed else found.group()

    def long_first(found: re.Match[str]) -> str:
        words = found["before"].split(" ")
        # The nearest words that spell it: those before them only lead up to it.
        for first in range(len(words) - 2, max(0, len(words) - len(found["short"]) - 2) - 1, -1):
            form = " ".join(words[first:])
            if _spells(form, found["short"]):
                if _spaced(form) in document:
                    return found.group()
                return " ".join([*words[:first], found["short"]])
        return found.group()

    return _LONG_THEN_SHORT_RE.sub(long_first, _SHORT_THEN_LONG_RE.sub(short_first, line))


def _spells(form: str, short: str) -> bool:
    initials = [word[0] for word in re.findall(r"[^\W_]+", form.lower())]
    letters = re.findall(r"[a-z0-9]", short.lower())
    if len(initials) < 2 or not letters or initials[0] != letters[0]:  # noqa: PLR2004
        return False
    return sum(letter in initials for letter in letters) >= _SPELLED_SHARE * len(letters)


# --- charts and tables --------------------------------------------------------


@dataclass(frozen=True)
class _Values:
    """One column of a table, or one row: its name and its labelled values as printed."""

    name: str
    labels: list[str]
    printed: list[str]

    @property
    def numbers(self) -> list[float | None]:
        return [_printed_number(value) for value in self.printed]


@dataclass(frozen=True)
class _Table:
    is_chart: bool
    # Its title and the names of its columns: what it says its values are of.
    says: str
    columns: list[_Values]
    rows: list[_Values]
    # Names of its rows and columns that hold a number: "Plot 2".
    numbered: frozenset[str]


@dataclass(frozen=True)
class _Match:
    """The stretch of a column or row that a line's values run along."""

    matched: int
    first: int
    last: int


def _page_tables(page: ParsedPage) -> list[_Table]:
    """The page's charts and tables of numbers, as the parser took them from the file.

    One that was itself read from a picture is no measure for another reading.
    """

    tables: list[_Table] = []
    for block in page.blocks:
        if block.metadata.get("source") == "vision":
            continue
        chart: ChartData | None = None
        try:
            if isinstance(block.metadata.get("chart"), dict):
                chart = ChartData.model_validate(block.metadata["chart"])
                data = chart.as_table()
            elif isinstance(block.metadata.get("table"), dict):
                data = TableData.model_validate(block.metadata["table"])
            else:
                continue
        except ValidationError:
            continue
        head, body = data.header(), data.body()
        if chart is not None and any(series.x_values is not None for series in chart.series):
            columns, rows = _scatter_columns(body), []
        else:
            labels = [row[0] for row in body]
            columns = [
                _Values(name, labels, [row[at] for row in body])
                for at, name in enumerate(head)
                if at > 0
            ]
            rows = [_Values(row[0], head[1:], row[1:]) for row in body]
        if any(sum(value is not None for value in column.numbers) > 1 for column in columns):
            says = " ".join([data.caption or "", *head]).lower()
            numbered = _numbered([*head, *(row[0] for row in body)])
            tables.append(_Table(chart is not None, says, columns, rows, numbered))
    return tables


def _scatter_columns(body: list[list[str]]) -> list[_Values]:
    """A scatter chart's points by series: each y under its x."""

    points: dict[str, list[tuple[str, str]]] = {}
    for row in body:
        points.setdefault(row[0], []).append((row[-2], row[-1]))
    return [_Values(name, [x for x, _ in at], [y for _, y in at]) for name, at in points.items()]


def _number(text: str) -> float | None:
    digits = text.replace(",", "").replace(".", "") if _THOUSANDS_RE.fullmatch(text) else text
    try:
        return float(digits.replace(",", "."))
    except ValueError:
        return None


def _printed_number(cell: str) -> float | None:
    """The number a cell prints, which marks may follow ("12 *"); None for other text."""

    found = _NUMBER_RE.match(cell.strip())
    if found is None or any(character.isdigit() for character in cell.strip()[found.end() :]):
        return None
    return _number(found.group())


def _same(one: float | None, other: float | None) -> bool:
    """Whether two printed values are one, where one of them may be rounded to a whole number."""

    if one is None or other is None:
        return False
    rounded = one.is_integer() != other.is_integer()
    return abs(one - other) <= (0.5 if rounded else 0.05) + 1e-6


def _along(said: list[float], values: _Values, *, grouped: bool) -> _Match:
    """The stretch of a column or row that most of a line's values follow in order.

    Either may lack a value the other has. In a column (``grouped``) a row
    without a label parts one group from the next, and no stretch crosses it.
    """

    best = _Match(0, 0, 0)
    numbers = values.numbers
    for first in range(len(numbers)):
        matched = following = 0
        last = first
        for at in range(first, min(len(numbers), first + 2 * len(said) + 2)):
            if grouped and not values.labels[at].strip():
                break
            reach = range(following, min(following + _REACH, len(said)))
            hit = next((index for index in reach if _same(numbers[at], said[index])), None)
            if hit is not None:
                matched, following, last = matched + 1, hit + 1, at
            elif at == first:
                break
        if (matched, first - last) > (best.matched, best.first - best.last):
            best = _Match(matched, first, last)
    return best


def _with_file_values(line: str, tables: list[_Table]) -> str | None:
    """A line held against the page's charts and tables.

    A line that restates none of them, or restates one rightly, stays as it is.
    One the table says as well, name and all, is left out (None). One that
    names values the chart leaves unnamed, and miscounts them, gets the chart's.
    """

    bare = _without_label_numbers(line, tables)
    found = [_number(match.group()) for match in _NUMBER_RE.finditer(bare)]
    said = [value for value in found if value is not None]
    if len(said) < _FEWEST_VALUES:
        return line
    best = _Match(0, 0, 0)
    source: tuple[_Table, _Values, bool] | None = None
    for table in tables:
        for values, is_column in [
            *((column, True) for column in table.columns),
            *((row, False) for row in table.rows),
        ]:
            match = _along(said, values, grouped=is_column)
            needed = min(len(said), match.last - match.first + 1) if is_column else len(said)
            if (
                match.matched >= max(_FEWEST_VALUES, _MATCHED_SHARE * needed)
                and match.matched > best.matched
            ):
                best, source = match, (table, values, is_column)
    if source is None:
        return line
    table, values, is_column = source
    others = sum(not any(_same(number, value) for number in values.numbers) for value in said)
    if others > (0.25 * len(said) if is_column else 0):
        return line
    subject = _said_of(line, bare)
    named = not is_placeholder_series_name(values.name)
    around = f"{table.says} {values.name.lower()}"
    if named and all(word in around for word in _name_words(subject)):
        return None
    if not is_column:
        return None if named and _name_words(values.name) & _name_words(line) else line
    return _with_column_values(line, subject, said, best, table, values)


def _without_label_numbers(line: str, tables: list[_Table]) -> str:
    """A line with the numbers blanked that count, date or rank, or belong to a label.

    A "Plot 2" that heads a row says which value is meant and is not one.
    Blanked rather than removed, so that places in both texts agree.
    """

    bare = _NOT_VALUES_RE.sub(lambda found: " " * len(found.group()), line)
    for label in sorted({label for table in tables for label in table.numbered}, key=len)[::-1]:
        bare = re.sub(
            rf"(?<!\w){re.escape(label)}(?!\w)",
            lambda found: " " * len(found.group()),
            bare,
            flags=re.IGNORECASE,
        )
    return bare


def _numbered(labels: Iterable[str]) -> frozenset[str]:
    """The labels, or levels of them, that hold a number among their words."""

    levels = {level.strip() for label in labels for level in label.split(" / ")}
    return frozenset(
        level
        for level in levels
        if re.search(r"\d", level) and re.search(r"[^\W\d_]{2}", level) and "%" not in level
    )


def _with_column_values(  # noqa: PLR0913 - a line, and the column it runs along.
    line: str, subject: str, said: list[float], match: _Match, table: _Table, column: _Values
) -> str | None:
    """A line that names a column of values: as read when right, else with the file's values."""

    named = not is_placeholder_series_name(column.name)
    called = f" ({column.name} in the chart data)" if column.name.strip() and not named else ""
    # A group between two empty rows is taken whole.
    first, last = match.first, match.last
    while first > 0 and column.labels[first - 1].strip():
        first -= 1
    while last < len(column.labels) - 1 and column.labels[last + 1].strip():
        last += 1
    labels = [" ".join(label.split()) for label in column.labels[first : last + 1]]
    numbers = column.numbers[first : last + 1]
    exact = len(said) == len(numbers) and all(
        _same(number, value) for number, value in zip(numbers, said, strict=True)
    )
    finer = match.matched == len(said) and _decimals(said) > _decimals(numbers)
    if exact or finer:
        # Its own words name the points better than the chart's labels may.
        return f"{line.removesuffix('.')}{called}." if called else line
    unique = len(set(labels)) == len(labels)
    clear = (
        table.is_chart
        and unique
        # Not a whole table's worth for a few values.
        and len(labels) <= 1.5 * match.matched + 1
        # Labels that are values themselves do not say what a value is of.
        and (
            all(label.isdigit() for label in labels)
            or all(_printed_number(label) is None for label in labels)
        )
    )
    if clear and _name_words(subject) and match.matched >= len(said) - 1:
        values = "; ".join(
            f"{label}: {value}"
            for label, value in zip(labels, column.printed[first : last + 1], strict=True)
            if value.strip()
        )
        return f"{subject}{called} - {values}."
    # Labels that repeat cannot be told apart in a sentence; the table has them.
    return None if named and not unique and match.matched < len(said) else line


def _decimals(values: Sequence[float | None]) -> int:
    return sum(value is not None and not value.is_integer() for value in values)


def _said_of(line: str, bare: str) -> str:
    """What a line says its values are of: its words up to the verb before the first value."""

    first = _NUMBER_RE.search(bare)
    head = line[: first.start()] if first is not None else line
    verbs = [verb.start() for verb in _VERB_RE.finditer(head) if verb.start() > 0]
    return (head[: verbs[-1]] if verbs else head).strip(" ,:;-(")


def _name_words(text: str) -> set[str]:
    return {word for word in re.findall(r"[^\W\d_]{3,}", text.lower()) if word not in _CHART_WORDS}
