# SPDX-License-Identifier: Apache-2.0
"""The dates that marks laid over a calendar table stand at.

A slide's timeline is often a table whose columns are months, quarters or
years, with milestones drawn over it: a small shape or picture in a column and
its words beside it, or a bar with its words inside. Read as text, the table is
an empty grid and the milestones are words without a date, though the date is
what the slide says. Where each mark stands is in the file, so its columns give
its dates.

A wrong date is worse than none, so only what can be read one way is dated: a
bar drawn as one, and a mark with words of its own beside it. A box around a
few words is as wide as its words, a callout points elsewhere, words between
two marks may be either's, and words that give a date need no other.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise
from statistics import median

Box = tuple[float, float, float, float]

_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
_LETTERS = "JFMAMJJASOND"
_MONTH_NAME = re.compile(
    r"(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?(?:[\s'’-]*((?:20)?\d\d))?", re.I
)
_QUARTER = re.compile(r"(?:q([1-4])|([1-4])q)(?:[\s'’/-]*((?:20)?\d\d))?", re.I)
_YEAR = re.compile(r"(?:FY\s?)?(20\d\d)", re.I)
# Fewer dated columns than this is a table that names a few periods, not a calendar.
_MIN_PERIODS = 4
_HEADER_ROWS = 4
# A mark is a small shape: wider than this many columns it is a bar or a panel.
_MARK_COLUMNS = 1.6
_MARK_CHARACTERS = 3
_MARK_HEIGHTS = 1.5
# A longer text laid over a calendar is a comment on it, not a bar's name.
_BAR_CHARACTERS = 160
# A box is a bar when it is this much longer than high; an arrow always is one.
_BAR_ASPECT = 4.0
_MIN_BAR_COLUMNS = 0.5
# How far, in columns, a mark's words may stand from it, and how much nearer
# one side's words must be than the other's to be the mark's alone.
_LABEL_COLUMNS = 1.0
_CLEARLY_NEARER = 0.5
# A line from a start to an end mark is longer than its words.
_FAR_END_COLUMNS = 3.0
# Words are a drawn box's when this much of them lies on it; one many times
# their height is a panel behind the calendar.
_LAID_ON = 0.15
_PANEL_HEIGHTS = 4.0
_OWN_DATE = re.compile(
    r"\b(?:(?:19|20)\d\d|20xx|[QH][1-4]|[1-4][QH]"
    r"|(?:jan|feb|mar|apr|may|june?|july?|aug|sept?|oct|nov|dec)[a-z]*\.?[\s'’-]*\d{1,4}(?:st|nd|rd|th)?)\b",
    re.I,
)
_LEGEND = re.compile(r"\s*(?:legend|key)\s*:?\s*(?:\n|$)", re.I)


@dataclass(frozen=True)
class CalendarShape:
    """A shape on the slide: where it is, what it says, and how it is drawn."""

    box: Box
    text: str = ""
    filled: bool = False
    picture: bool = False
    # An arrow or pentagon, which runs from one date to another however short.
    arrow: bool = False
    # A callout's box stands beside what it is about.
    callout: bool = False


@dataclass(frozen=True)
class _Calendar:
    columns: list[float]
    # Each dated column's period, by the column's index.
    periods: dict[int, str]
    top: float
    bottom: float
    width: float


def calendar_lines(
    columns: Sequence[float],
    rows: Sequence[float],
    cells: Sequence[Sequence[str]],
    shapes: Sequence[CalendarShape],
) -> list[str]:
    """What stands on a calendar table and when, one line each, top to bottom.

    ``columns`` and ``rows`` are the table's edges and ``cells`` its text, a
    merged cell's in every column it spans. Without a calendar, or with nothing
    on it, there are no lines.
    """

    calendar = _calendar(columns, rows, cells)
    if calendar is None:
        return []
    legends = [shape.box for shape in shapes if _LEGEND.match(shape.text)]
    legends += _listed(calendar, shapes)
    inside = [
        shape
        for shape in shapes
        if _on(calendar, shape) and not any(_same_line(shape.box, box) for box in legends)
    ]
    if calendar.bottom <= calendar.top:
        inside = _above_the_key(inside)
    lines: list[tuple[Box, str]] = []
    bars = [shape for shape in inside if _is_bar(calendar, shape)]
    for bar in bars:
        if not _OWN_DATE.search(bar.text):
            lines.append((bar.box, f"{_words(bar)}: bar {_span(calendar, bar.box)}"))
    marks = [shape for shape in inside if _is_mark(calendar, shape)]
    drawn = [shape.box for shape in shapes if shape.filled and shape not in marks]
    words = [
        shape
        for shape in inside
        if not (shape.filled or shape.picture or shape.callout)
        and len(shape.text.strip()) > _MARK_CHARACTERS
        and not any(_names_box(shape.box, box) for box in drawn)
    ]
    for mark in marks:
        # A mark with a number in it is one of a series named elsewhere.
        # One with words right above or below it is most likely theirs.
        if (
            mark.text.strip()
            or any(_stacked(mark.box, shape.box) for shape in words)
            or any(_within(mark.box, bar.box) for bar in bars)
        ):
            continue
        named = _named(calendar, mark, words, marks)
        if named:
            lines.append((mark.box, f"{named}: mark at {_at(calendar, mark.box)}"))
    # Not the row each stands in: rows grow with their text when a slide is
    # drawn, and the heights in the file are not always the ones shown.
    ordered = sorted(lines, key=lambda each: (each[0][1], each[0][0], each[1]))
    return list(dict.fromkeys(line for _, line in ordered))


def _calendar(
    columns: Sequence[float], rows: Sequence[float], cells: Sequence[Sequence[str]]
) -> _Calendar | None:
    """The table as a calendar, when one of its first rows names periods in order."""

    years: dict[int, str] = {}
    best: dict[int, str] = {}
    header = 0
    for index, row in enumerate(cells[:_HEADER_ROWS]):
        texts = [cell.strip() for cell in row[: len(columns) - 1]]
        found = {at: match[1] for at, text in enumerate(texts) if (match := _YEAR.fullmatch(text))}
        periods = _months(texts, years) or _quarters(texts, years)
        if periods:
            best, header = periods, index
        elif len(found) >= _MIN_PERIODS and not best:
            years, header = found, index
    if not best and len(set(years.values())) >= _MIN_PERIODS:
        best = years
    if len(best) < _MIN_PERIODS or header + 1 >= len(rows):
        return None
    # A heading in the same row that is no period this knows ("Jul-Aug", a month in
    # another language) still names its column: left out, a bar would end before it.
    named = [cell.strip() for cell in cells[header][: len(columns) - 1]]
    first, last = min(best), max(best)
    # "..." between two years leaves out some: a place on such a scale is no date.
    if any(cell and not any(map(str.isalnum, cell)) for cell in named[first : last + 1]):
        return None
    while first > 0 and named[first - 1] and years.get(first - 1):
        first -= 1
    while last + 1 < len(named) and named[last + 1]:
        last += 1
    for at in range(first, last + 1):
        if at not in best and named[at]:
            best[at] = _dated(named[at], None, years.get(at))
    width = median(columns[at + 1] - columns[at] for at in best)
    return _Calendar(list(columns), best, rows[header + 1], rows[-1], width) if width > 0 else None


def _months(texts: Sequence[str], years: dict[int, str]) -> dict[int, str]:
    named = {at: match for at, text in enumerate(texts) if (match := _MONTH_NAME.fullmatch(text))}
    if len(named) >= _MIN_PERIODS:
        return {
            at: _dated(match[1].capitalize(), match[2], years.get(at))
            for at, match in named.items()
        }
    letters = [at for at, text in enumerate(texts) if len(text) == 1 and text.upper() in _LETTERS]
    if len(letters) < _MIN_PERIODS:
        return {}
    row = [texts[at].upper() for at in letters]
    starts = [
        start
        for start in range(12)
        if all(letter == _LETTERS[(start + at) % 12] for at, letter in enumerate(row))
    ]
    # J, F, M can only be one stretch of the year; M, A, M, J too, but J alone cannot say.
    if len(starts) != 1:
        return {}
    return {
        at: _dated(_MONTHS[(starts[0] + index) % 12], None, years.get(at))
        for index, at in enumerate(letters)
    }


def _quarters(texts: Sequence[str], years: dict[int, str]) -> dict[int, str]:
    named = {at: match for at, text in enumerate(texts) if (match := _QUARTER.fullmatch(text))}
    if len(named) < _MIN_PERIODS:
        return {}
    return {
        at: _dated(f"Q{match[1] or match[2]}", match[3], years.get(at))
        for at, match in named.items()
    }


def _dated(period: str, own: str | None, above: str | None) -> str:
    year = f"20{own}" if own and len(own) == 2 else own or above  # noqa: PLR2004
    return f"{period} {year}" if year else period


def _on(calendar: _Calendar, shape: CalendarShape) -> bool:
    """Whether a shape stands below the headings, over the dated columns."""

    left, top, right, bottom = shape.box
    first, last = min(calendar.periods), max(calendar.periods)
    middle = (top + bottom) / 2
    # A calendar drawn as headings only has its marks below the table.
    floor = calendar.bottom if calendar.bottom > calendar.top else float("inf")
    return (
        calendar.top <= middle <= floor
        and (left + right) / 2 >= calendar.columns[first]
        and left >= calendar.columns[first] - calendar.width / 4
        # What reaches past the last column is beside the calendar, not on it.
        and right <= calendar.columns[last + 1] + calendar.width / 4
    )


def _is_bar(calendar: _Calendar, shape: CalendarShape) -> bool:
    width, height = shape.box[2] - shape.box[0], shape.box[3] - shape.box[1]
    return (
        shape.filled
        and not shape.callout
        and len(shape.text.strip()) <= _BAR_CHARACTERS
        and sum(map(str.isalpha, shape.text)) >= _MARK_CHARACTERS
        and width >= calendar.width * _MIN_BAR_COLUMNS
        and (shape.arrow or width >= height * _BAR_ASPECT)
    )


def _is_mark(calendar: _Calendar, shape: CalendarShape) -> bool:
    width, height = shape.box[2] - shape.box[0], shape.box[3] - shape.box[1]
    # Neither a line down the calendar nor a rule across it is a mark on one date.
    small = 0 < width <= calendar.width * _MARK_COLUMNS and width / 3 <= height <= width * 3
    drawn = shape.picture or shape.filled
    return small and drawn and len(shape.text.strip()) <= _MARK_CHARACTERS


def _named(
    calendar: _Calendar,
    mark: CalendarShape,
    words: Sequence[CalendarShape],
    marks: Sequence[CalendarShape],
) -> str:
    """The words that are this mark's, or both sides' where neither is nearer.

    They stand on its line, within a column of it, with no other mark between.
    Words with a mark at either end say what runs from one to the other, not
    what happens at one of them.
    """

    reach, far = calendar.width * _LABEL_COLUMNS, calendar.width * _FAR_END_COLUMNS
    line = [other.box for other in marks if other is not mark]
    sides: dict[bool, tuple[float, str]] = {}
    for shape in words:
        if not _same_line(mark.box, shape.box) or any(_stacked(box, shape.box) for box in line):
            continue
        # A picture much higher than the words is shown for itself.
        if mark.box[3] - mark.box[1] > (shape.box[3] - shape.box[1]) * _MARK_HEIGHTS:
            continue
        after = _middle(shape.box) > _middle(mark.box)
        gap = _gap(mark.box, shape.box)
        others = [box for box in line if _same_line(box, shape.box)]
        between = any(
            _middle(box) > _middle(mark.box) if after else _middle(box) < _middle(mark.box)
            for box in others
            if (_middle(box) < _middle(shape.box)) == after and _gap(box, shape.box) <= gap
        )
        far_end = any(
            (_middle(box) > _middle(shape.box)) == after and _gap(box, shape.box) <= far
            for box in others
        )
        if gap > reach or between or far_end:
            continue
        found = (gap, _words(shape))
        sides[after] = min(sides.get(after, found), found)
    if not sides:
        return ""
    before, behind = sides.get(False), sides.get(True)
    if (
        before is None
        or behind is None
        or abs(before[0] - behind[0]) > calendar.width * _CLEARLY_NEARER
    ):
        nearest = min(sides.values())[1]
        return "" if _OWN_DATE.search(nearest) else nearest
    return f'between "{before[1]}" and "{behind[1]}"'


def _middle(box: Box) -> float:
    return (box[0] + box[2]) / 2


def _gap(first: Box, second: Box) -> float:
    return max(0.0, second[0] - first[2], first[0] - second[2])


def _same_line(mark: Box, words: Box) -> bool:
    return words[1] <= (mark[1] + mark[3]) / 2 <= words[3]


def _above_the_key(shapes: list[CalendarShape]) -> list[CalendarShape]:
    """What a calendar of headings alone holds, without its lowest line of several names.

    Nothing marks where such a calendar ends, and what stands side by side at
    the foot of the slide is as a rule the key to its colours.
    """

    said = [shape for shape in shapes if len(shape.text.strip()) > _MARK_CHARACTERS]
    if not said:
        return shapes
    lowest = max(said, key=lambda shape: shape.box[1] + shape.box[3])
    line = {_words(shape) for shape in said if _same_line(lowest.box, shape.box)}
    if len(line) == 1:
        return shapes
    return [shape for shape in shapes if not _same_line(shape.box, lowest.box)]


def _listed(calendar: _Calendar, shapes: Sequence[CalendarShape]) -> list[Box]:
    """The words of a legend without a title: marks one under another, words lined up beside."""

    near = calendar.width / 10
    pairs = [
        (mark.box, words.box)
        for mark in shapes
        if _is_mark(calendar, mark)
        for words in shapes
        if len(words.text.strip()) > _MARK_CHARACTERS
        and not words.filled
        and _same_line(mark.box, words.box)
        and 0 <= words.box[0] - mark.box[2] + near <= calendar.width
    ]
    return [
        words
        for mark, words in pairs
        if any(
            other is not mark
            and other[1] != mark[1]
            and abs(_middle(other) - _middle(mark)) <= near
            and abs(beside[0] - words[0]) <= near
            for other, beside in pairs
        )
    ]


def _stacked(mark: Box, words: Box) -> bool:
    """Whether words stand right above or below a mark rather than beside it."""

    height = mark[3] - mark[1]
    apart = max(words[1] - mark[3], mark[1] - words[3])
    return words[0] <= _middle(mark) <= words[2] and -height / 2 <= apart <= height


def _names_box(words: Box, box: Box) -> bool:
    """Whether words are laid on a drawn box, whose they then are, rather than on a panel."""

    across = min(words[2], box[2]) - max(words[0], box[0])
    down = min(words[3], box[3]) - max(words[1], box[1])
    if across <= 0 or down <= 0:
        return False
    tall = box[3] - box[1] > (words[3] - words[1]) * _PANEL_HEIGHTS
    return not tall and across * down >= _LAID_ON * (words[2] - words[0]) * (words[3] - words[1])


def _within(mark: Box, bar: Box) -> bool:
    return bar[0] <= mark[0] and mark[2] <= bar[2] and _same_line(mark, bar)


def _words(shape: CalendarShape) -> str:
    return " ".join(shape.text.split())


def _column(calendar: _Calendar, at: float) -> int:
    """The dated column a position is in, or the nearest one."""

    for column, (low, high) in enumerate(pairwise(calendar.columns)):
        if low <= at < high and column in calendar.periods:
            return column
    return min(
        calendar.periods,
        key=lambda column: abs((calendar.columns[column] + calendar.columns[column + 1]) / 2 - at),
    )


def _at(calendar: _Calendar, box: Box) -> str:
    return calendar.periods[_column(calendar, (box[0] + box[2]) / 2)]


def _span(calendar: _Calendar, box: Box) -> str:
    # A bar drawn a little past a column's edge does not reach into the next one.
    slack = min(calendar.width * 0.25, (box[2] - box[0]) / 2)
    first = calendar.periods[_column(calendar, box[0] + slack)]
    last = calendar.periods[_column(calendar, box[2] - slack)]
    if first == last:
        return f"at {first}"
    end = calendar.columns[max(calendar.periods) + 1]
    # Drawn up to the calendar's edge, a bar may well go on after it.
    return f"from {first} to {last}{' (the end of the calendar)' if box[2] >= end - slack else ''}"
