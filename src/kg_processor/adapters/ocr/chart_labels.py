# SPDX-License-Identifier: Apache-2.0
"""Name a chart's categories and series from what a slide writes around it.

Charting add-ins, and authors who lay out a slide by hand, often leave a
chart's part without names and set them beside it as text boxes: the months
under a line, the brands left of the bars, a legend of coloured squares, the
name at the end of each line. The chart's data then reads "1, 2, 3" and
"Series 1", and a reader has to guess which value is of which month.

Where such a label stands says what it names, but only where all of them fit
together: the labels stand in one row or column, at the places of the
categories, no two at one; a legend's square has the series' own colour; the
names at the lines' ends are as many as the lines. Anything less names nothing.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import date
from itertools import pairwise

from kg_processor.adapters.ocr.office_charts import PlotArea
from kg_processor.domain.tables import ChartData, ChartSeries, is_placeholder_series_name

Box = tuple[float, float, float, float]

_MAX_LABEL_CHARACTERS = 60
# How far from its category's place a label may stand, as a share of a category's width.
_MAX_OFF_PLACE = 0.3
# Labels on fewer categories than this, or on fewer than half of them, name
# them only when they stand at even steps.
_MIN_LABELS = 3
# One name tells nothing apart.
_SEVERAL = 2
_NUMBER_RE = re.compile(r"[-+(]?[\d.,\s]+\s?(?:%|[kKmM]n?)?\)?")
_LETTER_RE = re.compile(r"[^\W\d_]")
_MONTHS = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")
_MONTH_RE = re.compile(
    rf"({'|'.join(_MONTHS)})[a-z]*[\s.,/'\N{{RIGHT SINGLE QUOTATION MARK}}-]*((?:19|20)?\d\d)",
    re.IGNORECASE,
)
_SHORT_MONTH_RE = re.compile(r"(0?[1-9]|1[0-2])/(\d\d)")
_CENTURY = 2000
_SHORT_YEAR = len("31")
_YEAR = 12
_LINES = frozenset({"line", "scatter", "line+scatter"})
# A legend beside one of these names its slices, not its series.
_ROUND = frozenset({"pie", "doughnut"})
_DAYS_IN_MONTH = 31


@dataclass(frozen=True, eq=False)
class Label:
    """A short text on the slide and where it stands."""

    box: Box
    text: str

    @property
    def height(self) -> float:
        """How tall the label's box is."""

        return self.box[3] - self.box[1]


@dataclass(frozen=True)
class Swatch:
    """A shape without text and its colour: perhaps a legend's square.

    ``line`` says that it shows a line, as a dot or a stroke does.
    """

    box: Box
    colours: tuple[str, ...]
    line: bool = False


@dataclass
class PlacedChart:
    """A chart, where it stands on its slide, and how it draws its series."""

    data: ChartData
    box: Box
    plot: PlotArea | None = None
    # Each series' colour, and whether it is drawn as a line.
    colours: list[tuple[tuple[str, ...], bool]] = field(default_factory=list)

    def plotted(self) -> Box:
        """Where the plot is drawn, or the whole chart where its layout does not say."""

        left, top, right, bottom = self.box
        if self.plot is None:
            return self.box
        width, height = right - left, bottom - top
        return (
            left + width * self.plot.left,
            top + height * self.plot.top,
            left + width * (self.plot.left + self.plot.width),
            top + height * (self.plot.top + self.plot.height),
        )


def name_chart(
    chart: PlacedChart,
    labels: Sequence[Label],
    swatches: Sequence[Swatch],
    others: Sequence[Box] = (),
) -> list[Label]:
    """Name what a chart leaves unnamed; returns the labels of its axis, now in its data.

    ``others`` are the slide's other charts: a legend standing on one is its own.
    """

    near = [label for label in labels if 0 < len(label.text) <= _MAX_LABEL_CHARACTERS]
    own = [
        swatch
        for swatch in swatches
        if _stands_on(swatch.box, chart.box)
        or not any(_stands_on(swatch.box, other) for other in others)
    ]
    _name_series(chart, near, own)
    if "scatter" in chart.data.chart_type:
        return _date_points(chart, near)
    return _name_categories(chart, near)


def _name_categories(chart: PlacedChart, labels: Sequence[Label]) -> list[Label]:
    data = chart.data
    kinds = set(data.chart_type.split("+"))
    count = max((len(series.values) for series in data.series), default=0)
    if any(name.strip() for name in data.categories) or count < _SEVERAL:
        return []
    if not kinds <= {"column", "line", "area"} and kinds != {"bar"}:
        return []
    across = kinds != {"bar"}
    left, top, right, bottom = chart.plotted()
    if across:
        start, length = left, right - left
        rows = _in_line(_below(chart, labels, count), _middle)
        rows.sort(key=lambda row: row[0].box[1])
    else:
        start, length = top, bottom - top
        reach = chart.box[0] - (chart.box[2] - chart.box[0]) / 2
        # Right-aligned names end at one place, left-aligned ones start at one.
        beside = [
            label
            for label in labels
            if reach <= label.box[2] <= left + label.height / 2
            and top <= (label.box[1] + label.box[3]) / 2 <= bottom
        ]
        rows = [
            *_in_line(beside, lambda label: label.box[2]),
            *_in_line(beside, lambda label: label.box[0]),
        ]
        rows.sort(key=lambda row: -max(label.box[2] for label in row))
    fitting = [
        (row, names)
        for row in rows
        if (names := _placed(row, chart.plot, count, start, length, across=across))
    ]
    # Values written under the bars are numbers; names, where there are any, are not.
    fitting.sort(key=lambda found: all(_NUMBER_RE.fullmatch(label.text) for label in found[0]))
    if not fitting:
        return []
    row, names = fitting[0]
    data.categories = names
    return row


def _below(chart: PlacedChart, labels: Sequence[Label], count: int) -> list[Label]:
    """The labels under a chart's plot, not those of a chart beside it."""

    left, _top, right, bottom = chart.plotted()
    aside = _MAX_OFF_PLACE * (right - left) / max(count - 1, 1)
    return [
        label
        for label in labels
        if bottom - label.height / 2 <= label.box[1] <= chart.box[3] + 2 * label.height
        and left - aside <= (label.box[0] + label.box[2]) / 2 <= right + aside
    ]


def _middle(label: Label) -> float:
    return (label.box[1] + label.box[3]) / 2


def _placed(  # noqa: PLR0913 - one axis: its labels, plot, and where it runs.
    row: list[Label],
    plot: PlotArea | None,
    count: int,
    start: float,
    length: float,
    *,
    across: bool,
) -> list[str] | None:
    """The categories' names in order when every label of a row stands at one's place."""

    first, last = (0, 2) if across else (1, 3)
    row = sorted(row, key=lambda label: label.box[first] + label.box[last])
    centres = [(label.box[first] + label.box[last]) / 2 for label in row]
    if len(row) > count or len(row) < _SEVERAL or length <= 0:
        return None
    if plot is None:
        # Nothing says where the plot runs: only a name for each, evenly set.
        step = (centres[-1] - centres[0]) / (len(row) - 1)
        even = step > 0 and all(
            abs(centre - centres[0] - at * step) <= _MAX_OFF_PLACE * step
            for at, centre in enumerate(centres)
        )
        return [label.text for label in row] if len(row) == count and even else None
    between = plot.between or count == 1
    step = length / count if between else length / (count - 1)
    offset = start + step / 2 if between else start
    places = [round((centre - offset) / step) for centre in centres]
    if len(set(places)) < len(places) or places[0] < 0 or places[-1] >= count:
        return None
    if any(
        abs(centre - offset - place * step) > _MAX_OFF_PLACE * step
        for centre, place in zip(centres, places, strict=True)
    ):
        return None
    strides = {later - earlier for earlier, later in pairwise(places)}
    if len(row) < count and (len(row) < _MIN_LABELS or len(strides) > 1) and len(row) * 2 < count:
        return None
    if across and plot.reversed:
        places = [count - 1 - place for place in places]
    names = [""] * count
    for label, place in zip(row, places, strict=True):
        names[place] = label.text
    return _months_between(names)


def _months_between(names: list[str]) -> list[str]:
    """Fill the months an axis leaves out for room: "Mar 24", then "May 24"."""

    known = [(at, month) for at, name in enumerate(names) if (month := month_of(name)) is not None]
    if len(known) < _SEVERAL or len(known) < sum(bool(name) for name in names):
        return names
    if any(later[1] - earlier[1] != later[0] - earlier[0] for earlier, later in pairwise(known)):
        return names
    at, month = known[0]
    return [name or _month_name(month + place - at) for place, name in enumerate(names)]


def _months_of(labels: Sequence[Label]) -> dict[int, int]:
    """The month each label names, by the label's place in the list.

    "06/25" is June 2025 only among labels that run on into another year, a
    month or so apart: "05/04", "05/11" are two days of one May.
    """

    named = {at: month for at, label in enumerate(labels) if (month := month_of(label.text))}
    if named:
        return named
    short = {
        at: (_CENTURY + int(found.group(2))) * _YEAR + int(found.group(1)) - 1
        for at, label in enumerate(labels)
        if (found := _SHORT_MONTH_RE.fullmatch(label.text.strip()))
    }
    months = sorted(short.values())
    apart = [later - earlier for earlier, later in pairwise(months)]
    if not apart or max(apart) >= _YEAR or months[0] // _YEAR == months[-1] // _YEAR:
        return {}
    return short


def month_of(text: str) -> int | None:
    """The month a label names, counted from year 0; None when it names none."""

    found = _MONTH_RE.fullmatch(text.strip())
    if found is None:
        return None
    year = int(found.group(2))
    year += _CENTURY if len(found.group(2)) == _SHORT_YEAR else 0
    return year * _YEAR + _MONTHS.index(found.group(1).lower())


def _month_name(month: int) -> str:
    return f"{_MONTHS[month % _YEAR].capitalize()} {month // _YEAR}"


def _date_points(  # noqa: PLR0911 - each step may find that the axis names no months.
    chart: PlacedChart, labels: Sequence[Label]
) -> list[Label]:
    """Name the points of a scatter by month, where its axis is written in months.

    The points stand at numbers whose unit only the labels tell. The labels
    say which month each place under the plot is; a point's place, which the
    axis' range gives, is then a month, and each series' points one apiece.
    """

    span = chart.plot.x_range if chart.plot is not None else None
    if span is None or span[1] <= span[0] or any(s.point_labels for s in chart.data.series):
        return []
    left, _top, right, _bottom = chart.plotted()
    lines = _in_line(_below(chart, labels, 2), _middle)
    longest: list[Label] = max(lines, key=lambda line: len(_months_of(line)), default=[])
    months_under = _months_of(longest)
    row = sorted((longest[at] for at in months_under), key=lambda label: label.box[0])
    if len(row) < _MIN_LABELS or right <= left:
        return []
    under = {id(longest[at]): month for at, month in months_under.items()}
    days = [_first_day(under[id(label)]) for label in row]
    centres = [(label.box[0] + label.box[2]) / 2 for label in row]
    if days[-1] <= days[0]:
        return []
    per_day = (centres[-1] - centres[0]) / (days[-1] - days[0])
    month_wide = per_day * _DAYS_IN_MONTH
    if per_day <= 0 or any(
        abs(centres[0] + (day - days[0]) * per_day - centre) > _MAX_OFF_PLACE * month_wide
        for day, centre in zip(days, centres, strict=True)
    ):
        return []
    names: list[list[str]] = []
    for series in chart.data.series:
        months: list[str] = []
        for x in series.x_values or []:
            if x is None:
                months.append("")
                continue
            at = left + (x - span[0]) / (span[1] - span[0]) * (right - left)
            day = date.fromordinal(round(days[0] + (at - centres[0]) / per_day + 1))
            # A month's point stands at its first day; one well into it is a date of its own.
            nearest = day.year * _YEAR + day.month - 1 + (day.day > _DAYS_IN_MONTH / 2)
            if abs(_first_day(nearest) - day.toordinal() + 1) > _MAX_OFF_PLACE * _DAYS_IN_MONTH:
                return []
            months.append(_month_name(nearest))
        if len(set(months)) < len(months):
            return []
        names.append(months)
    for series, months in zip(chart.data.series, names, strict=True):
        series.point_labels = months
    return row


def _first_day(month: int) -> int:
    return date(month // _YEAR, month % _YEAR + 1, 1).toordinal()


def _name_series(chart: PlacedChart, labels: Sequence[Label], swatches: Sequence[Swatch]) -> None:
    series = chart.data.series
    unnamed = [at for at, one in enumerate(series) if is_placeholder_series_name(one.name)]
    if not unnamed or not _ROUND.isdisjoint(chart.data.chart_type.split("+")):
        return
    names = _from_legend(chart, labels, swatches)
    if any(at not in names for at in unnamed) and len(unnamed) == len(series):
        names = _from_line_ends(chart, labels) or names
    for at in unnamed:
        if at in names:
            series[at].name = names[at]


def _from_legend(
    chart: PlacedChart, labels: Sequence[Label], swatches: Sequence[Swatch]
) -> dict[int, str]:
    """Each series' name from the text right of a shape in its colour.

    A line over bars of its own colour is told from them by the legend's mark.
    """

    legend = {
        label.text
        for swatch in swatches
        for label in labels
        if _LETTER_RE.search(label.text) and _right_of(label, swatch)
    }
    if len(chart.colours) == 1 and len(legend) > 1:
        # Several names for one series tell its bars apart.
        return {}
    names: dict[int, str] = {}
    plain = [colours for colours, _line in chart.colours]
    for at, (colours, line) in enumerate(chart.colours):
        alone = plain.count(colours) == 1
        if not colours or (not alone and chart.colours.count((colours, line)) > 1):
            continue
        named = [
            (_gap(swatch.box, chart.box), label.text)
            for swatch in swatches
            if swatch.colours == colours and (alone or swatch.line == line)
            for label in labels
            if _LETTER_RE.search(label.text) and _right_of(label, swatch)
        ]
        if named and len({text for gap, text in named if gap == min(named)[0]}) == 1:
            names[at] = min(named)[1]
    return names if len(set(names.values())) == len(names) else {}


def _right_of(label: Label, swatch: Swatch) -> bool:
    left, top, right, bottom = swatch.box
    middle = (label.box[1] + label.box[3]) / 2
    return (
        bottom - top <= 2 * label.height
        and -label.height / 2 <= label.box[0] - right <= 2 * label.height
        and abs((top + bottom) / 2 - middle) <= label.height / 2
        and right - left <= 8 * label.height
    )


def _stands_on(one: Box, other: Box) -> bool:
    """Whether a box's centre lies on another box."""

    x, y = (one[0] + one[2]) / 2, (one[1] + one[3]) / 2
    return other[0] <= x <= other[2] and other[1] <= y <= other[3]


def _gap(one: Box, other: Box) -> float:
    """How far apart two boxes stand; 0 when they touch or overlap."""

    across = max(one[0] - other[2], other[0] - one[2], 0.0)
    down = max(one[1] - other[3], other[1] - one[3], 0.0)
    return across + down


def _from_line_ends(chart: PlacedChart, labels: Sequence[Label]) -> dict[int, str]:
    """Each line's name from the column of names right of the plot, from the top line down."""

    series = chart.data.series
    if chart.plot is None or chart.data.chart_type not in _LINES or len(series) < _SEVERAL:
        return {}
    ends = [_last_value(one) for one in series]
    known = [end for end in ends if end is not None]
    if len(known) < len(series) or len(set(known)) < len(known):
        return {}
    _left, top, right, bottom = chart.plotted()
    beside = [
        label
        for label in labels
        if _LETTER_RE.search(label.text)
        and right <= label.box[0] <= chart.box[2] + (chart.box[2] - chart.box[0]) / 4
        and top - label.height <= (label.box[1] + label.box[3]) / 2 <= bottom + label.height
    ]
    columns = [
        column
        for column in _in_line(beside, lambda label: label.box[0])
        if len(column) == len(series)
    ]
    if len(columns) != 1:
        return {}
    names = [label.text for label in sorted(columns[0], key=lambda label: label.box[1])]
    order = sorted(range(len(series)), key=lambda at: -known[at])
    return dict(zip(order, names, strict=True)) if len(set(names)) == len(names) else {}


def _last_value(series: ChartSeries) -> float | None:
    points = [
        (x if x is not None else at, value)
        for at, (x, value) in enumerate(
            zip(series.x_values or [None] * len(series.values), series.values, strict=False)
        )
        if value is not None
    ]
    return max(points)[1] if points else None


def _in_line(labels: Sequence[Label], place: Callable[[Label], float]) -> list[list[Label]]:
    """Labels grouped by a place they share, give or take half a label's height."""

    lines: list[list[Label]] = []
    for label in sorted(labels, key=place):
        if lines and place(label) - place(lines[-1][0]) <= label.height / 2:
            lines[-1].append(label)
        else:
            lines.append([label])
    return lines
