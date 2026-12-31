# SPDX-License-Identifier: Apache-2.0
"""Read the data a DrawingML chart plots from the values its file caches.

PowerPoint, Word and Excel store a chart in the same part, a ``c:chartSpace``
document, and every series keeps a copy of what it plots (``c:strCache`` for
labels, ``c:numCache`` for numbers) beside the reference into the workbook
that produced it. The cached copy is exactly what the file displays, so one
reader recovers a chart's numbers for all three formats without opening the
embedded workbook or looking at a picture of the chart.

Elements are matched by local name, so the transitional and strict OOXML
namespaces read alike.
"""

from __future__ import annotations

import colorsys
import math
import re
from dataclasses import dataclass
from datetime import date, timedelta
from xml.etree.ElementTree import Element

from defusedxml import ElementTree

from kg_processor.domain.tables import ChartData, ChartSeries, format_value

# The kinds of plot a plot area can hold, by element name, and what each is
# called in ``ChartData.chart_type``. A bar chart is a "bar" or a "column"
# according to its ``c:barDir``.
_PLOT_TYPES = {
    "barChart": "bar",
    "bar3DChart": "bar",
    "lineChart": "line",
    "line3DChart": "line",
    "pieChart": "pie",
    "pie3DChart": "pie",
    "ofPieChart": "pie",
    "doughnutChart": "doughnut",
    "areaChart": "area",
    "area3DChart": "area",
    "radarChart": "radar",
    "scatterChart": "scatter",
    "bubbleChart": "bubble",
    "stockChart": "stock",
    "surfaceChart": "surface",
    "surface3DChart": "surface",
}
# Plots whose series state an x value per point rather than a category.
_XY_PLOTS = frozenset({"scatterChart", "bubbleChart"})
_CATEGORY_AXES = frozenset({"catAx", "dateAx"})
# Axis positions that run along the bottom or top of the plot: on a chart
# with two value axes (scatter, bubble) the horizontal one carries x.
_HORIZONTAL_AXIS_POSITIONS = frozenset({"b", "t"})
# Levels of a multi-level category axis read from the outermost group in.
_CATEGORY_LEVEL_SEPARATOR = " / "
# Excel counts days from 1899-12-30 (the 1900 system, which keeps Lotus's
# phantom 29 February) or from 1904-01-01 when the workbook says so.
_EPOCH_1900 = date(1899, 12, 30)
_EPOCH_1904 = date(1904, 1, 1)
# The largest serial a date axis can hold: 9999-12-31 in the 1900 system.
_MAX_DATE_SERIAL = 2_958_465
# A number format is a date format when it uses day, month or year codes
# outside quoted text and bracketed sections ("[$-409]", "[Red]").
_FORMAT_LITERAL_RE = re.compile(r'"[^"]*"|\[[^\]]*\]|\\.')
_DATE_CODE_RE = re.compile(r"[dmy]", re.IGNORECASE)
_DAY_CODE_RE = re.compile(r"d", re.IGNORECASE)
_MONTH_CODE_RE = re.compile(r"m", re.IGNORECASE)
# A cached point list longer than this is a hostile or broken part: a chart
# plots far fewer points, and ``ptCount`` sizes the lists built below.
MAX_CHART_POINTS = 100_000


@dataclass(frozen=True)
class PlotArea:
    """Where a chart draws its plot inside its frame, as fractions of the frame.

    A chart's manual layout of its inner plot area places the plot exactly;
    without one, Office places it where it sees fit and nothing here says
    where. ``categories_across`` is set for a chart of bars with one series:
    True when its categories run left to right (columns), False when they
    run top to bottom (horizontal bars). ``reversed`` says that columns run
    from the last category; ``read_chart`` lists horizontal bars from the top
    whichever way their axis runs. ``between`` says that a category has a band
    of its own, as bars need, rather than standing on the plot's edge as a
    line's first point may; ``x_range`` is the range of a numeric axis
    under the plot, when the chart fixes it.
    """

    left: float
    top: float
    width: float
    height: float
    categories_across: bool | None = None
    reversed: bool = False
    between: bool = True
    x_range: tuple[float, float] | None = None

    def category_at(self, x: float, y: float, count: int) -> int | None:
        """The category whose band holds a point given in fractions of the frame."""

        if self.categories_across is None or count <= 0:
            return None
        start, length, at = (
            (self.left, self.width, x) if self.categories_across else (self.top, self.height, y)
        )
        if length <= 0 or not start <= at < start + length:
            return None
        band = int((at - start) / length * count)
        return count - 1 - band if self.categories_across and self.reversed else band


class ChartReadError(ValueError):
    """A chart part that does not hold a readable chart."""


class EmptyChartError(ChartReadError):
    """A well-formed chart that plots no series: there is nothing to read."""


def read_chart(payload: bytes) -> ChartData:
    """Read one chart part into its title, categories, series and axis titles.

    Every plot in the plot area contributes its series, so a combination
    chart (bars with a line over them) keeps them all and is named for each
    kind it draws, such as "bar+line". Raises ``ChartReadError`` when the
    part has no plot area or no series, and lets the XML parser's own errors
    through for a part that is not well formed.
    """

    root = ElementTree.fromstring(payload)
    chart = _child(root, "chart")
    if chart is None:
        raise ChartReadError("chart part has no c:chart element")
    plot_area = _child(chart, "plotArea")
    if plot_area is None:
        raise ChartReadError("chart has no plot area")
    epoch = _EPOCH_1904 if _bool_value(_child(root, "date1904")) else _EPOCH_1900

    kinds: list[str] = []
    series: list[ChartSeries] = []
    categories: list[str] = []
    # Each series' own colour, and each scatter or bubble point's colour.
    series_colours: list[tuple[ChartSeries, tuple[str, ...]]] = []
    point_colours: list[tuple[ChartSeries, list[tuple[str, ...]]]] = []
    for plot in plot_area:
        plot_name = _local_name(plot.tag)
        kind = _PLOT_TYPES.get(plot_name)
        if kind is None:
            continue
        if plot_name in {"barChart", "bar3DChart"}:
            # Bars stand unless the chart says that they lie.
            kind = "bar" if _value(_child(plot, "barDir")) == "bar" else "column"
        if kind not in kinds:
            kinds.append(kind)
        for node in _children(plot, "ser"):
            xy = plot_name in _XY_PLOTS
            entry, labels = _read_series(node, xy=xy, epoch=epoch)
            series.append(entry)
            if labels and len(labels) > len(categories):
                categories = labels
            own = _fill_colours(_point_properties(node, plot_name))
            series_colours.append((entry, own))
            if xy:
                point_colours.append((entry, _point_colours(node, plot_name, own, entry)))
    if not series:
        raise EmptyChartError("chart plots no series")
    _name_point_colours(point_colours, series_colours)

    if kinds == ["bar"] and not _reversed_categories(plot_area):
        categories = _list_from_the_top(categories, series)

    category_title, value_title = _axis_titles(plot_area)
    title = _chart_title(chart)
    if title is None and not _bool_value(_child(chart, "autoTitleDeleted")) and len(series) == 1:
        # A chart with one series and no title of its own shows that
        # series' name as its title unless the author deleted it.
        title = series[0].name or None
    return ChartData(
        chart_type="+".join(kinds),
        title=title,
        categories=categories,
        series=series,
        category_axis_title=category_title,
        value_axis_title=value_title,
        source="native",
    )


def read_plot_area(payload: bytes) -> PlotArea | None:
    """Where a chart part places its inner plot area, if its layout says.

    None for a chart laid out automatically, or one whose layout gives the
    plot's offset relative to where Office would put it ("factor" mode).
    """

    root = ElementTree.fromstring(payload)
    chart = _child(root, "chart")
    plot_area = _child(chart, "plotArea") if chart is not None else None
    layout = _child(plot_area, "layout") if plot_area is not None else None
    manual = _child(layout, "manualLayout") if layout is not None else None
    if plot_area is None or manual is None or _value(_child(manual, "layoutTarget")) != "inner":
        return None
    if _value(_child(manual, "xMode")) != "edge" or _value(_child(manual, "yMode")) != "edge":
        return None
    box = [_float(_value(_child(manual, name))) for name in ("x", "y", "w", "h")]
    if any(part is None for part in box):
        return None
    left, top, width, height = (part or 0.0 for part in box)
    plots = [plot for plot in plot_area if _local_name(plot.tag) in _PLOT_TYPES]
    across: bool | None = None
    if (
        len(plots) == 1
        and _local_name(plots[0].tag) == "barChart"
        and len(_children(plots[0], "ser")) == 1
    ):
        across = _value(_child(plots[0], "barDir")) != "bar"
    crossing = {_value(_child(axis, "crossBetween")) for axis in _children(plot_area, "valAx")}
    return PlotArea(
        left,
        top,
        width,
        height,
        across,
        _reversed_categories(plot_area),
        between="midCat" not in crossing,
        x_range=_range_below(plot_area),
    )


def _range_below(plot_area: Element) -> tuple[float, float] | None:
    """The least and greatest value of a numeric axis under the plot, when both are fixed."""

    for axis in _children(plot_area, "valAx"):
        scaling = _child(axis, "scaling")
        if _value(_child(axis, "axPos")) != "b" or scaling is None:
            continue
        low, high = (_float(_value(_child(scaling, name))) for name in ("min", "max"))
        backwards = _value(_child(scaling, "orientation")) == "maxMin"
        if low is not None and high is not None and not backwards:
            return low, high
    return None


def read_series_colours(payload: bytes) -> list[tuple[tuple[str, ...], bool]]:
    """Each series' colour and whether a line draws it, in ``read_chart``'s order."""

    root = ElementTree.fromstring(payload)
    chart = _child(root, "chart")
    plot_area = _child(chart, "plotArea") if chart is not None else None
    colours: list[tuple[tuple[str, ...], bool]] = []
    for plot in plot_area if plot_area is not None else ():
        plot_name = _local_name(plot.tag)
        if plot_name in _PLOT_TYPES:
            colours.extend(
                (_series_colour(node, plot_name), _PLOT_TYPES[plot_name] in {"line", "scatter"})
                for node in _children(plot, "ser")
            )
    return colours


def _series_colour(node: Element, plot_name: str) -> tuple[str, ...]:
    """A series' own colour, or the one that all its points are given one by one."""

    points = {
        _fill_colours(_point_properties(point, plot_name)) for point in _children(node, "dPt")
    } - {()}
    values, _format = _numbers(_child(node, "yVal" if plot_name in _XY_PLOTS else "val"))
    drawn = sum(value is not None for value in values)
    if len(points) == 1 and len(_children(node, "dPt")) >= max(drawn, 1):
        return points.pop()
    return shape_colours(_child(node, "spPr"))


def shape_colours(properties: Element | None) -> tuple[str, ...]:
    """What a shape is seen in: its fill, or its line's colour when it has no fill."""

    if properties is None:
        return ()
    line = _child(properties, "ln")
    return _fill_colours(properties) or _fill_colours(line)


def _reversed_categories(plot_area: Element) -> bool:
    """Whether a chart's category axis runs from its last category."""

    axis = next((axis for axis in plot_area if _local_name(axis.tag) in _CATEGORY_AXES), None)
    scaling = _child(axis, "scaling") if axis is not None else None
    return scaling is not None and _value(_child(scaling, "orientation")) == "maxMin"


def _list_from_the_top(categories: list[str], series: list[ChartSeries]) -> list[str]:
    """Horizontal bars in the order they are seen, from the top.

    Office draws the first category at the bottom unless the axis is reversed.
    What a slide sets beside the bars - a mean, a sample size, a note - is read
    from the top, so rows listed from the bottom would give each bar the
    numbers of another.
    """

    count = max([len(categories), *(len(entry.values) for entry in series)])
    for entry in series:
        entry.values = [*entry.values, *[None] * (count - len(entry.values))][::-1]
    if not categories:
        # Bars without names are numbered where they are shown, from the top.
        return []
    # Past the last name, a category is numbered by its place in the file.
    named = [*categories, *(str(at + 1) for at in range(len(categories), count))]
    return named[::-1]


def _read_series(node: Element, *, xy: bool, epoch: date) -> tuple[ChartSeries, list[str] | None]:
    """One series and the category labels it plots against, if it names any.

    A scatter or bubble series plots ``c:yVal`` against numeric ``c:xVal``;
    an x list of text is categories, which is how Excel plots it too.
    """

    name = _series_name(_child(node, "tx"))
    x_values: list[float | None] | None = None
    x_format: str | None = None
    if xy:
        values, number_format = _numbers(_child(node, "yVal"))
        x_node = _child(node, "xVal")
        labels: list[str] | None = None
        if x_node is not None and _is_numeric_data(x_node):
            x_values, x_format = _numbers(x_node)
        elif x_node is not None:
            labels = _labels(x_node, epoch)
    else:
        values, number_format = _numbers(_child(node, "val"))
        category_node = _child(node, "cat")
        labels = _labels(category_node, epoch) if category_node is not None else None
    return (
        ChartSeries(
            name=name,
            values=values,
            x_values=x_values,
            number_format=number_format,
            x_number_format=x_format,
            point_labels=_point_labels(node) if xy else [],
        ),
        labels,
    )


def _point_properties(node: Element, plot_name: str) -> Element | None:
    """The shape properties that fill a series' (or a data point's) marks.

    A bubble is filled by the series' ``c:spPr``; a scatter point is drawn
    as a marker, whose own ``c:spPr`` fills it, the series' line aside.
    """

    if plot_name == "scatterChart":
        marker = _child(node, "marker")
        properties = _child(marker, "spPr") if marker is not None else None
        if properties is not None:
            return properties
    return _child(node, "spPr")


def _point_colours(
    node: Element, plot_name: str, own: tuple[str, ...], entry: ChartSeries
) -> list[tuple[str, ...]]:
    """The fill colours of each point of a scatter or bubble series.

    A point formatted on its own (``c:dPt``) has its fill there; any other
    takes its series' fill. A gradient's every stop is kept, in order: a
    point coloured from two groups' colours is of both. Empty unless the
    points differ, since only then does colour tell them apart.
    """

    colours = [own] * len(entry.values)
    for point in _children(node, "dPt"):
        try:
            index = int(_value(_child(point, "idx")) or "")
        except ValueError:
            continue
        if 0 <= index < len(colours):
            colours[index] = _fill_colours(_point_properties(point, plot_name)) or own
    return colours if len({colour for colour in colours if colour}) > 1 else []


def _fill_colours(properties: Element | None) -> tuple[str, ...]:
    """The colours of a solid, gradient or pattern fill, as keys to compare by."""

    if properties is None:
        return ()
    for fill in properties:
        name = _local_name(fill.tag)
        if name == "solidFill":
            return tuple(key for key in (_colour_key(fill),) if key)
        if name == "gradFill":
            stops = [_colour_key(stop) for stop in fill.iter() if _local_name(stop.tag) == "gs"]
            return tuple(dict.fromkeys(key for key in stops if key))
        if name == "pattFill":
            foreground = _child(fill, "fgClr")
            key = _colour_key(foreground) if foreground is not None else ""
            return (key,) if key else ()
        if name == "noFill":
            return ()
    return ()


def _colour_key(holder: Element) -> str:
    """The colour an element holds: RGB as hex, else a theme or preset colour's name.

    A theme colour keeps its tint and shade adjustments, which tell its shades
    apart; what it resolves to depends on the document's theme.
    """

    for colour in holder:
        name = _local_name(colour.tag)
        if name == "srgbClr":
            return (colour.get("val") or "").upper()
        if name == "sysClr":
            return (colour.get("lastClr") or colour.get("val") or "").upper()
        if name in {"schemeClr", "prstClr"}:
            adjustments = "".join(
                f" {_local_name(step.tag)} {step.get('val', '')}" for step in colour
            )
            return f"{colour.get('val') or ''}{adjustments}".strip()
    return ""


# Hue bands, in degrees, and the colour each is called.
_HUE_NAMES = (
    (15, "red"),
    (45, "orange"),
    (70, "yellow"),
    (165, "green"),
    (190, "teal"),
    (255, "blue"),
    (290, "purple"),
    (335, "pink"),
    (360, "red"),
)
_RGB_RE = re.compile(r"[0-9A-F]{6}")
_GREY_SATURATION = 0.15
_DARK_LIGHTNESS = 0.35
_LIGHT_LIGHTNESS = 0.65
_BLACK_LIGHTNESS = 0.15
_WHITE_LIGHTNESS = 0.9


def describe_colour(key: str) -> str:
    """A colour as a reader names it, then exactly: "dark blue (#1F4E79)".

    A legend on the slide, read from its picture, names its colours in words;
    the hex tells apart two colours that share a name. A theme colour is
    named as the file names it ("accent1").
    """

    if not _RGB_RE.fullmatch(key):
        return f"theme colour {key}"
    red, green, blue = (int(key[at : at + 2], 16) / 255 for at in (0, 2, 4))
    hue, lightness, saturation = colorsys.rgb_to_hls(red, green, blue)
    if lightness < _BLACK_LIGHTNESS:
        name = "black"
    elif lightness > _WHITE_LIGHTNESS:
        name = "white"
    elif saturation < _GREY_SATURATION:
        name = "grey"
    else:
        degrees = hue * _HUE_NAMES[-1][0]
        name = next((label for bound, label in _HUE_NAMES if degrees < bound), _HUE_NAMES[-1][1])
    if name not in {"black", "white"}:
        if lightness < _DARK_LIGHTNESS:
            name = f"dark {name}"
        elif lightness > _LIGHT_LIGHTNESS:
            name = f"light {name}"
    return f"{name} (#{key})"


def _name_point_colours(
    point_colours: list[tuple[ChartSeries, list[tuple[str, ...]]]],
    series_colours: list[tuple[ChartSeries, tuple[str, ...]]],
) -> None:
    """Describe each point's colour, and name it from the legend where it can.

    A chart that tells groups apart by colour within one series often keeps
    a series per group just for its legend: named for the group, filled with
    its colour, plotting nothing of note. A point filled with another named
    series' colour belongs to that series' group.
    """

    for entry, colours in point_colours:
        if not colours:
            continue
        legend = {
            colour[0]: other.name
            for other, colour in series_colours
            if other is not entry and other.name and len(colour) == 1
        }
        entry.point_colours = [
            " to ".join(describe_colour(key) for key in keys) for keys in colours
        ]
        groups = [
            " / ".join(dict.fromkeys(legend[key] for key in keys if key in legend))
            for keys in colours
        ]
        if any(groups):
            entry.point_groups = groups


def _point_labels(node: Element) -> list[str]:
    """The labels a series shows on its points from cells, if it has any.

    Office 2013 and later label points from a cell range (data labels'
    "value from cells") and cache that range's text in the series' extension
    list, as ``c15:datalabelsRange``; an older reader skips it, so the
    points of a scatter that names its attributes this way stay unnamed.
    """

    for child in node.iter():
        if _local_name(child.tag) == "datalabelsRange":
            labels = _point_texts(_child(child, "dlblRangeCache"))
            return labels if any(labels) else []
    return []


def _series_name(tx: Element | None) -> str:
    """A series name from its cached reference or its literal ``c:v``."""

    if tx is None:
        return ""
    reference = _child(tx, "strRef")
    if reference is not None:
        cache = _child(reference, "strCache")
        texts = [text for text in _point_texts(cache) if text] if cache is not None else []
        return " ".join(texts).strip()
    return (_child_text(tx, "v") or "").strip()


def _is_numeric_data(node: Element) -> bool:
    return any(_local_name(child.tag) in {"numRef", "numLit"} for child in node)


def _numbers(node: Element | None) -> tuple[list[float | None], str | None]:
    """The cached numbers of a ``c:val``/``c:yVal``/``c:xVal`` and their format.

    The list is ``ptCount`` long and a point the cache leaves out stays None,
    so every value stays under its own category. A format given on the
    points but not on the cache is used for the whole series.
    """

    if node is None:
        return [], None
    cache = _number_cache(node)
    if cache is None:
        # Text in a value slot is unusual but legal; read what parses.
        labels = _string_cache(node)
        return [_float(text) for text in _point_texts(labels)] if labels is not None else [], None
    number_format = _child_text(cache, "formatCode")
    points = _indexed_points(cache)
    values: list[float | None] = [None] * _point_count(cache, points)
    point_format: str | None = None
    for index, point in points:
        values[index] = _float(_child_text(point, "v"))
        point_format = point_format or point.get("formatCode")
    if not number_format or number_format.lower() == "general":
        number_format = point_format or number_format
    return values, number_format or None


def _labels(node: Element, epoch: date) -> list[str]:
    """Category labels of a ``c:cat``/``c:xVal``, whichever way they are cached."""

    for child in node:
        name = _local_name(child.tag)
        if name in {"multiLvlStrRef", "multiLvlStrCache"}:
            return _multi_level_labels(child)
        if name in {"numRef", "numLit"}:
            return _number_labels(child if name == "numLit" else _child(child, "numCache"), epoch)
    cache = _string_cache(node)
    return _point_texts(cache) if cache is not None else []


def _number_labels(cache: Element | None, epoch: date) -> list[str]:
    """Numeric categories written the way their format shows them.

    Dates are stored as day counts; a date format turns them back into
    dates (ISO, to the precision the format shows) rather than numbers.
    """

    if cache is None:
        return []
    number_format = _child_text(cache, "formatCode") or ""
    points = _indexed_points(cache)
    labels = [""] * _point_count(cache, points)
    for index, point in points:
        value = _float(_child_text(point, "v"))
        labels[index] = _format_category(value, point.get("formatCode") or number_format, epoch)
    return labels


def _format_category(value: float | None, number_format: str, epoch: date) -> str:
    if value is None:
        return ""
    codes = _FORMAT_LITERAL_RE.sub("", number_format)
    if _DATE_CODE_RE.search(codes) and 0 <= value <= _MAX_DATE_SERIAL:
        day = epoch + timedelta(days=math.floor(value))
        if _DAY_CODE_RE.search(codes):
            return day.isoformat()
        if _MONTH_CODE_RE.search(codes):
            return f"{day.year:04d}-{day.month:02d}"
        return f"{day.year:04d}"
    return format_value(value, number_format or None)


def _multi_level_labels(reference: Element) -> list[str]:
    """Join a multi-level axis's labels from the outermost group inward.

    The first ``c:lvl`` holds the innermost labels, one per category; each
    later level names groups, and a group's label sits on the first category
    it covers and holds until the next label.
    """

    cache = (
        reference
        if _local_name(reference.tag) == "multiLvlStrCache"
        else _child(reference, "multiLvlStrCache")
    )
    if cache is None:
        return []
    levels = _children(cache, "lvl")
    if not levels:
        return []
    count = _point_count(cache, _indexed_points(levels[0]))
    joined: list[list[str]] = [[] for _ in range(count)]
    for level in reversed(levels):
        label = ""
        by_index = dict(_indexed_points(level, limit=count))
        for index in range(count):
            point = by_index.get(index)
            if point is not None:
                label = (_child_text(point, "v") or "").strip()
            if label and (not joined[index] or joined[index][-1] != label):
                joined[index].append(label)
    return [_CATEGORY_LEVEL_SEPARATOR.join(parts) for parts in joined]


def _axis_titles(plot_area: Element) -> tuple[str | None, str | None]:
    """The category and value axis titles, if the axes carry any.

    A chart with a category axis takes its title for the categories and the
    first titled value axis for the values. A scatter or bubble chart has
    two value axes; the one along the bottom or top carries x.
    """

    category: str | None = None
    value: str | None = None
    has_category_axis = any(_local_name(axis.tag) in _CATEGORY_AXES for axis in plot_area)
    for axis in plot_area:
        name = _local_name(axis.tag)
        if name not in _CATEGORY_AXES and name != "valAx":
            continue
        title_node = _child(axis, "title")
        title = _title_text(title_node) if title_node is not None else None
        if not title:
            continue
        horizontal = _value(_child(axis, "axPos")) in _HORIZONTAL_AXIS_POSITIONS
        if name in _CATEGORY_AXES or (not has_category_axis and horizontal):
            category = category or title
        else:
            value = value or title
    return category, value


def _chart_title(chart: Element) -> str | None:
    title = _child(chart, "title")
    return _title_text(title) if title is not None else None


def _title_text(title: Element) -> str | None:
    """A title's text: rich text paragraphs, or a cached cell reference."""

    tx = _child(title, "tx")
    if tx is None:
        return None
    rich = _child(tx, "rich")
    if rich is not None:
        paragraphs = []
        for paragraph in rich.iter():
            if _local_name(paragraph.tag) != "p":
                continue
            runs = "".join(
                node.text or "" for node in paragraph.iter() if _local_name(node.tag) == "t"
            )
            if runs.strip():
                paragraphs.append(runs.strip())
        return " ".join(paragraphs) or None
    text = _series_name(tx)
    return text or None


def _number_cache(node: Element) -> Element | None:
    for child in node:
        name = _local_name(child.tag)
        if name == "numLit":
            return child
        if name == "numRef":
            return _child(child, "numCache")
    return None


def _string_cache(node: Element) -> Element | None:
    for child in node:
        name = _local_name(child.tag)
        if name == "strLit":
            return child
        if name == "strRef":
            return _child(child, "strCache")
    return None


def _point_texts(cache: Element | None) -> list[str]:
    if cache is None:
        return []
    points = _indexed_points(cache)
    texts = [""] * _point_count(cache, points)
    for index, point in points:
        texts[index] = (_child_text(point, "v") or "").strip()
    return texts


def _indexed_points(cache: Element, limit: int | None = None) -> list[tuple[int, Element]]:
    """The cache's ``c:pt`` elements with their indexes, skipping bad ones."""

    bound = MAX_CHART_POINTS if limit is None else min(limit, MAX_CHART_POINTS)
    points: list[tuple[int, Element]] = []
    for point in _children(cache, "pt"):
        try:
            index = int(point.get("idx", ""))
        except ValueError:
            continue
        if 0 <= index < bound:
            points.append((index, point))
    return points


def _point_count(cache: Element, points: list[tuple[int, Element]]) -> int:
    """How many points the cache covers: its ``ptCount``, or past its last point."""

    declared = _value(_child(cache, "ptCount"))
    highest = max((index + 1 for index, _point in points), default=0)
    try:
        count = int(declared) if declared is not None else highest
    except ValueError:
        count = highest
    return min(max(count, highest), MAX_CHART_POINTS)


def _float(text: str | None) -> float | None:
    if text is None:
        return None
    try:
        value = float(text.strip())
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def _bool_value(node: Element | None) -> bool:
    value = _value(node)
    if value is None:
        # A boolean element with no val attribute means true.
        return node is not None
    return value.lower() in {"1", "true"}


def _value(node: Element | None) -> str | None:
    return node.get("val") if node is not None else None


def _child(node: Element, local_name: str) -> Element | None:
    return next((child for child in node if _local_name(child.tag) == local_name), None)


def _children(node: Element, local_name: str) -> list[Element]:
    return [child for child in node if _local_name(child.tag) == local_name]


def _child_text(node: Element, local_name: str) -> str | None:
    child = _child(node, local_name)
    return child.text if child is not None else None


def _local_name(tag: object) -> str:
    return tag.rsplit("}", 1)[-1] if isinstance(tag, str) else ""
