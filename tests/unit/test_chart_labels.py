"""A chart's categories and series are named from the labels a slide sets around it."""

from __future__ import annotations

import pytest

from kg_processor.adapters.ocr.chart_labels import (
    Label,
    PlacedChart,
    Swatch,
    month_of,
    name_chart,
)
from kg_processor.adapters.ocr.office_charts import PlotArea
from kg_processor.domain.tables import ChartData, ChartSeries

# A chart of 100 by 100 whose plot fills all but its foot.
_BOX = (0.0, 0.0, 100.0, 100.0)
_PLOT = PlotArea(0.0, 0.0, 1.0, 0.9)
_DARK: tuple[str, ...] = ("1F4E79",)
_PALE: tuple[str, ...] = ("70AD47",)


def _chart(
    *values: list[float | None],
    kind: str = "column",
    plot: PlotArea | None = _PLOT,
    colours: list[tuple[tuple[str, ...], bool]] | None = None,
    names: list[str] | None = None,
) -> PlacedChart:
    series = [
        ChartSeries(name=names[at] if names else "", values=list(row))
        for at, row in enumerate(values)
    ]
    return PlacedChart(ChartData(chart_type=kind, series=series), _BOX, plot, colours or [])


def _under(text: str, centre: float, top: float = 92.0) -> Label:
    return Label((centre - 4, top, centre + 4, top + 4), text)


def _beside(text: str, middle: float, right: float = -1.0) -> Label:
    return Label((right - 20, middle - 2, right, middle + 2), text)


def _legend(
    text: str, colours: tuple[str, ...], top: float, left: float = 110.0
) -> tuple[Label, Swatch]:
    return (
        Label((left + 6, top, left + 40, top + 4), text),
        Swatch((left, top + 1, left + 4, top + 3), colours),
    )


def _names(chart: PlacedChart) -> list[str]:
    return [series.name for series in chart.data.series]


def test_labels_under_the_columns_name_them_and_are_read_once() -> None:
    chart = _chart([1, 2, 3, 4])
    row = [_under(name, at) for name, at in (("Fig", 62.5), ("Ash", 12.5), ("Oak", 37.5))]
    last = _under("Yew", 87.5)
    other = Label((0, 96.5, 60, 99.5), "Source: orchard survey")

    taken = name_chart(chart, [*row, other, last], [])

    assert chart.data.categories == ["Ash", "Oak", "Fig", "Yew"]
    assert {label.text for label in taken} == {"Ash", "Oak", "Fig", "Yew"}


def test_a_line_that_starts_on_the_plots_edge_is_named_at_its_points() -> None:
    chart = _chart([1, 2, 3], kind="line", plot=PlotArea(0.0, 0.0, 1.0, 0.9, between=False))

    name_chart(chart, [_under(name, at) for name, at in (("A1", 0), ("A2", 50), ("A3", 100))], [])

    assert chart.data.categories == ["A1", "A2", "A3"]


def test_months_left_out_for_room_are_filled_in() -> None:
    plot = PlotArea(0.0, 0.0, 1.0, 0.9, between=False)
    chart = _chart([1, 2, 3, 4, 5], kind="line", plot=plot)

    labels = [_under("Nov-30", 0), _under("Jan-31", 50), _under("Mar-31", 100)]
    name_chart(chart, labels, [])

    assert chart.data.categories == ["Nov-30", "Dec 2030", "Jan-31", "Feb 2031", "Mar-31"]


@pytest.mark.parametrize(
    "labels",
    [
        # Two labels over one column, a label between two, and too few to place the rest.
        [_under("Ash", 10), _under("Oak", 14), _under("Fig", 62), _under("Yew", 87)],
        [_under("Ash", 12), _under("Oak", 50), _under("Yew", 87)],
        [_under("Ash", 12)],
    ],
)
def test_labels_that_do_not_fit_the_columns_name_none(labels: list[Label]) -> None:
    chart = _chart([1, 2, 3, 4])

    assert name_chart(chart, labels, []) == []
    assert chart.data.categories == []


def test_a_chart_that_names_its_categories_keeps_them() -> None:
    chart = _chart([1, 2])
    chart.data.categories = ["North", "South"]

    assert name_chart(chart, [_under("Ash", 25), _under("Oak", 75)], []) == []
    assert chart.data.categories == ["North", "South"]


def test_names_left_of_lying_bars_are_theirs_rather_than_values_beside_them() -> None:
    chart = _chart([3, 2, 1], kind="bar", plot=PlotArea(0.0, 0.0, 1.0, 1.0))
    middles = (100 / 6, 50.0, 500 / 6)
    labels = [_beside(name, at) for name, at in zip(("Ash", "Oak", "Fig"), middles, strict=True)]
    values = [_beside(n, at, right=-22.0) for n, at in zip("321", middles, strict=True)]

    name_chart(chart, [*values, *labels], [])

    assert chart.data.categories == ["Ash", "Oak", "Fig"]


def test_without_a_known_plot_only_evenly_set_names_for_every_column_count() -> None:
    labels = [_under("Ash", 20), _under("Oak", 50), _under("Fig", 80)]
    full, short = _chart([1, 2, 3], plot=None), _chart([1, 2, 3, 4], plot=None)
    for chart in (full, short):
        chart.box = (0.0, 0.0, 100.0, 90.0)
        name_chart(chart, labels, [])

    assert full.data.categories == ["Ash", "Oak", "Fig"]
    assert short.data.categories == []


def test_a_legends_squares_name_the_series_in_their_colour() -> None:
    colours = [(_DARK, False), (_PALE, False)]
    chart = _chart([1, 2], [3, 4], colours=colours)
    (pale, pale_square), (dark, dark_square) = (
        _legend("Pears", _PALE, 10),
        _legend("Plums", _DARK, 20),
    )

    name_chart(chart, [pale, dark], [pale_square, dark_square])

    assert _names(chart) == ["Plums", "Pears"]


def test_a_line_in_a_columns_colour_is_told_by_the_legends_dot() -> None:
    chart = _chart([1, 2], [3, 4], kind="column+line", colours=[(_DARK, False), (_DARK, True)])
    square, dot = _legend("Visits", _DARK, 10), _legend("Share", _DARK, 20)

    name_chart(chart, [square[0], dot[0]], [square[1], Swatch(dot[1].box, _DARK, line=True)])

    assert _names(chart) == ["Visits", "Share"]


def test_a_legend_names_nothing_it_does_not_explain() -> None:
    dark, pale = _legend("Totals", _DARK, 10), _legend("Details", _PALE, 20)
    labels, swatches = [dark[0], pale[0]], [dark[1], pale[1]]
    # One series whose bars two colours tell apart, a pie, and the legend of another chart.
    bars = _chart([1, 2], colours=[(_DARK, False)])
    pie = _chart([1, 2], kind="pie", colours=[(_DARK, False)])
    beside = _chart([1, 2], [3, 4], colours=[(_DARK, False), (_PALE, False)])

    name_chart(bars, labels, swatches)
    name_chart(pie, labels[:1], swatches[:1])
    name_chart(beside, labels, swatches, others=[(105.0, 0.0, 200.0, 100.0)])

    assert _names(bars) == [""]
    assert _names(pie) == [""]
    assert _names(beside) == ["", ""]


def test_names_at_the_ends_of_lines_follow_their_last_values() -> None:
    low: list[float | None] = [5, 1, None]
    chart = _chart(low, [1, 9, 9], [2, 3, 4], kind="line")
    ends = [
        Label((102, middle - 2, 130, middle + 2), text)
        for text, middle in (("Pears", 10), ("Plums", 50), ("Figs", 80))
    ]

    name_chart(chart, ends[:2], [])
    assert _names(chart) == ["", "", ""]

    name_chart(chart, ends, [])
    assert _names(chart) == ["Figs", "Pears", "Plums"]


def _scatter(*xs: float) -> PlacedChart:
    series = ChartSeries(name="Pears", values=[1.0] * len(xs), x_values=list(xs))
    plot = PlotArea(0.0, 0.0, 1.0, 0.9, between=False, x_range=(0, 181))
    return PlacedChart(ChartData(chart_type="scatter", series=[series]), _BOX, plot)


@pytest.mark.parametrize("written", [("Nov 30", "Jan 31", "Mar 31"), ("11/30", "01/31", "03/31")])
def test_points_over_an_axis_of_months_are_named_by_month(written: tuple[str, ...]) -> None:
    # Days from November 1: January 1 is the 61st after it, March 1 the 120th.
    chart = _scatter(0, 30, 120)
    places = (0.0, 6100 / 181, 12000 / 181)

    name_chart(chart, [_under(t, at) for t, at in zip(written, places, strict=True)], [])

    assert chart.data.series[0].point_labels == ["Nov 2030", "Dec 2030", "Mar 2031"]


def test_points_are_not_named_where_the_labels_are_days_or_the_points_are_no_months() -> None:
    days, between = _scatter(0, 30, 120), _scatter(0, 45, 120)
    places = (0.0, 6100 / 181, 12000 / 181)
    weeks = [_under(t, at) for t, at in zip(("05/04", "05/11", "05/18"), places, strict=True)]
    months = [_under(t, at) for t, at in zip(("Nov 30", "Jan 31", "Mar 31"), places, strict=True)]

    assert name_chart(days, weeks, []) == []
    assert name_chart(between, months, []) == []
    assert days.data.series[0].point_labels == between.data.series[0].point_labels == []


def test_month_of_reads_a_month_with_its_year_only() -> None:
    assert month_of("Sept. '31") == month_of("Sep 2031") == month_of("September-31")
    assert month_of("May") is None
    assert month_of("Marble 31x") is None
