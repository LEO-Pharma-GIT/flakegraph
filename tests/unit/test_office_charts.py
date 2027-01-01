"""The DrawingML chart reader recovers exactly what a chart's caches show."""

from __future__ import annotations

import pytest

from kg_processor.adapters.ocr.office_charts import (
    ChartReadError,
    EmptyChartError,
    PlotArea,
    describe_colour,
    read_chart,
    read_plot_area,
    read_series_colours,
)
from kg_processor.domain.tables import format_value, render_chart

C = "http://schemas.openxmlformats.org/drawingml/2006/chart"
A = "http://schemas.openxmlformats.org/drawingml/2006/main"


def chart_space(plot: str, *, title: str = "", extra_chart: str = "", axes: str = "") -> bytes:
    return (
        f'<c:chartSpace xmlns:c="{C}" xmlns:a="{A}"><c:chart>{title}{extra_chart}'
        f"<c:plotArea><c:layout/>{plot}{axes}</c:plotArea></c:chart></c:chartSpace>"
    ).encode()


def rich_title(*runs: str) -> str:
    text = "".join(f"<a:r><a:t>{run}</a:t></a:r>" for run in runs)
    return f"<c:title><c:tx><c:rich><a:p>{text}</a:p></c:rich></c:tx></c:title>"


def str_cache(*values: str | None, count: int | None = None) -> str:
    points = "".join(
        f'<c:pt idx="{index}"><c:v>{value}</c:v></c:pt>'
        for index, value in enumerate(values)
        if value is not None
    )
    return (
        f'<c:strRef><c:f>Sheet1!$A$2</c:f><c:strCache><c:ptCount val="{count or len(values)}"/>'
        f"{points}</c:strCache></c:strRef>"
    )


def num_cache(*values: float | None, fmt: str = "General", count: int | None = None) -> str:
    points = "".join(
        f'<c:pt idx="{index}"><c:v>{value}</c:v></c:pt>'
        for index, value in enumerate(values)
        if value is not None
    )
    return (
        f"<c:numRef><c:f>Sheet1!$B$2</c:f><c:numCache><c:formatCode>{fmt}</c:formatCode>"
        f'<c:ptCount val="{count or len(values)}"/>{points}</c:numCache></c:numRef>'
    )


def series(name: str, categories: str, values: str) -> str:
    return (
        f'<c:ser><c:idx val="0"/><c:order val="0"/><c:tx>{str_cache(name)}</c:tx>'
        f"<c:cat>{categories}</c:cat><c:val>{values}</c:val></c:ser>"
    )


def test_a_column_chart_reads_series_categories_title_and_axis_titles() -> None:
    plot = (
        '<c:barChart><c:barDir val="col"/><c:grouping val="clustered"/>'
        + series("North", str_cache("Q1", "Q2", "Q3"), num_cache(12, 15.5, 9))
        + series("South", str_cache("Q1", "Q2", "Q3"), num_cache(7, 8, 11))
        + "</c:barChart>"
    )
    axes = (
        f'<c:catAx><c:axId val="1"/><c:axPos val="b"/>{rich_title("Quarter")}</c:catAx>'
        f'<c:valAx><c:axId val="2"/><c:axPos val="l"/>{rich_title("Units ", "sold")}</c:valAx>'
    )

    chart = read_chart(chart_space(plot, title=rich_title("Widget ", "sales"), axes=axes))

    assert chart.chart_type == "column"
    assert chart.title == "Widget sales"
    assert chart.categories == ["Q1", "Q2", "Q3"]
    assert [entry.name for entry in chart.series] == ["North", "South"]
    assert chart.series[0].values == [12, 15.5, 9]
    assert chart.category_axis_title == "Quarter"
    assert chart.value_axis_title == "Units sold"
    assert render_chart(chart) == (
        "Chart (column): Widget sales (values: Units sold)\n"
        "| Quarter | North | South |\n"
        "| --- | --- | --- |\n"
        "| Q1 | 12 | 7 |\n"
        "| Q2 | 15.5 | 8 |\n"
        "| Q3 | 9 | 11 |"
    )


def test_a_horizontal_bar_chart_is_a_bar_chart() -> None:
    plot = (
        '<c:barChart><c:barDir val="bar"/>'
        + series("Share", str_cache("A", "B"), num_cache(1, 2))
        + "</c:barChart>"
    )

    assert read_chart(chart_space(plot)).chart_type == "bar"


def test_a_pie_chart_in_percent_takes_its_single_series_name_as_title() -> None:
    plot = (
        "<c:pieChart>"
        + series("Preferred brand", str_cache("Alpha", "Beta"), num_cache(0.25, 0.75, fmt="0%"))
        + "</c:pieChart>"
    )

    chart = read_chart(chart_space(plot, extra_chart='<c:autoTitleDeleted val="0"/>'))

    assert chart.chart_type == "pie"
    assert chart.title == "Preferred brand"
    assert chart.series[0].number_format == "0%"
    assert "| Alpha | 25% |" in render_chart(chart)
    assert "| Beta | 75% |" in render_chart(chart)


def test_a_deleted_auto_title_stays_deleted() -> None:
    plot = "<c:pieChart>" + series("Only", str_cache("A"), num_cache(1)) + "</c:pieChart>"

    chart = read_chart(chart_space(plot, extra_chart='<c:autoTitleDeleted val="1"/>'))

    assert chart.title is None


def test_a_line_chart_keeps_missing_points_under_their_categories() -> None:
    plot = (
        "<c:lineChart>"
        + series(
            "Index",
            str_cache("Jan", "Feb", "Mar", "Apr"),
            num_cache(1.5, None, 2.25, None, fmt="0.00", count=4),
        )
        + "</c:lineChart>"
    )

    chart = read_chart(chart_space(plot))

    assert chart.chart_type == "line"
    assert chart.series[0].values == [1.5, None, 2.25, None]
    rendered = render_chart(chart)
    assert "| Feb |  |" in rendered
    assert "| Mar | 2.25 |" in rendered
    assert "| Apr |  |" in rendered


def test_a_point_format_applies_when_the_cache_is_general() -> None:
    values = (
        "<c:numRef><c:numCache><c:formatCode>General</c:formatCode><c:ptCount val='1'/>"
        '<c:pt idx="0" formatCode="0.0%"><c:v>0.123</c:v></c:pt></c:numCache></c:numRef>'
    )
    plot = "<c:barChart>" + series("Rate", str_cache("X"), values) + "</c:barChart>"

    chart = read_chart(chart_space(plot))

    assert chart.series[0].number_format == "0.0%"
    assert "| X | 12.3% |" in render_chart(chart)


def test_a_scatter_chart_plots_y_against_numeric_x() -> None:
    plot = (
        "<c:scatterChart>"
        f"<c:ser><c:tx><c:v>Trial</c:v></c:tx><c:xVal>{num_cache(1, 2, 4)}</c:xVal>"
        f"<c:yVal>{num_cache(10, 20, 35)}</c:yVal></c:ser>"
        "</c:scatterChart>"
    )
    axes = (
        f'<c:valAx><c:axId val="1"/><c:axPos val="b"/>{rich_title("Dose")}</c:valAx>'
        f'<c:valAx><c:axId val="2"/><c:axPos val="l"/>{rich_title("Response")}</c:valAx>'
    )

    chart = read_chart(chart_space(plot, axes=axes))

    assert chart.chart_type == "scatter"
    assert chart.series[0].name == "Trial"
    assert chart.series[0].x_values == [1, 2, 4]
    assert chart.series[0].values == [10, 20, 35]
    assert chart.category_axis_title == "Dose"
    assert chart.value_axis_title == "Response"
    assert "| Trial | 4 | 35 |" in render_chart(chart)


@pytest.mark.parametrize(
    ("value", "number_format", "shown"),
    [
        (0.125, "0%", "13%"),  # Python would write 12%
        (0.575, "0%", "58%"),  # 57.49999999999999 once multiplied as a float
        (-0.125, "0%", "-13%"),
        (0.1249, "0%", "12%"),
        (0.0125, "0.0%", "1.3%"),
        (0.5, "0", "1"),
        (2.5, "0", "3"),
        (1.005, "0.00", "1.01"),
        (1234567.5, "#,##0", "1,234,568"),
        (0.125, "0.0%", "12.5%"),
        (1e300, "0", f"1{'0' * 300}"),
    ],
)
def test_a_half_rounds_away_from_zero_as_office_shows_it(
    value: float, number_format: str, shown: str
) -> None:
    assert format_value(value, number_format) == shown


def test_a_scatter_shows_its_x_values_in_their_own_format() -> None:
    plot = (
        "<c:scatterChart>"
        f"<c:ser><c:tx><c:v>Product Alpha (n=40)</c:v></c:tx>"
        f"<c:xVal>{num_cache(0.686, 0.25, fmt='0%')}</c:xVal>"
        f"<c:yVal>{num_cache(1, 2)}</c:yVal></c:ser>"
        "</c:scatterChart>"
    )

    chart = read_chart(chart_space(plot))

    assert chart.series[0].x_number_format == "0%"
    rendered = render_chart(chart)
    assert "| Product Alpha (n=40) | 69% | 1 |" in rendered
    assert "| Product Alpha (n=40) | 25% | 2 |" in rendered


def test_a_scatter_leaves_out_the_rows_of_other_series_on_a_shared_x_column() -> None:
    def y_cache(points: dict[int, int]) -> str:
        cells = "".join(f'<c:pt idx="{at}"><c:v>{y}</c:v></c:pt>' for at, y in points.items())
        return f'<c:numRef><c:numCache><c:ptCount val="4"/>{cells}</c:numCache></c:numRef>'

    shared = num_cache(0.12, 0.34, 0.56, 0.78, fmt="0%")
    plot = (
        "<c:scatterChart>"
        f"<c:ser><c:tx><c:v>Alpha</c:v></c:tx><c:xVal>{shared}</c:xVal>"
        f"<c:yVal>{y_cache({0: 2, 1: 1})}</c:yVal></c:ser>"
        f"<c:ser><c:tx><c:v>Beta</c:v></c:tx><c:xVal>{shared}</c:xVal>"
        f"<c:yVal>{y_cache({2: 2, 3: 1})}</c:yVal></c:ser>"
        "</c:scatterChart>"
    )

    rendered = render_chart(read_chart(chart_space(plot)))
    rows = [line for line in rendered.splitlines() if "%" in line]

    assert rows == [
        "| Alpha | 12% | 2 |",
        "| Alpha | 34% | 1 |",
        "| Beta | 56% | 2 |",
        "| Beta | 78% | 1 |",
    ]


def test_a_scatter_names_its_points_with_the_labels_it_takes_from_cells() -> None:
    labels = "".join(
        f'<c:pt idx="{index}"><c:v>{text}</c:v></c:pt>'
        for index, text in enumerate(["Is easy to reach", "Answers quickly"])
    )
    plot = (
        "<c:scatterChart>"
        f"<c:ser><c:tx><c:v>Drivers</c:v></c:tx><c:xVal>{num_cache(0.41, 0.29)}</c:xVal>"
        f"<c:yVal>{num_cache(0.36, 0.31)}</c:yVal>"
        '<c:extLst><c:ext uri="{02D57815-91ED-43cb-92C2-25804820EDAC}" '
        'xmlns:c15="http://schemas.microsoft.com/office/drawing/2012/chart">'
        "<c15:datalabelsRange><c15:f>Sheet1!$D$2:$D$3</c15:f><c15:dlblRangeCache>"
        f'<c:ptCount val="2"/>{labels}</c15:dlblRangeCache></c15:datalabelsRange>'
        "</c:ext></c:extLst></c:ser>"
        "</c:scatterChart>"
    )

    chart = read_chart(chart_space(plot))

    assert chart.series[0].point_labels == ["Is easy to reach", "Answers quickly"]
    rendered = render_chart(chart)
    assert "| Series | Point | X | Y |" in rendered
    assert "| Drivers | Answers quickly | 0.29 | 0.31 |" in rendered


def test_a_combo_chart_keeps_every_series_and_names_each_plot_kind() -> None:
    plot = (
        '<c:barChart><c:barDir val="col"/>'
        + series("Revenue", str_cache("2021", "2022"), num_cache(100, 120))
        + "</c:barChart><c:lineChart>"
        + series("Margin", str_cache("2021", "2022"), num_cache(0.1, 0.12, fmt="0%"))
        + "</c:lineChart>"
    )

    chart = read_chart(chart_space(plot))

    assert chart.chart_type == "column+line"
    assert [entry.name for entry in chart.series] == ["Revenue", "Margin"]
    assert "| 2022 | 120 | 12% |" in render_chart(chart)


def test_multi_level_categories_join_outer_and_inner_labels() -> None:
    categories = (
        "<c:multiLvlStrRef><c:f>Sheet1!$A$2:$B$5</c:f><c:multiLvlStrCache>"
        '<c:ptCount val="4"/>'
        '<c:lvl><c:pt idx="0"><c:v>H1</c:v></c:pt><c:pt idx="1"><c:v>H2</c:v></c:pt>'
        '<c:pt idx="2"><c:v>H1</c:v></c:pt><c:pt idx="3"><c:v>H2</c:v></c:pt></c:lvl>'
        '<c:lvl><c:pt idx="0"><c:v>2023</c:v></c:pt><c:pt idx="2"><c:v>2024</c:v></c:pt></c:lvl>'
        "</c:multiLvlStrCache></c:multiLvlStrRef>"
    )
    plot = "<c:barChart>" + series("Orders", categories, num_cache(1, 2, 3, 4)) + "</c:barChart>"

    chart = read_chart(chart_space(plot))

    assert chart.categories == ["2023 / H1", "2023 / H2", "2024 / H1", "2024 / H2"]


def test_numeric_and_date_categories_read_as_their_format_shows_them() -> None:
    dates = (
        "<c:numRef><c:numCache><c:formatCode>mmm\\-yy</c:formatCode><c:ptCount val='2'/>"
        '<c:pt idx="0"><c:v>44927</c:v></c:pt><c:pt idx="1"><c:v>44958</c:v></c:pt>'
        "</c:numCache></c:numRef>"
    )
    plot = "<c:lineChart>" + series("Visits", dates, num_cache(5, 6)) + "</c:lineChart>"

    chart = read_chart(chart_space(plot))

    assert chart.categories == ["2023-01", "2023-02"]


def test_a_chart_without_series_or_plot_area_is_refused() -> None:
    with pytest.raises(EmptyChartError):
        read_chart(chart_space('<c:barChart><c:barDir val="col"/></c:barChart>'))
    with pytest.raises(ChartReadError):
        read_chart(f'<c:chartSpace xmlns:c="{C}"><c:chart/></c:chartSpace>'.encode())


def bubble_point(index: int, fill: str) -> str:
    return f'<c:dPt><c:idx val="{index}"/><c:spPr>{fill}</c:spPr></c:dPt>'


def solid(colour: str) -> str:
    return f'<a:solidFill><a:srgbClr val="{colour}"/></a:solidFill>'


def bubble_series(name: str, fill: str, points: str, count: int) -> str:
    labels = "".join(
        f'<c:pt idx="{index}"><c:v>Claim {index + 1}</c:v></c:pt>' for index in range(count)
    )
    return (
        f"<c:ser><c:tx><c:v>{name}</c:v></c:tx><c:spPr>{fill}</c:spPr>{points}"
        f"<c:xVal>{num_cache(*range(1, count + 1))}</c:xVal>"
        f"<c:yVal>{num_cache(*(10 * (index + 1) for index in range(count)))}</c:yVal>"
        f"<c:bubbleSize>{num_cache(*([1] * count))}</c:bubbleSize>"
        '<c:extLst><c:ext uri="{02D57815-91ED-43cb-92C2-25804820EDAC}" '
        'xmlns:c15="http://schemas.microsoft.com/office/drawing/2012/chart">'
        f'<c15:datalabelsRange><c15:dlblRangeCache><c:ptCount val="{count}"/>{labels}'
        "</c15:dlblRangeCache></c15:datalabelsRange></c:ext></c:extLst></c:ser>"
    )


def test_a_bubble_chart_that_colours_its_points_apart_says_each_points_colour() -> None:
    gradient = (
        '<a:gradFill><a:gsLst><a:gs pos="0"><a:srgbClr val="1F4E79"/></a:gs>'
        '<a:gs pos="100000"><a:srgbClr val="70AD47"/></a:gs></a:gsLst></a:gradFill>'
    )
    points = (
        bubble_point(1, solid("70AD47"))
        + bubble_point(2, gradient)
        # A point past the series' last is stale formatting and is ignored.
        + bubble_point(7, solid("FF0000"))
    )
    plot = (
        "<c:bubbleChart>" + bubble_series("Recall", solid("1F4E79"), points, 3) + "</c:bubbleChart>"
    )

    chart = read_chart(chart_space(plot))

    assert chart.series[0].point_colours == [
        "dark blue (#1F4E79)",
        "green (#70AD47)",
        "dark blue (#1F4E79) to green (#70AD47)",
    ]
    assert chart.series[0].point_groups == []
    rendered = render_chart(chart)
    assert "points coloured by group; a legend near the chart may name the colours" in rendered
    assert "| Series | Point | Colour | X | Y |" in rendered
    assert "| Recall | Claim 2 | green (#70AD47) | 2 | 20 |" in rendered


def test_a_point_takes_its_group_from_the_series_the_legend_shows_in_its_colour() -> None:
    points = bubble_point(1, solid("70AD47")) + bubble_point(2, solid("70AD47"))
    plot = (
        "<c:bubbleChart>"
        + bubble_series("Recall", solid("1F4E79"), points, 3)
        # Series kept for the legend: named for a group, filled in its colour.
        + bubble_series("Product Alpha", solid("1F4E79"), "", 1)
        + bubble_series("Product Beta", solid("70AD47"), "", 1)
        + "</c:bubbleChart>"
    )

    chart = read_chart(chart_space(plot))

    assert chart.series[0].point_groups == ["Product Alpha", "Product Beta", "Product Beta"]
    rendered = render_chart(chart)
    assert "a legend near the chart" not in rendered
    assert "| Recall | Claim 1 | Product Alpha | dark blue (#1F4E79) | 1 | 10 |" in rendered
    assert "| Recall | Claim 3 | Product Beta | green (#70AD47) | 3 | 30 |" in rendered


def test_points_of_one_colour_say_nothing_of_colour() -> None:
    plot = "<c:bubbleChart>" + bubble_series("Recall", solid("1F4E79"), "", 2) + "</c:bubbleChart>"

    chart = read_chart(chart_space(plot))

    assert chart.series[0].point_colours == []
    assert "Colour" not in render_chart(chart)


@pytest.mark.parametrize(
    ("key", "described"),
    [
        ("1F4E79", "dark blue (#1F4E79)"),
        ("9DC3E6", "light blue (#9DC3E6)"),
        ("7030A0", "purple (#7030A0)"),
        ("808080", "grey (#808080)"),
        ("000000", "black (#000000)"),
        ("accent2 lumMod 75000", "theme colour accent2 lumMod 75000"),
    ],
)
def test_a_colour_is_described_in_words_then_exactly(key: str, described: str) -> None:
    assert describe_colour(key) == described


def plot_layout(target: str = "inner", mode: str = "edge") -> str:
    return (
        f'<c:layout><c:manualLayout><c:layoutTarget val="{target}"/><c:xMode val="{mode}"/>'
        f'<c:yMode val="{mode}"/><c:x val="0.1"/><c:y val="0.2"/><c:w val="0.8"/>'
        '<c:h val="0.6"/></c:manualLayout></c:layout>'
    )


def bar_chart_space(direction: str, orientation: str, layout: str) -> bytes:
    plot = (
        f'<c:barChart><c:barDir val="{direction}"/>'
        + series("Share", str_cache("A", "B", "C"), num_cache(1, 2, 3))
        + "</c:barChart>"
    )
    axis = (
        f'<c:catAx><c:axId val="1"/><c:scaling><c:orientation val="{orientation}"/></c:scaling>'
        "</c:catAx>"
    )
    return (
        f'<c:chartSpace xmlns:c="{C}" xmlns:a="{A}"><c:chart>'
        f"<c:plotArea>{layout}{plot}{axis}</c:plotArea></c:chart></c:chartSpace>"
    ).encode()


def test_a_manual_layout_places_each_category_of_a_bar_chart() -> None:
    bars = read_plot_area(bar_chart_space("bar", "minMax", plot_layout()))
    reversed_bars = read_plot_area(bar_chart_space("bar", "maxMin", plot_layout()))
    columns = read_plot_area(bar_chart_space("col", "minMax", plot_layout()))

    assert bars == PlotArea(0.1, 0.2, 0.8, 0.6, categories_across=False, reversed=False)
    # Horizontal bars are listed from the top, whichever way their axis runs.
    assert [bars.category_at(0.5, y, 3) for y in (0.25, 0.45, 0.75)] == [0, 1, 2]
    assert reversed_bars is not None
    assert [reversed_bars.category_at(0.5, y, 3) for y in (0.25, 0.45, 0.75)] == [0, 1, 2]
    assert columns is not None
    assert [columns.category_at(x, 0.5, 3) for x in (0.15, 0.5, 0.85)] == [0, 1, 2]
    assert bars.category_at(0.5, 0.1, 3) is None


def test_horizontal_bars_are_listed_from_the_top_as_they_are_drawn() -> None:
    drawn_upwards = read_chart(bar_chart_space("bar", "minMax", ""))
    drawn_downwards = read_chart(bar_chart_space("bar", "maxMin", ""))
    columns = read_chart(bar_chart_space("col", "minMax", ""))

    assert drawn_upwards.categories == ["C", "B", "A"]
    assert drawn_upwards.series[0].values == [3, 2, 1]
    assert drawn_downwards.categories == ["A", "B", "C"]
    assert drawn_downwards.series[0].values == [1, 2, 3]
    assert columns.categories == ["A", "B", "C"]


def test_a_series_shorter_than_its_categories_keeps_each_value_with_its_bar() -> None:
    plot = (
        '<c:barChart><c:barDir val="bar"/>'
        + series("Share", str_cache("A", "B", "C"), num_cache(1, 2))
        + "</c:barChart>"
    )

    chart = read_chart(chart_space(plot))

    assert chart.categories == ["C", "B", "A"]
    assert chart.series[0].values == [None, 2, 1]


def test_bars_without_names_are_numbered_from_the_top() -> None:
    plot = (
        '<c:barChart><c:barDir val="bar"/>' + series("Share", "", num_cache(7, 9)) + "</c:barChart>"
    )

    assert read_chart(chart_space(plot)).as_table().rows[1:] == [["1", "9"], ["2", "7"]]


def test_a_plot_laid_out_automatically_or_relative_to_it_has_no_place() -> None:
    assert read_plot_area(bar_chart_space("bar", "minMax", "<c:layout/>")) is None
    assert read_plot_area(bar_chart_space("bar", "minMax", plot_layout(target="outer"))) is None
    assert read_plot_area(bar_chart_space("bar", "minMax", plot_layout(mode="factor"))) is None


def test_a_series_whose_points_all_share_a_colour_of_their_own_is_drawn_in_it() -> None:
    def fill(colour: str) -> str:
        return f'<c:spPr><a:solidFill><a:srgbClr val="{colour}"/></a:solidFill></c:spPr>'

    def series(*points: str) -> str:
        own = "".join(f'<c:dPt><c:idx val="{at}"/>{fill(p)}</c:dPt>' for at, p in enumerate(points))
        values = '<c:pt idx="0"><c:v>4</c:v></c:pt><c:pt idx="1"><c:v>6</c:v></c:pt>'
        return (
            f'<c:ser>{fill("DDEEFF")}{own}<c:val><c:numRef><c:numCache><c:ptCount val="2"/>'
            f"{values}</c:numCache></c:numRef></c:val></c:ser>"
        )

    chart = "".join(
        [series(), series("EF871F", "EF871F"), series("EF871F", "1F4E79"), series("EF871F")]
    )
    payload = (
        '<c:chartSpace xmlns:c="http://schemas.openxmlformats.org/drawingml/2006/chart"'
        ' xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><c:chart><c:plotArea>'
        f"<c:lineChart>{chart}</c:lineChart></c:plotArea></c:chart></c:chartSpace>"
    ).encode()

    assert read_series_colours(payload) == [
        (("DDEEFF",), True),
        (("EF871F",), True),
        (("DDEEFF",), True),
        (("DDEEFF",), True),
    ]
