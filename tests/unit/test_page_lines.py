"""What a page's reading adds is kept; what the file says better, or already, is not."""

from __future__ import annotations

from typing import Any

from kg_processor.application.country_names import countries_named, mentions_country
from kg_processor.application.page_lines import KeptReading, keep_what_adds
from kg_processor.domain.documents import LayoutBlock, ParsedPage
from kg_processor.domain.tables import (
    CALENDAR_HEADING,
    ChartData,
    ChartSeries,
    TableData,
    render_chart,
    render_table,
)


def _page(text: str = "", *, sections: list[str] | None = None, **data: Any) -> ParsedPage:
    """A page of some text, then the chart and table given."""

    blocks = []
    parts = [text] if text else []
    for kind, value in data.items():
        rendered = render_chart(value) if kind == "chart" else render_table(value)
        parts.append(rendered)
        blocks.append(
            LayoutBlock(
                id=kind,
                page_number=1,
                kind=kind,
                text=rendered,
                metadata={kind: value.model_dump(mode="json")},
            )
        )
    markdown = "\n\n".join(parts)
    return ParsedPage(
        page_number=1, markdown=markdown, raw_text=markdown, blocks=blocks, sections=sections or []
    )


def _keep(page: ParsedPage, *lines: str, subject: str = "", document: str = "") -> KeptReading:
    return keep_what_adds(
        subject,
        lines,
        page,
        document_text=f"{document}\n{page.markdown}",
        file_name="orchards 2031.pptx",
    )


def _chart(*names: str, title: str | None = None) -> ChartData:
    values: list[list[float | None]] = [[12, 18, 25, 31], [40, 44, 47, 52]]
    return ChartData(
        chart_type="line",
        title=title,
        categories=["Spring", "Summer", "Autumn", "Winter"],
        series=[ChartSeries(name=name, values=values[at]) for at, name in enumerate(names)],
    )


def test_a_line_the_page_says_in_one_place_is_left_out() -> None:
    page = _page("The ferry sails twice daily in summer\n\nNorth pier\n\nClosed\n\nSouth pier")
    scattered = "The North pier is closed."

    kept = _keep(page, "The ferry sails twice daily in the summer.", scattered, scattered)

    # Its words stand on the page, but nothing there says they belong together.
    assert kept.lines == [scattered]
    assert kept.left_out == {"already_said": 1}


def test_a_miscounted_line_of_an_unnamed_series_gets_the_charts_values() -> None:
    page = _page(chart=_chart("Series 1", "Series 2"))

    kept = _keep(page, "The pear orchards line shows 12, 18, 25, 25 and 31 tonnes.")

    assert kept.lines == [
        "The pear orchards line (Series 1 in the chart data) - "
        "Spring: 12; Summer: 18; Autumn: 25; Winter: 31."
    ]
    assert kept.corrected == 1


def test_a_number_in_a_charts_own_labels_is_not_taken_for_a_value() -> None:
    chart = ChartData(
        chart_type="column",
        categories=["plot 1", "plot\n2", "plot 3", "plot 4"],
        series=[ChartSeries(name="Yield", values=[0, 32, 61, 49])],
        source="native",
    )
    line = "Pear trees show 32 on plot 1, 61 on plot 2 and 49 on plot 3."

    # The empty first plot was passed over, and each value moved one plot up.
    assert _keep(_page(chart=chart), line).lines == [
        "Pear trees - plot 1: 0; plot 2: 32; plot 3: 61; plot 4: 49."
    ]


def test_a_line_read_right_keeps_its_words_and_says_which_series_it_is() -> None:
    line = "Plum orchards yielded 40 in spring, 44 in summer, 47 in autumn and 52 in winter."

    kept = _keep(_page(chart=_chart("Series 1", "Series 2")), line)

    assert kept.lines == [line.removesuffix(".") + " (Series 2 in the chart data)."]


def test_a_line_that_restates_a_named_series_is_left_out() -> None:
    page = _page(chart=_chart("Pears", "Plums", title="Yield by season"))

    kept = _keep(page, "The yield of plums is 40, 44, 47 and 52.")

    assert kept.lines == []
    assert kept.left_out == {"restates_table": 1}


def test_a_line_that_restates_a_tables_row_is_left_out_and_one_with_more_is_kept() -> None:
    table = TableData(
        header_rows=1,
        rows=[["", "May", "June", "July"], ["Ferries", "3", "5", "8"], ["Trams", "7", "9", "11"]],
    )
    more = "Ferries carried 3, 5 and 8 thousand people, against a goal of 6."

    kept = _keep(_page(table=table), "Ferries: 3, 5, 8.", more)

    assert kept.lines == [more]
    assert kept.left_out == {"restates_table": 1}


def test_values_in_no_table_or_only_in_a_picture_are_kept_as_read() -> None:
    line = "The harbour line shows 12, 18, 25, 25 and 31 boats."
    assert _keep(_page(chart=_chart("Harbour", "Lake")), "Gulls: 1, 2, 3.").lines == [
        "Gulls: 1, 2, 3."
    ]

    page = _page(chart=_chart("Series 1", "Series 2"))
    page.blocks[0].metadata["source"] = "vision"
    assert _keep(page, line).lines == [line]


def test_a_place_the_document_never_names_is_not_taken_from_a_picture() -> None:
    page = _page("The ferry plans for the islands, with the dates that are known")
    lines = (
        "The new ferry opens to foot passengers in May in Norway.",
        "Norway has the longest crossing of all.",
    )

    kept = _keep(page, *lines, subject="Norway")
    assert kept.lines == ["The new ferry opens to foot passengers in May."]
    assert kept.left_out == {"place_not_in_document": 1}
    assert kept.subject is None

    named = _keep(page, *lines, subject="Norway", document="ferries_NO_final")
    assert named.lines == list(lines)
    assert named.subject == "Norway"


def test_a_place_is_not_doubted_in_a_document_in_another_language() -> None:
    page = _page("Les vergers et les jardins de la région, en Allemagne et ailleurs")
    line = "The orchards in Germany open to visitors in the spring."

    assert _keep(page, line, subject="Germany").lines == [line]


def test_a_page_of_flags_keeps_its_places() -> None:
    lines = ("Norway opens in May.", "Chile opens in June.", "Japan opens in July.")

    assert _keep(_page("Openings"), *lines).lines == list(lines)


def test_what_the_parser_dated_from_a_calendar_is_not_dated_again() -> None:
    page = _page(f"{CALENDAR_HEADING}\n- Prune the pear trees: mark at March\n\nOther")

    kept = _keep(
        page, "The pear trees are pruned (prune) in April.", "Pear trees need a ladder to prune."
    )

    assert kept.lines == ["Pear trees need a ladder to prune."]
    assert kept.left_out == {"dated_by_parser": 1}


def test_a_date_told_only_by_a_markers_place_is_not_kept() -> None:
    page = _page(
        "Ferry trials\n| 2031 | 2031 | 2032 | 2032 |\n| H1 | H2 | H1 | H2 |\n"
        "Harbour survey, reported 14 March 2032\nSlope test"
    )

    kept = _keep(
        page,
        "The slope test runs from H2 2031 to H1 2032 on the northern slope.",
        "The report on the harbour survey is due in Mar 2032 for all three ferries.",
        "The slope test stands in the row of the northern slope.",
        "Passengers rose from 410 in H1 2031 to 520 in H2 2031 and 610 in H1 2032.",
    )

    assert kept.left_out["dated_by_eye"] == 1
    assert len(kept.lines) == 3
    # Without a row of dates there is no place to read one from: the year is in the heading.
    plain = _page("Plan for 2032\nHarvest starts in June")
    assert _keep(plain, "The harvest of the plan starts in June 2032 on every slope.").lines


def test_a_long_form_the_document_never_gives_is_taken_out() -> None:
    page = _page("QRS up 12%\nWater board (WB) approval pending")

    kept = _keep(
        page,
        "The growers rate the quick response scheme (QRS) higher than in spring.",
        "The QRS (Quiet River Survey) reached every orchard on the slope.",
        "The plan waits for the water board (WB) and its spring meeting.",
    )

    assert kept.lines == [
        "The growers rate the QRS higher than in spring.",
        "The QRS reached every orchard on the slope.",
        "The plan waits for the water board (WB) and its spring meeting.",
    ]


def test_a_subject_is_kept_only_when_nothing_else_says_it() -> None:
    page = _page("Yield by season", sections=["Island orchards"])

    assert _keep(page, subject="Mainland growers").subject == "Mainland growers"
    for known in ("Yield by season", "Orchards 2031", "Island orchards", "not shown", ""):
        assert _keep(page, subject=known).subject is None


def test_a_country_is_named_in_words_and_mentioned_in_any_way() -> None:
    assert countries_named("IN the US, Norway and Schweiz") == {
        "NO": ["Norway"],
        "CH": ["Schweiz"],
    }
    for text in ("harvest_NO2.pptx", "the Norwegian coast", "norge", "NOR"):
        assert mentions_country(text, "NO")
    assert not mentions_country("no ferry, a NOTE", "NO")
