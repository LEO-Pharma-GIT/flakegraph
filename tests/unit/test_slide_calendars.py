# SPDX-License-Identifier: Apache-2.0
"""What stands on a slide's calendar table, and when."""

from __future__ import annotations

from kg_processor.adapters.ocr.slide_calendars import CalendarShape, calendar_lines

COLUMNS = [float(at * 10) for at in range(15)]
ROWS = [0.0, 10.0, 20.0, 100.0]
YEARS = ["2031"] * 12 + ["2032"] * 2
MONTHS = list("JFMAMJJASONDJF")
CELLS = [YEARS, MONTHS, [""] * 14]


def _mark(left: float, top: float) -> CalendarShape:
    return CalendarShape((left, top, left + 6, top + 6), filled=True)


def _words(left: float, top: float, right: float, text: str) -> CalendarShape:
    return CalendarShape((left, top, right, top + 6), text)


def test_a_mark_takes_the_month_it_stands_in_and_the_words_beside_it() -> None:
    lines = calendar_lines(
        COLUMNS,
        ROWS,
        CELLS,
        [
            _mark(82, 40),
            _words(40, 40, 80, "Harbour opens"),
            _mark(132, 60),
            _words(90, 60, 130, "Ferry\ntrial"),
        ],
    )
    assert lines == ["Harbour opens: mark at Sep 2031", "Ferry trial: mark at Feb 2032"]


def test_a_bar_runs_from_its_first_month_to_its_last() -> None:
    bar = CalendarShape((21, 30, 79, 38), "Dredging", filled=True)
    assert calendar_lines(COLUMNS, ROWS, CELLS, [bar]) == [
        "Dredging: bar from Mar 2031 to Aug 2031"
    ]


def test_a_mark_between_two_labels_equally_near_names_both() -> None:
    lines = calendar_lines(
        COLUMNS,
        ROWS,
        CELLS,
        [_mark(82, 40), _words(40, 40, 81, "Harbour opens"), _words(89, 40, 130, "Tolls begin")],
    )
    assert lines == ['between "Harbour opens" and "Tolls begin": mark at Sep 2031']


def test_words_alone_a_line_across_and_a_mark_without_words_get_no_date() -> None:
    today = CalendarShape((50, 20, 51, 100), filled=True)
    panel = CalendarShape((0, 20, 140, 100), filled=True)
    assert (
        calendar_lines(COLUMNS, ROWS, CELLS, [_words(40, 40, 80, "To be decided"), today, panel])
        == []
    )
    assert calendar_lines(COLUMNS, ROWS, CELLS, [_mark(82, 40)]) == []


def test_columns_before_the_quarters_are_not_part_of_the_calendar() -> None:
    columns = [0.0, *(float(30 + at * 10) for at in range(5))]
    cells = [
        ["Region", "Q1", "Q2", "Q3", "Q4"],
        ["North", "", "", "", ""],
        ["South", "", "", "", ""],
    ]
    bar = CalendarShape((51, 23, 69, 27), "Survey", filled=True)
    assert calendar_lines(columns, [0, 10, 20, 30], cells, [bar]) == [
        "Survey: bar from Q3 to Q4 (the end of the calendar)"
    ]


def test_a_table_that_is_no_calendar_or_whose_letters_could_be_any_months_has_no_dates() -> None:
    bar = CalendarShape((11, 12, 29, 18), "Survey", filled=True)
    assert calendar_lines([0, 11, 22, 33, 44], [0, 10, 20], [["A", "B", "C", "D"]], [bar]) == []
    assert calendar_lines([0, 10, 20, 30], [0, 10, 20], [["Q1", "Q2", "Q3"]], [bar]) == []


def test_only_what_can_be_read_one_way_is_dated() -> None:
    def dated(*shapes: CalendarShape) -> list[str]:
        return calendar_lines(COLUMNS, ROWS, CELLS, shapes)

    box = CalendarShape((21, 30, 45, 42), "Permit granted", filled=True)
    assert dated(box) == []  # as wide as its words
    assert dated(CalendarShape(box.box, box.text, filled=True, arrow=True)) == [
        "Permit granted: bar from Mar 2031 to May 2031"
    ]
    callout = CalendarShape((21, 30, 79, 38), "See annex", filled=True, callout=True)
    assert dated(callout) == []
    # Between a start and an end, its own date, a legend, another mark nearer.
    assert dated(_mark(32, 40), _words(39, 40, 71, "Dredging"), _mark(72, 40)) == []
    assert dated(_mark(82, 40), _words(40, 40, 80, "Opens Q3 2031")) == []
    assert dated(_words(0, 40, 30, "Legend:"), _mark(32, 40), _words(40, 40, 70, "Planned")) == []
    assert dated(_mark(82, 40), _mark(90, 40), _words(40, 40, 80, "Harbour opens")) == [
        "Harbour opens: mark at Sep 2031"
    ]


def test_a_bar_up_to_the_calendars_edge_may_go_on() -> None:
    bar = CalendarShape((101, 30, 140, 38), "Dredging", filled=True)
    assert calendar_lines(COLUMNS, ROWS, CELLS, [bar]) == [
        "Dredging: bar from Nov 2031 to Feb 2032 (the end of the calendar)"
    ]


def test_a_heading_it_does_not_know_still_ends_the_calendar() -> None:
    columns = [float(at * 10) for at in range(7)]
    bar = CalendarShape((21, 30, 49, 34), "Survey", filled=True)
    early = CalendarShape((1, 40, 19, 44), "Permits", filled=True)
    cells = [["2031"] * 6, ["Jul-Aug", "Sep", "Oct", "Nov", "Dec", "Jän"], [""] * 6]
    late = CalendarShape((21, 50, 59, 54), "Tender", filled=True)
    assert calendar_lines(columns, [0, 10, 20, 100], cells, [bar, early, late]) == [
        "Survey: bar from Oct 2031 to Dec 2031",
        "Permits: bar from Jul-Aug 2031 to Sep 2031",
        "Tender: bar from Oct 2031 to Jän 2031 (the end of the calendar)",
    ]


def test_words_of_a_box_a_numbered_mark_and_what_hangs_past_the_edge_are_not_dated() -> None:
    def dated(*shapes: CalendarShape) -> list[str]:
        return calendar_lines(COLUMNS, ROWS, CELLS, shapes)

    box = CalendarShape((40, 38, 80, 48), "", filled=True)
    assert dated(_mark(82, 40), _words(40, 40, 80, "Unit one"), box) == []
    numbered = CalendarShape((82, 40, 88, 46), "2", filled=True)
    assert dated(numbered, _words(40, 40, 80, "Harbour opens")) == []
    tag = CalendarShape((115, 90, 150, 96), "Coastal region", filled=True)
    assert dated(tag) == []


def test_words_under_a_mark_are_that_marks_and_a_photo_is_no_mark() -> None:
    def dated(*shapes: CalendarShape) -> list[str]:
        return calendar_lines(COLUMNS, ROWS, CELLS, shapes)

    # Two marks, each with its words below: the second is level with the first one's words.
    first, second = _mark(42, 40), _mark(72, 48)
    words = (_words(30, 48, 66, "Talks open"), _words(66, 56, 90, "Ruling"))
    assert dated(first, second, *words) == []
    photo = CalendarShape((60, 30, 75, 50), picture=True)
    assert dated(photo, _words(30, 38, 58, "Poster")) == []


def test_a_legend_without_a_title_is_not_dated() -> None:
    legend = [
        _mark(82, 40),
        _words(90, 40, 120, "Planned"),
        _mark(82, 50),
        _words(90, 50, 120, "Done!"),
    ]
    assert calendar_lines(COLUMNS, ROWS, CELLS, legend) == []


def test_a_scale_with_years_left_out_gives_no_dates() -> None:
    cells = [["2001", "...", "2009", "2010", "2011"], [""] * 5]
    bar = CalendarShape((21, 30, 49, 34), "Survey", filled=True)
    columns = [float(at * 10) for at in range(6)]
    assert calendar_lines(columns, [0, 10, 100], cells, [bar]) == []


def test_the_key_under_a_calendar_of_headings_alone_is_not_dated() -> None:
    bar = CalendarShape((21, 30, 79, 38), "Dredging", filled=True)
    key = [
        CalendarShape((21, 90, 49, 96), "Planned", filled=True),
        CalendarShape((51, 90, 79, 96), "Under way", filled=True),
    ]
    assert calendar_lines(COLUMNS, [0, 10, 20], CELLS[:2], [bar, *key]) == [
        "Dredging: bar from Mar 2031 to Aug 2031"
    ]
