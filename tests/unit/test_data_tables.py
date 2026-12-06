# SPDX-License-Identifier: Apache-2.0
"""Data files read as data tables: which sheets are records, and what they mean."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, cast
from zipfile import ZipFile

import pyarrow.parquet as pq
import pytest

from kg_processor.adapters.files.local import LocalFileSource
from kg_processor.adapters.ocr.builtin_text import BuiltinTextOcrProvider
from kg_processor.adapters.writers.local_artifacts import _write_snapshot
from kg_processor.adapters.writers.snowflake_direct import (
    _FILE_BATCH_DELETE_ORDER,
    build_snowflake_rows,
)
from kg_processor.application import document_normalization
from kg_processor.application.data_tables import SheetGrid, column_profile, read_data_tables
from kg_processor.application.document_normalization import (
    data_column_rows,
    data_table_rows,
    data_value_rows,
)
from kg_processor.domain.data_tables import DataColumn, DataTable, DataValue
from kg_processor.domain.documents import InputFile, ParsedDocument
from kg_processor.domain.finalization import DatasetTableManifest, GraphDatasetManifest
from kg_processor.domain.graph import GraphWriteBatch
from kg_processor.ports.ocr import OcrOptions

_REGIONS = {"1": "North", "2": "South", "3": "East"}
_ROLES = {"1": "Nurse", "2": "Pharmacist"}


def _survey(rows: int, *, extra_columns: int = 0, seed: int = 7) -> list[list[str]]:
    """A respondent-level survey sheet: coded answers, a count and ticked options."""

    generator = random.Random(seed)
    header = ["resp_id", "region", "role", "visits", "Q5_alpha", "Q5_beta", "weight"]
    header += [f"X{index}_score" for index in range(extra_columns)]
    body = []
    for row in range(rows):
        cells = [
            str(1000 + row),
            generator.choice(list(_REGIONS)),
            generator.choice(list(_ROLES)),
            str(generator.randint(0, 40)),
            generator.choice(["1", ""]),
            generator.choice(["1", ""]),
            f"{generator.uniform(0.5, 1.5):.3f}",
        ]
        cells += [str(generator.randint(0, 900)) for _ in range(extra_columns)]
        body.append(cells)
    return [header, *body]


def _codebook() -> list[list[str]]:
    rows = [["Variable", "Value", "Value label", "Question"]]
    rows += [
        ["region", code, label, "Which region do you work in?"] for code, label in _REGIONS.items()
    ]
    rows += [["role", code, label, "What is your role?"] for code, label in _ROLES.items()]
    rows += [
        ["visits", "", "", "How many visits did you make last month?"],
        ["Q5_alpha", "1", "Product Alpha", "Which products do you recommend?"],
        ["Q5_beta", "1", "Product Beta", "Which products do you recommend?"],
    ]
    return rows


def test_a_survey_sheet_is_a_data_table_its_codebook_explains() -> None:
    read = read_data_tables(
        [SheetGrid("Data", 1, _survey(60)), SheetGrid("Codebook", 2, _codebook())],
        "survey.xlsx",
    )

    [table] = read.tables
    assert (table.name, table.row_count, table.codebook) == ("Data", 60, "Codebook")
    columns = {column.name: column for column in table.columns}
    assert columns["resp_id"].role == "identifier"
    assert columns["region"].role == "dimension"
    assert columns["region"].value_labels == _REGIONS
    assert columns["region"].question == "Which region do you work in?"
    assert columns["visits"].role == "measure"
    assert columns["visits"].question == "How many visits did you make last month?"
    assert columns["Q5_alpha"].role == "flag"
    assert columns["Q5_alpha"].label == "Product Alpha"
    # Options of one question form its group.
    assert (
        columns["Q5_alpha"].group == columns["Q5_beta"].group == "Which products do you recommend?"
    )
    assert columns["weight"].role == "weight"
    assert columns["region"].values[:1] in ([1.0], [2.0], [3.0])
    assert columns["Q5_alpha"].values.count(None) > 0
    # A small table keeps its page: its rows are still read.
    assert not table.described
    assert read.pages == {}


def test_a_large_numeric_table_reads_as_its_description() -> None:
    read = read_data_tables(
        [
            SheetGrid("Data", 1, _survey(400, extra_columns=30)),
            SheetGrid("Codebook", 2, _codebook()),
        ],
        "survey.xlsx",
    )

    [table] = read.tables
    assert table.described
    description = read.pages[1]
    assert "400 rows" in description
    assert "region" in description and "1 = North" in description
    assert "Which products do you recommend?" in description
    # The codebook's own page says what it is instead of its rows.
    assert read.pages[2].startswith("Codebook of the data table")


def test_free_text_beside_records_is_a_text_column_and_prose_is_not_a_table() -> None:
    quote = "I would recommend it to every colleague because it worked for my patients."
    quotes = [["Respondent", "Country", "Quote"]]
    quotes += [[f"R{index}", "North", quote] for index in range(40)]
    notes = [["Topic", "Note"]] + [[f"T{index}", quote] for index in range(40)]

    read = read_data_tables(
        [SheetGrid("Quotes", 1, quotes), SheetGrid("Notes", 2, notes)], "mixed.xlsx"
    )

    # Quotes are records - one per respondent - with a free-text column; a
    # sheet that is half prose is notes.
    [table] = read.tables
    assert table.name == "Quotes"
    assert [column.role for column in table.columns][2] == "text"
    assert not table.described


def test_a_layout_with_scattered_cells_is_not_a_data_table() -> None:
    rows = _survey(40)
    for index, row in enumerate(rows[1:], start=1):
        if index % 5 == 0:
            row.extend(["", "", "note", "total"])

    read = read_data_tables([SheetGrid("Report", 1, rows)], "report.xlsx")

    assert read.tables == []


def test_title_rows_above_the_header_are_skipped() -> None:
    rows = [["Monthly visits"], ["Exported 2024"], *_survey(30)]

    [table] = read_data_tables([SheetGrid("Data", 1, rows)], "visits.xlsx").tables

    assert [column.name for column in table.columns][:3] == ["resp_id", "region", "role"]
    assert table.row_count == 30


def test_columns_group_by_the_shortest_stem_a_few_share() -> None:
    header = [
        f"GRID_Q{question}_{option}" for question in range(1, 30) for option in ("a", "b", "c")
    ]
    rows = [header, *[["1"] * len(header) for _ in range(25)]]

    [table] = read_data_tables([SheetGrid("Data", 1, rows)], "grid.xlsx").tables

    groups = {column.group for column in table.columns}
    assert "GRID_Q1" in groups and "GRID" not in groups


def test_a_semicolon_csv_is_read_as_a_data_table(tmp_path: Path) -> None:
    path = tmp_path / "visits.csv"
    path.write_text("\n".join(";".join(row) for row in _survey(30)) + "\n")

    parsed = BuiltinTextOcrProvider().parse(LocalFileSource(path).list_files()[0], OcrOptions())

    [table] = parsed.data_tables
    assert (table.name, table.row_count, len(table.columns)) == ("visits", 30, 7)
    assert parsed.pages[0].markdown.startswith("resp_id | region")


def test_a_workbook_keeps_its_sheet_names_and_reads_the_codebook(tmp_path: Path) -> None:
    workbook = tmp_path / "survey.xlsx"
    _write_workbook(workbook, {"Answers": _survey(400, extra_columns=30), "Codes": _codebook()})

    parsed = BuiltinTextOcrProvider().parse(LocalFileSource(workbook).list_files()[0], OcrOptions())

    [table] = parsed.data_tables
    assert (table.name, table.sheet, table.page_number, table.codebook) == (
        "Answers",
        "Answers",
        1,
        "Codes",
    )
    assert parsed.pages[0].markdown.startswith('Data table "Answers" in survey.xlsx')
    assert parsed.pages[1].markdown.startswith("Codebook of the data table")


def test_rows_carry_each_column_with_its_profile_and_values_apart(tmp_path: Path) -> None:
    path = tmp_path / "visits.csv"
    path.write_text("\n".join(",".join(row) for row in _survey(30)) + "\n")
    file = LocalFileSource(path).list_files()[0]
    parsed = BuiltinTextOcrProvider().parse(file, OcrOptions())

    [table_row] = data_table_rows("g1", file, parsed)
    columns = data_column_rows("g1", file, parsed)
    values = data_value_rows("g1", file, parsed)

    assert table_row["document_id"] == file.id
    assert (table_row["row_count"], table_row["column_count"]) == (30, 7)
    assert {row["table_id"] for row in columns} == {table_row["id"]}
    region = next(row for row in columns if row["name"] == "region")
    profile = json.loads(region["profile_json"])
    assert profile["answered"] == 30 and profile["distinct"] <= 3
    assert {code for code, _ in profile["top"]} <= set(_REGIONS)
    # One segment per column for a table this short, holding every row.
    [region_values] = [row for row in values if row["column_id"] == region["id"]]
    assert (region_values["row_start"], region_values["row_count"]) == (0, 30)
    assert len(json.loads(region_values["values_json"])) == 30
    batch = GraphWriteBatch(
        graph_id="g1",
        documents=[],
        pages=[],
        chunks=[],
        nodes=[],
        edges=[],
        evidence=[],
        entity_sources=[],
        communities=[],
        community_findings=[],
        run_report={},
        data_tables=[table_row],
        data_columns=columns,
        data_values=values,
    )
    rows = build_snowflake_rows(batch)
    assert rows["KG_DATA_TABLE"][0]["ID"] == table_row["id"]
    assert len(rows["KG_DATA_COLUMN"]) == 7
    assert len(rows["KG_DATA_VALUE"]) == 7
    assert ("KG_DATA_VALUE", "FILE_ID") in _FILE_BATCH_DELETE_ORDER


def test_a_long_column_is_stored_in_segments(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(document_normalization, "DATA_VALUE_SEGMENT_ROWS", 25)
    file = InputFile(
        id="f1",
        path=Path("long.csv"),
        source_uri="file:///long.csv",
        checksum="c",
        mime_type="text/csv",
        size_bytes=1,
    )
    values: list[DataValue] = [float(row) if row % 7 else None for row in range(60)]
    column = DataColumn(position=0, name="visits", type="number", role="measure", values=values)
    parsed = ParsedDocument(
        file_id="f1",
        checksum="c",
        source_uri="file:///long.csv",
        mime_type="text/csv",
        pages=[],
        data_tables=[DataTable(name="t", page_number=1, row_count=60, columns=[column])],
    )

    segments = data_value_rows("g1", file, parsed)

    assert [(row["segment"], row["row_start"], row["row_count"]) for row in segments] == [
        (0, 0, 25),
        (1, 25, 25),
        (2, 50, 10),
    ]
    stitched = [value for row in segments for value in json.loads(row["values_json"])]
    assert stitched == values
    assert len({row["id"] for row in segments}) == 3


def test_a_profile_says_what_a_column_holds() -> None:
    profile = column_profile([1.0, 0.0, None, 1.0, "n/a", 4.0])

    assert profile == {
        "answered": 5,
        "numbers": 4,
        "distinct": 4,
        "zeros": True,
        "min": 0.0,
        "max": 4.0,
        "mean": 1.5,
        "top": [["1", 2], ["0", 1], ["n/a", 1], ["4", 1]],
    }
    assert column_profile([None, None])["answered"] == 0


def test_local_artifacts_keep_values_in_small_row_groups(tmp_path: Path) -> None:
    path = tmp_path / "visits.csv"
    path.write_text("\n".join(",".join(row) for row in _survey(30, extra_columns=40)) + "\n")
    file = LocalFileSource(path).list_files()[0]
    parsed = BuiltinTextOcrProvider().parse(file, OcrOptions())
    values = data_value_rows("g1", file, parsed)
    output = tmp_path / "graph"
    output.mkdir()

    _write_snapshot(
        output,
        GraphWriteBatch(
            graph_id="g1",
            documents=[],
            pages=[],
            chunks=[],
            nodes=[],
            edges=[],
            evidence=[],
            entity_sources=[],
            communities=[],
            community_findings=[],
            run_report={},
            data_tables=data_table_rows("g1", file, parsed),
            data_columns=data_column_rows("g1", file, parsed),
            data_values=values,
        ),
    )

    stored = cast(Any, pq).ParquetFile(output / "data_values.parquet")
    assert stored.metadata.num_rows == len(values) == 47
    assert stored.metadata.num_row_groups == 3


_WORKSHEET = "http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet"


def _write_workbook(
    path: Path,
    sheets: dict[str, list[list[str]]],
    *,
    styles: str | None = None,
    styled: dict[tuple[str, int, int], int] | None = None,
) -> None:
    """Write a minimal workbook; ``styled`` gives (sheet, row, column) cells a style index."""

    def column(index: int) -> str:
        letters = ""
        index += 1
        while index:
            index, remainder = divmod(index - 1, 26)
            letters = chr(ord("A") + remainder) + letters
        return letters

    def cell(reference: str, text: str, style: int | None = None) -> str:
        if text and text.replace(".", "", 1).isdigit():
            styled_attribute = f' s="{style}"' if style is not None else ""
            return f'<c r="{reference}"{styled_attribute}><v>{text}</v></c>'
        return f'<c r="{reference}" t="inlineStr"><is><t>{text}</t></is></c>'

    names = list(sheets)
    with ZipFile(path, "w") as archive:
        archive.writestr(
            "xl/workbook.xml",
            '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets>'
            + "".join(
                f'<sheet name="{name}" sheetId="{index}" r:id="r{index}"/>'
                for index, name in enumerate(names, start=1)
            )
            + "</sheets></workbook>",
        )
        archive.writestr(
            "xl/_rels/workbook.xml.rels",
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            + "".join(
                f'<Relationship Id="r{index}" Type="{_WORKSHEET}" '
                f'Target="worksheets/sheet{index}.xml"/>'
                for index in range(1, len(names) + 1)
            )
            + "</Relationships>",
        )
        if styles is not None:
            archive.writestr("xl/styles.xml", styles)
        for index, name in enumerate(names, start=1):
            rows = "".join(
                f'<row r="{number}">'
                + "".join(
                    cell(
                        f"{column(position)}{number}",
                        text,
                        (styled or {}).get((name, number, position)),
                    )
                    for position, text in enumerate(row)
                    if text
                )
                + "</row>"
                for number, row in enumerate(sheets[name], start=1)
            )
            archive.writestr(
                f"xl/worksheets/sheet{index}.xml",
                '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
                f"<sheetData>{rows}</sheetData></worksheet>",
            )


def test_a_variable_whose_labels_sit_in_another_column_keeps_them() -> None:
    rows = [["Variable", "Value", "Value label", "Note"]]
    rows += [["region", code, label, "Region"] for code, label in _REGIONS.items()]
    rows += [["role", code, label, "Role"] for code, label in _ROLES.items()]
    # This codebook writes the visit's labels where the others write a note.
    rows += [["visits", "1", "", "first wave"], ["visits", "2", "", "second wave"]]

    [table] = read_data_tables(
        [SheetGrid("Data", 1, _survey(30)), SheetGrid("Codes", 2, rows)], "s.xlsx"
    ).tables

    visits = next(column for column in table.columns if column.name == "visits")
    assert visits.value_labels == {"1": "first wave", "2": "second wave"}
    region = next(column for column in table.columns if column.name == "region")
    assert region.value_labels == _REGIONS and region.label == "Region"


def _parse_csv(tmp_path: Path, name: str, lines: list[str]) -> ParsedDocument:
    path = tmp_path / name
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return BuiltinTextOcrProvider().parse(LocalFileSource(path).list_files()[0], OcrOptions())


def _types(parsed: ParsedDocument) -> dict[str, tuple[str, str]]:
    [table] = parsed.data_tables
    return {column.name: (column.type, column.role) for column in table.columns}


def test_numbers_are_read_as_people_write_them(tmp_path: Path) -> None:
    lines = ["invoice_no;region;amount;discount;fee;share"]
    lines += [
        f"INV-{row};{['North', 'South'][row % 2]};1.234,{row % 90 + 10};"
        f"{row % 9},5;€{row}.40;{row % 50}%"
        for row in range(30)
    ]

    parsed = _parse_csv(tmp_path, "ledger.csv", lines)

    [table] = parsed.data_tables
    columns = {column.name: column for column in table.columns}
    assert columns["amount"].values[0] == 1234.1
    assert columns["discount"].values[1] == 1.5
    assert columns["fee"].values[3] == 3.4
    assert columns["share"].values[7] == 7.0
    assert columns["invoice_no"].role == "identifier"


def test_missing_markers_are_blanks_and_codes_keep_their_text(tmp_path: Path) -> None:
    lines = ["id,zip,order,result,unit_kg"]
    lines += [
        f"{row},{row % 90 + 1000:05d},{10**19 + row},"
        f"{'NA' if row % 10 == 0 else ('<0.05' if row % 7 == 0 else row * 1.5)},{row % 5 + 1}"
        for row in range(40)
    ]

    parsed = _parse_csv(tmp_path, "lab.csv", lines)

    [table] = parsed.data_tables
    columns = {column.name: column for column in table.columns}
    assert columns["zip"].type == "text" and columns["zip"].values[0] == "01000"
    assert len(set(columns["order"].values)) == 40
    assert columns["result"].type == "number"
    assert columns["result"].values[0] is None and columns["result"].values[7] is None
    # Named with a unit, five whole values are a quantity, not codes.
    assert columns["unit_kg"].role == "measure"


def test_dates_are_typed_whichever_way_they_are_written(tmp_path: Path) -> None:
    lines = ["visit,iso,dotted,us,stamp"]
    lines += [
        f"V{row},2024-03-{row % 28 + 1:02d},{row % 28 + 1:02d}.03.2024,"
        f"03/{row % 28 + 1:02d}/2024,2024-03-01 {row % 24:02d}:15"
        for row in range(30)
    ]

    types = _types(_parse_csv(tmp_path, "visits.csv", lines))
    parsed = _parse_csv(tmp_path, "visits.csv", lines)

    assert {name: kind for name, (kind, _) in types.items()} == {
        "visit": "text",
        "iso": "date",
        "dotted": "date",
        "us": "date",
        "stamp": "date",
    }
    columns = {column.name: column for column in parsed.data_tables[0].columns}
    # Month first: the second part runs past 12.
    assert columns["us"].values[20] == "2024-03-21"
    assert columns["dotted"].values[1] == "2024-03-02"
    assert columns["stamp"].values[2] == "2024-03-01T02:15:00"
    assert columns["iso"].role == "dimension"


def test_the_csv_delimiter_is_the_one_that_splits_records_evenly(tmp_path: Path) -> None:
    decimal = ["time;temperature;pressure"] + [
        f"{row},5;{row % 9 + 15},3;1016,{row % 9}" for row in range(30)
    ]
    quoted = ["id,amount,note"] + [f'{row},{row * 3},"line one\nline two"' for row in range(30)]

    semicolons = _parse_csv(tmp_path, "sensors.csv", decimal)
    multiline = _parse_csv(tmp_path, "notes.csv", quoted)

    assert _types(semicolons)["temperature"] == ("number", "measure")
    [table] = multiline.data_tables
    assert table.row_count == 30
    assert table.columns[2].values[0] == "line one\nline two"


def test_the_header_is_the_row_whose_records_pass() -> None:
    body = _survey(30)
    titled = [["Report:", "Quarterly sales"], ["Exported:", "2024-04-01"], *body]
    years = [["country", "2019", "2020", "2021"]] + [
        [f"Country {row}", str(row), str(row * 2), str(row * 3)] for row in range(30)
    ]
    repeated = [["date", "value", "value", "note"]] + [
        [f"2024-03-{row % 28 + 1:02d}", str(row), str(row * 2), "ok"] for row in range(30)
    ]
    unnamed = [["", "height", "group"]] + [[str(row), str(row + 150), "a"] for row in range(30)]

    read = read_data_tables(
        [
            SheetGrid("Titled", 1, titled),
            SheetGrid("Years", 2, years),
            SheetGrid("Repeated", 3, repeated),
            SheetGrid("Unnamed", 4, unnamed),
        ],
        "sheets.xlsx",
    )

    names = {table.name: [column.name for column in table.columns] for table in read.tables}
    assert names["Titled"][:2] == ["resp_id", "region"]
    assert names["Years"] == ["country", "2019", "2020", "2021"]
    assert names["Repeated"] == ["date", "value", "value (2)", "note"]
    assert names["Unnamed"] == ["column 1", "height", "group"]


def test_a_report_with_totals_or_block_labels_is_not_a_data_table() -> None:
    totals = [["area", "sales", "units"]] + [
        [f"Area {row}", str(row * 10), str(row)] for row in range(25)
    ]
    totals.append(["Total", "3000", "300"])
    blocks = [["product", "month", "sales"]]
    for block in ("Alpha", "Beta", "Gamma"):
        blocks.append([block, "", ""])
        blocks += [["", f"2024-{month:02d}", str(month * 7)] for month in range(1, 10)]

    read = read_data_tables(
        [SheetGrid("Totals", 1, totals), SheetGrid("Blocks", 2, blocks)], "report.xlsx"
    )

    assert read.tables == []


def test_a_long_table_of_records_is_not_taken_for_a_codebook() -> None:
    wide = [["timestamp", "temp", "humidity", "pressure"]]
    long = [["timestamp", "variable", "value"]]
    for row in range(40):
        stamp = f"2024-03-01 {row // 4:02d}:{row % 4 * 15:02d}"
        values = [f"{20 + row % 5}.5", f"{40 + row % 7}.1", f"{1010 + row % 3}.2"]
        wide.append([stamp, *values])
        long += [
            [stamp, name, value]
            for name, value in zip(("temp", "humidity", "pressure"), values, strict=True)
        ]

    read = read_data_tables(
        [SheetGrid("Wide", 1, wide), SheetGrid("Long", 2, long)], "sensors.xlsx"
    )

    assert [table.name for table in read.tables] == ["Wide", "Long"]
    wide_table = read.tables[0]
    assert wide_table.codebook is None
    assert {column.name: column.role for column in wide_table.columns}["temp"] == "measure"


@pytest.mark.parametrize(
    ("name", "role"),
    [
        ("weight", "weight"),
        ("final_weight", "weight"),
        ("wgt_w2", "weight"),
        ("birth_weight", "measure"),
        ("sample_weight_g", "measure"),
        ("weight_kg", "measure"),
    ],
)
def test_only_a_column_named_as_a_survey_weight_weights_rows(name: str, role: str) -> None:
    rows = [["resp", name]] + [[f"R{row}", f"{0.6 + (row % 9) / 10:.2f}"] for row in range(30)]

    [table] = read_data_tables([SheetGrid("Data", 1, rows)], "w.xlsx").tables

    assert table.columns[1].role == role


@pytest.mark.parametrize(
    ("name", "role"),
    [("sample_id", "identifier"), ("Use case", "dimension"), ("Medical record", "dimension")],
)
def test_identifier_names_are_names_of_identifiers(name: str, role: str) -> None:
    rows = [["group", name]] + [[f"G{row % 3}", f"V{row % 4}"] for row in range(30)]

    [table] = read_data_tables([SheetGrid("Data", 1, rows)], "ids.xlsx").tables

    assert table.columns[1].role == role


_STYLES = (
    '<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
    '<numFmts count="1"><numFmt numFmtId="164" formatCode="dd/mm/yyyy\\ hh:mm"/></numFmts>'
    '<cellXfs count="3"><xf numFmtId="0"/><xf numFmtId="14"/><xf numFmtId="164"/></cellXfs>'
    "</styleSheet>"
)


def test_a_cell_formatted_as_a_date_reads_as_its_date(tmp_path: Path) -> None:
    rows = [["visit", "visited", "logged", "minutes"]]
    # 45292 is 2024-01-01; .5 of a day is noon.
    rows += [[f"V{row}", str(45292 + row), f"{45292 + row}.5", str(row + 5)] for row in range(30)]
    styled = {("Visits", row + 2, 1): 1 for row in range(30)}
    styled.update({("Visits", row + 2, 2): 2 for row in range(30)})
    workbook = tmp_path / "visits.xlsx"
    _write_workbook(workbook, {"Visits": rows}, styles=_STYLES, styled=styled)

    parsed = BuiltinTextOcrProvider().parse(LocalFileSource(workbook).list_files()[0], OcrOptions())

    [table] = parsed.data_tables
    columns = {column.name: column for column in table.columns}
    assert columns["visited"].type == "date"
    assert columns["visited"].values[:2] == ["2024-01-01", "2024-01-02"]
    assert columns["logged"].values[0] == "2024-01-01T12:00:00"
    assert columns["minutes"].type == "number"
    assert "2024-01-01" in parsed.pages[0].markdown


def test_a_manifest_published_before_data_tables_reads_them_as_empty() -> None:
    manifest = GraphDatasetManifest(
        run_id="r",
        graph_id="g",
        engine="spark",
        tables={"documents": DatasetTableManifest(name="documents", row_count=0)},
    )

    assert manifest.table("data_values").row_count == 0
    with pytest.raises(ValueError, match="missing table 'nodes'"):
        manifest.table("nodes")


def test_verification_cases_for_codes_headers_and_layouts() -> None:
    thirds = [["sample", "ratio", "dose"]] + [
        [f"S{row}", str(1 / 3 + row), "05" if row == 3 else str(row * 5)] for row in range(30)
    ]
    blank_lead = [["", "country", "role"]] + [
        [f"R{row}", ["Denmark", "Norway"][row % 2], ["Nurse", "Doctor"][row % 2]]
        for row in range(30)
    ]
    hips = [["procedure", "count", "cost"]] + [
        ["Total hip replacement" if row == 0 else f"Procedure {row}", str(row), str(row * 9)]
        for row in range(30)
    ]
    by_date = [["site", "2024-01-31", "2024-02-29", "2024-03-31"]] + [
        [f"Site {row}", str(row), str(row + 1), str(row + 2)] for row in range(30)
    ]
    censored = [["sample", "analyte", "result"]] + [
        [f"S{row}", "Lead", "<0.05" if row % 14 == 0 else f"{row / 10:.2f}"] for row in range(100)
    ]

    read = read_data_tables(
        [
            SheetGrid("Thirds", 1, thirds),
            SheetGrid("Blank", 2, blank_lead),
            SheetGrid("Hips", 3, hips),
            SheetGrid("Dates", 4, by_date),
            SheetGrid("Lab", 5, censored),
        ],
        "cases.xlsx",
    )

    tables = {table.name: table for table in read.tables}
    assert [column.type for column in tables["Thirds"].columns] == ["text", "number", "number"]
    assert [column.name for column in tables["Blank"].columns] == ["column 1", "country", "role"]
    assert tables["Hips"].row_count == 30
    assert [column.name for column in tables["Dates"].columns][1] == "2024-01-31"
    assert [column.name for column in tables["Lab"].columns] == ["sample", "analyte", "result"]
    assert tables["Lab"].row_count == 100


def test_a_long_log_of_whole_number_readings_is_no_codebook() -> None:
    wide = [["timestamp", "steps", "calls"]]
    long = [["timestamp", "variable", "value"]]
    for row in range(40):
        stamp = f"2024-04-{row % 28 + 1:02d}"
        steps, calls = str(3000 + row * 7), str(row % 5 + 1)
        wide.append([stamp, steps, calls])
        long += [[stamp, "steps", steps], [stamp, "calls", calls]]

    read = read_data_tables([SheetGrid("Wide", 1, wide), SheetGrid("Long", 2, long)], "log.xlsx")

    assert [table.name for table in read.tables] == ["Wide", "Long"]
    assert read.tables[0].codebook is None


def _grid_survey(rows: int = 40) -> list[list[str]]:
    """A survey of two grids: shares by therapy and severity, and statements to rate."""

    generator = random.Random(3)
    header = ["resp", "share_1_t1", "share_2_t1", "share_1_t2", "share_2_t2", "agree_1", "agree_2"]
    body = []
    for row in range(rows):
        shares = [generator.choice(["0", "100"]) for _ in range(2)]
        shares += [str(generator.randint(0, 100)) for _ in range(2)]
        body.append([str(row + 1), *shares, *(str(generator.randint(1, 7)) for _ in range(2))])
    return [header, *body]


def _grid_codebook() -> list[list[str]]:
    share = "What share of your patients received each therapy?"
    agree = "How far do you agree with each statement?"
    rows = [["Variable", "Value", "Label 1", "Label 2", "Question"]]
    for therapy, name in (("t1", "Therapy Alpha"), ("t2", "Therapy Beta, a longer name")):
        for level, severity in (
            ("1", "Patients with mild disease"),
            ("2", "Patients with severe disease"),
        ):
            rows.append([f"share_{level}_{therapy}", "", name, severity, share])
    statements = {
        "agree_1": "Lantern clinics answer the phone within a day for most callers in winter",
        "agree_2": "Our depot keeps enough spare parts on hand to fix a broken pump in one visit",
    }
    for variable, statement in statements.items():
        for code in range(1, 8):
            label = {1: "1 = Strongly disagree 1", 4: "4 = Neutral 4", 7: "7 = Strongly agree 7"}
            rows.append([variable, str(code), label.get(code, str(code)), statement, agree])
    return rows


def test_a_grid_codebook_labels_each_column_with_all_it_names() -> None:
    [table] = read_data_tables(
        [SheetGrid("Data", 1, _grid_survey()), SheetGrid("Map", 2, _grid_codebook())], "g.xlsx"
    ).tables

    columns = {column.name: column for column in table.columns}
    # Both labels tell the columns apart, the longer name not dropped for the shorter.
    assert columns["share_1_t2"].label == "Therapy Beta, a longer name - Patients with mild disease"
    assert (
        columns["share_2_t2"].label == "Therapy Beta, a longer name - Patients with severe disease"
    )
    assert columns["share_1_t1"].question == "What share of your patients received each therapy?"
    # The statement is the item; the question its grid asks is the question.
    assert columns["agree_1"].question == "How far do you agree with each statement?"
    assert (columns["agree_1"].label or "").startswith("Lantern clinics")
    assert columns["agree_1"].value_labels == {
        "1": "Strongly disagree",
        "4": "Neutral",
        "7": "Strongly agree",
    }
    # Pooled, the share grid is quantities: a column holding only 0 and 100 too.
    assert {columns[name].role for name in ("share_1_t1", "share_2_t1", "share_1_t2")} == {
        "measure"
    }


def test_headings_between_records_become_their_section() -> None:
    header = ["code", "speaker", "country", "topic", "quote"]
    rows = [header]
    for heading in ("Burden of disease", "Treatment pathway", "Unmet needs"):
        rows.append(["", "", heading, "", ""])
        rows += [
            [f"Q{len(rows)}", "Derm", "Germany", "Burden", f"What a patient said, case {len(rows)}"]
            for _ in range(9)
        ]

    [table] = read_data_tables([SheetGrid("Quotes", 1, rows)], "quotes.xlsx").tables

    assert table.row_count == 27
    section = next(column for column in table.columns if column.name == "Section")
    assert section.role == "dimension"
    assert section.values[0] == "Burden of disease" and section.values[-1] == "Unmet needs"


def test_one_value_written_several_ways_counts_as_one() -> None:
    header = ["quote_no", "Country  of\nspeaker", "topic"]
    countries = ["Germany"] * 12 + ["DE"] * 4 + ["France"] * 6 + ["FR"] * 2 + ["US"] * 3
    topics = ["Impact on life", "Impact on Life"]
    rows = [header] + [
        [str(index), country, topics[index % 2]] for index, country in enumerate(countries)
    ]

    [table] = read_data_tables([SheetGrid("Q", 1, rows)], "q.xlsx").tables

    columns = {column.name: column for column in table.columns}
    # A header padded with spaces and a line break is named as it reads.
    country = columns["Country of speaker"]
    assert country.values.count("Germany") == 16 and country.values.count("France") == 8
    assert country.spellings == {"Germany": ["DE"], "France": ["FR"]}
    assert set(columns["topic"].values) == {"Impact on life"}
    assert column_profile(country.values, country.spellings)["spellings"] == country.spellings


def test_codes_that_name_no_country_are_not_merged_as_countries() -> None:
    # "IT" and "HR" are also country codes; in a column of departments they stay departments.
    departments = ["IT"] * 10 + ["HR"] * 6 + ["Sales"] * 8 + ["Finance"] * 6 + ["Croatia"] * 2
    rows = [["staff", "department"]] + [[str(i), value] for i, value in enumerate(departments)]

    [table] = read_data_tables([SheetGrid("D", 1, rows)], "d.xlsx").tables

    department = next(column for column in table.columns if column.name == "department")
    assert department.spellings == {} and department.values.count("HR") == 6
