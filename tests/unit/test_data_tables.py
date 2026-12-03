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


def test_prose_and_pictures_are_not_data_tables() -> None:
    quote = "I would recommend it to every colleague because it worked for my patients."
    quotes = [["Respondent", "Country", "Quote"]]
    quotes += [[f"R{index}", "North", quote] for index in range(40)]
    picture = SheetGrid("Chart", 2, _survey(40), drawings=True)

    read = read_data_tables([SheetGrid("Quotes", 1, quotes), picture], "mixed.xlsx")

    assert read.tables == []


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


def _write_workbook(path: Path, sheets: dict[str, list[list[str]]]) -> None:
    def column(index: int) -> str:
        letters = ""
        index += 1
        while index:
            index, remainder = divmod(index - 1, 26)
            letters = chr(ord("A") + remainder) + letters
        return letters

    def cell(reference: str, text: str) -> str:
        if text and text.replace(".", "", 1).isdigit():
            return f'<c r="{reference}"><v>{text}</v></c>'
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
        for index, name in enumerate(names, start=1):
            rows = "".join(
                f'<row r="{number}">'
                + "".join(
                    cell(f"{column(position)}{number}", text)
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
