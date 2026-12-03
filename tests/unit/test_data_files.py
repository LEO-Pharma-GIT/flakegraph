# SPDX-License-Identifier: Apache-2.0
"""Statistical, columnar, record and legacy spreadsheet files read as data tables."""

from __future__ import annotations

import json
import random
import zipfile
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, cast

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pyreadstat
import pytest
from pyarrow import feather

from kg_processor.adapters.files.local import LocalFileSource
from kg_processor.adapters.ocr import data_files
from kg_processor.adapters.ocr.builtin_text import BuiltinTextOcrProvider
from kg_processor.adapters.ocr.data_files import DataFileTooLargeError, read_data_file
from kg_processor.application.document_normalization import document_row
from kg_processor.ports.ocr import OcrOptions

_FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "data_files"


def _survey(rows: int = 40, seed: int = 3) -> pd.DataFrame:
    """An invented respondent-level survey: an id, a coded region, a score, a ticked option."""

    generator = random.Random(seed)
    return pd.DataFrame(
        {
            "resp_id": [float(1000 + row) for row in range(rows)],
            "region": [float(generator.choice([1, 2, 3])) for _ in range(rows)],
            "score": [float(generator.randint(0, 10)) for _ in range(rows)],
            "q5_alpha": [generator.choice([1.0, float("nan")]) for _ in range(rows)],
        }
    )


def test_an_spss_file_brings_its_own_codebook(tmp_path: Path) -> None:
    path = tmp_path / "survey.sav"
    pyreadstat.write_sav(
        _survey(),
        str(path),
        column_labels=[
            "Respondent",
            "Region of practice",
            "How satisfied are you with the service, from 0 to 10?",
            "Product Alpha",
        ],
        variable_value_labels={"region": {1: "North", 2: "South", 3: "East"}},
        variable_measure={"region": "nominal", "score": "scale"},
    )

    read = read_data_file(path)

    [table] = read.tables
    columns = {column.name: column for column in table.columns}
    assert table.codebook == "the SPSS file's own variable and value labels"
    assert columns["region"].value_labels == {"1": "North", "2": "South", "3": "East"}
    assert columns["region"].label == "Region of practice"
    assert columns["region"].role == "dimension"
    # A label that asks is the column's question.
    assert columns["score"].question == "How satisfied are you with the service, from 0 to 10?"
    assert columns["score"].label is None
    # Declared a scale, a score of eleven whole values is a measure, not a code.
    assert columns["score"].role == "measure"
    assert columns["resp_id"].role == "identifier"
    assert columns["q5_alpha"].role == "flag"
    assert table.row_count == 40
    # A small table reads as its rows, codes by their labels.
    assert read.pages[0].splitlines()[0] == "resp_id\tregion\tscore\tq5_alpha"
    assert any("\tNorth\t" in line or "\tSouth\t" in line for line in read.pages[0].splitlines())


def test_a_stata_file_keeps_its_value_labels(tmp_path: Path) -> None:
    path = tmp_path / "survey.dta"
    pyreadstat.write_dta(
        _survey(),
        str(path),
        column_labels=["Respondent", "Region", "Score", "Alpha"],
        variable_value_labels={"region": {1: "North", 2: "South", 3: "East"}},
    )

    [table] = read_data_file(path).tables

    region = next(column for column in table.columns if column.name == "region")
    assert region.value_labels == {"1": "North", "2": "South", "3": "East"}
    assert table.codebook == "the Stata file's own variable and value labels"


def test_a_sas_transport_file_is_a_table(tmp_path: Path) -> None:
    path = tmp_path / "survey.xpt"
    pyreadstat.write_xport(_survey(), str(path), column_labels=["Id", "Region", "Score", "Alpha"])

    [table] = read_data_file(path).tables

    assert [column.name for column in table.columns] == ["resp_id", "region", "score", "q5_alpha"]
    assert table.columns[2].label == "Score"


def test_parquet_and_feather_columns_decode_to_plain_values(tmp_path: Path) -> None:
    rows = 25
    table = pa.table(
        {
            "sample_id": [f"S{row:03d}" for row in range(rows)],
            "taken_on": [date(2024, 1, 1 + row) for row in range(rows)],
            "passed": [row % 3 != 0 for row in range(rows)],
            "concentration": [None if row == 4 else row * 0.5 for row in range(rows)],
        }
    )
    schema = table.schema.set(
        3,
        table.schema.field("concentration").with_metadata({"description": "Concentration in mg/L"}),
    )
    table = table.cast(schema)
    parquet_path = tmp_path / "lab.parquet"
    cast(Any, pq).write_table(table, parquet_path)
    feather_path = tmp_path / "lab.feather"
    cast(Any, feather).write_feather(table, feather_path)

    for path in (parquet_path, feather_path):
        [read] = read_data_file(path).tables
        columns = {column.name: column for column in read.columns}
        assert columns["taken_on"].values[:2] == ["2024-01-01", "2024-01-02"]
        assert columns["passed"].values[:3] == [0.0, 1.0, 1.0]
        assert columns["passed"].role == "flag"
        assert columns["concentration"].values[4] is None
        assert columns["concentration"].role == "measure"
        assert columns["sample_id"].role == "identifier"
    [read] = read_data_file(parquet_path).tables
    assert read.columns[3].label == "Concentration in mg/L"


def test_json_records_are_a_table_and_other_json_is_text(tmp_path: Path) -> None:
    records = [
        {"order": f"O{row}", "store": ["Oslo", "Bergen"][row % 2], "amount": row * 2.5}
        for row in range(30)
    ]
    records[3]["note"] = {"gift": True, "tags": ["red", "large"]}
    lines = tmp_path / "orders.jsonl"
    lines.write_text("\n".join(json.dumps(record) for record in records))
    wrapped = tmp_path / "orders.json"
    wrapped.write_text(json.dumps({"exported": "2024-05-01", "orders": records}))
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({"theme": "dark", "retries": 3}))

    for path in (lines, wrapped):
        [table] = read_data_file(path).tables
        columns = {column.name: column for column in table.columns}
        # A nested object's fields are columns of their own; a list stays JSON.
        assert set(columns) == {"order", "store", "amount", "note.gift", "note.tags"}
        assert columns["note.gift"].values[3] == 1.0
        assert columns["note.tags"].values[3] == '["red", "large"]'
        assert columns["store"].role == "dimension"
    other = read_data_file(settings)
    assert other.tables == []
    assert '"theme": "dark"' in other.pages[0]


@pytest.mark.parametrize("name", ["visits.xls", "visits.ods"])
def test_a_legacy_or_open_workbook_is_tested_like_an_xlsx(name: str) -> None:
    read = read_data_file(_FIXTURES / name)

    [table] = read.tables
    columns = {column.name: column for column in table.columns}
    assert table.row_count == 30
    assert columns["visit_id"].role == "identifier"
    assert columns["clinic"].role == "dimension"
    # Whole numbers read as written, dates as ISO dates.
    assert all(value is None or float(value).is_integer() for value in columns["minutes"].values)
    assert str(columns["visit_date"].values[0]).startswith("2024-01-1")
    assert read.pages[0].splitlines()[0].startswith("visit_id\tclinic")


def test_a_large_table_reads_as_its_description(tmp_path: Path) -> None:
    generator = random.Random(5)
    frame = pd.DataFrame(
        {
            f"x{column}": [float(generator.randint(0, 99)) for _ in range(400)]
            for column in range(30)
        }
    )
    path = tmp_path / "wide.parquet"
    frame.to_parquet(path)

    read = read_data_file(path)

    assert read.tables[0].described
    assert read.pages[0].startswith('Data table "wide" in wide.parquet: 400 rows, 30 columns.')


def test_a_file_too_large_to_read_says_so(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "survey.sav"
    pyreadstat.write_sav(_survey(), str(path))
    monkeypatch.setattr(data_files, "MAX_CELLS", 100)

    with pytest.raises(DataFileTooLargeError, match="160 cells"):
        read_data_file(path)


def test_the_builtin_parser_reads_a_data_file(tmp_path: Path) -> None:
    path = tmp_path / "survey.sav"
    pyreadstat.write_sav(
        _survey(),
        str(path),
        variable_value_labels={"region": {1: "North", 2: "South", 3: "East"}},
    )

    parsed = BuiltinTextOcrProvider().parse(LocalFileSource(path).list_files()[0], OcrOptions())

    [table] = parsed.data_tables
    assert table.page_number == 1
    assert parsed.pages[0].markdown.startswith("resp_id | region")


def _ods(path: Path, rows_xml: str) -> None:
    """Write a minimal OpenDocument spreadsheet whose one sheet holds ``rows_xml``."""

    content = (
        '<office:document-content xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" '
        'xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0" '
        'xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0">'
        "<office:body><office:spreadsheet>"
        f'<table:table table:name="Sheet1">{rows_xml}</table:table>'
        "</office:spreadsheet></office:body></office:document-content>"
    )
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("content.xml", content)


def _ods_row(*cells: str, repeat: int = 1) -> str:
    inner = "".join(
        f'<table:table-cell office:value-type="float" office:value="{cell}"/>'
        if cell.replace(".", "", 1).isdigit()
        else f"<table:table-cell><text:p>{cell}</text:p></table:table-cell>"
        for cell in cells
    )
    return f'<table:table-row table:number-rows-repeated="{repeat}">{inner}</table:table-row>'


def test_a_missing_datetime_is_a_blank(tmp_path: Path) -> None:
    frame = _survey()
    frame["visited"] = [pd.Timestamp("2024-03-01 10:00")] * 39 + [pd.NaT]
    path = tmp_path / "visits.sav"
    pyreadstat.write_sav(frame, str(path))

    [table] = read_data_file(path).tables

    visited = next(column for column in table.columns if column.name == "visited")
    assert visited.values[-1] is None
    assert visited.values[0] == "2024-03-01T10:00:00"


def test_spss_missing_codes_are_blanks_whose_reasons_can_be_counted(tmp_path: Path) -> None:
    frame = _survey()
    frame.loc[0:4, "region"] = 99.0
    frame.loc[5, "region"] = 2.5
    path = tmp_path / "survey.sav"
    pyreadstat.write_sav(
        frame,
        str(path),
        variable_value_labels={"region": {1: "North", 2: "South", 3: "East", 99: "Refused"}},
        missing_ranges={"region": [99, {"lo": 2.4, "hi": 2.6}]},
    )

    columns = {column.name: column for column in read_data_file(path).tables[0].columns}

    # Missing codes count in no mean; which one each row holds is its own column.
    assert columns["region"].values[:6] == [None] * 6
    reasons = columns["region (missing)"].values
    assert reasons[:6] == ["Refused"] * 5 + ["2.5"]
    # A range from 2.4 to 2.6 holds 2.5 and no whole code.
    assert all(reason is None for reason in reasons[6:])
    assert {2.0, 3.0} <= set(columns["region"].values[6:])


def test_a_long_label_is_a_label_and_only_a_label_that_asks_is_a_question(tmp_path: Path) -> None:
    path = tmp_path / "vitals.sav"
    long = (
        "Systolic blood pressure measured at the baseline visit after five minutes at rest (mmHg)"
    )
    pyreadstat.write_sav(_survey(), str(path), column_labels=["Id", "Region", long, "Ticked?"])

    columns = {column.name: column for column in read_data_file(path).tables[0].columns}

    assert columns["score"].label == long
    assert columns["q5_alpha"].question == "Ticked?"


def test_an_open_document_sheet_expands_repeats_only_within_the_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = _ods_row("id", "visits") + _ods_row("A", "5", repeat=1500)
    # Formatting runs an empty row to the sheet's millionth row.
    rows += (
        '<table:table-row table:number-rows-repeated="1048000">'
        "<table:table-cell/></table:table-row>"
    )
    path = tmp_path / "visits.ods"
    _ods(path, rows)

    [table] = read_data_file(path).tables
    assert table.row_count == 1500

    bomb = tmp_path / "bomb.ods"
    _ods(
        bomb,
        '<table:table-row><table:table-cell table:number-columns-repeated="49000000"/>'
        "<table:table-cell><text:p>x</text:p></table:table-cell></table:table-row>",
    )
    monkeypatch.setattr(data_files, "MAX_CELLS", 1_000_000)
    with pytest.raises(DataFileTooLargeError):
        read_data_file(bomb)


def test_open_document_text_keeps_its_spaces_breaks_and_times(tmp_path: Path) -> None:
    rows = _ods_row("id", "note", "at")
    for row in range(25):
        rows += (
            f'<table:table-row><table:table-cell office:value-type="float" office:value="{row}"/>'
            '<table:table-cell><text:p>two<text:s text:c="2"/>spaces<text:line-break/>next'
            "</text:p></table:table-cell>"
            '<table:table-cell office:value-type="time" office:time-value="PT10H30M00S"/>'
            "</table:table-row>"
        )
    path = tmp_path / "notes.ods"
    _ods(path, rows)

    columns = {column.name: column for column in read_data_file(path).tables[0].columns}

    assert columns["note"].values[0] == "two  spaces\nnext"
    assert columns["at"].values[0] == "10:30:00"


def test_json_beyond_a_table_is_kept_and_bad_json_is_read_as_text(tmp_path: Path) -> None:
    records = [{"order": f"O{row}", "amount": row * 2.5} for row in range(30)]
    wrapped = tmp_path / "export.json"
    wrapped.write_text(json.dumps({"title": "Spring export", "summary": "Orders", "rows": records}))
    commented = tmp_path / "tsconfig.json"
    commented.write_text('{\n  // a comment\n  "strict": true\n}')
    lines = tmp_path / "events.jsonl"
    lines.write_text("\n".join([*(json.dumps(record) for record in records), "not json"]))
    utf16 = tmp_path / "wide.json"
    utf16.write_bytes(json.dumps(records).encode("utf-16"))

    read = read_data_file(wrapped)
    assert read.tables[0].row_count == 30
    assert "Spring export" in read.pages[1]
    assert read_data_file(commented).tables == []
    assert "a comment" in read_data_file(commented).pages[0]
    assert read_data_file(lines).tables[0].row_count == 30
    assert read_data_file(utf16).tables[0].row_count == 30


def test_json_too_sparse_for_a_table_reads_as_text_and_colliding_names_keep_both(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    events = [{"id": row, "attrs": {f"k{row}": row}} for row in range(400)]
    sparse = tmp_path / "events.jsonl"
    sparse.write_text("\n".join(json.dumps(event) for event in events))
    clash = tmp_path / "clash.json"
    clash.write_text(json.dumps([{"a.b": 1, "a": {"b": 2}}] * 25))
    monkeypatch.setattr(data_files, "MAX_CELLS", 1_000)

    # 400 rows of 401 columns would be a table of 160,400 cells.
    read = read_data_file(sparse)
    assert read.tables == []
    assert '"k3": 3' in read.pages[0]
    columns = {column.name: column for column in read_data_file(clash).tables[0].columns}
    assert columns["a.b"].values[0] == 1.0
    assert columns["a.b (nested)"].values[0] == 2.0


def test_json_lines_split_only_at_line_feeds_and_documents_pick_their_records(
    tmp_path: Path,
) -> None:
    lines = tmp_path / "notes.jsonl"
    lines.write_text(
        "\n".join(
            json.dumps({"id": row, "note": "one\u2028two"}, ensure_ascii=False) for row in range(30)
        )
    )
    wrapped = tmp_path / "api.json"
    wrapped.write_text(json.dumps({"data": [{"id": row} for row in range(30)], "errors": []}))
    utf16 = tmp_path / "plain.json"
    utf16.write_bytes(json.dumps([{"id": row} for row in range(30)]).encode("utf-16-le"))

    assert read_data_file(lines).tables[0].row_count == 30
    assert read_data_file(wrapped).tables[0].row_count == 30
    assert read_data_file(utf16).tables[0].row_count == 30


def test_large_integers_and_long_decimals_keep_their_digits(tmp_path: Path) -> None:
    table = pa.table(
        {
            "order": pa.array([9007199254740993 + row for row in range(25)], pa.int64()),
            "amount": pa.array([Decimal("12345678901234567.89")] * 25, pa.decimal128(20, 2)),
            "when": pa.array(
                [{"at": datetime(2024, 1, 1, 12)} for _ in range(25)],
                pa.struct([("at", pa.timestamp("s"))]),
            ),
        }
    )
    path = tmp_path / "orders.parquet"
    cast(Any, pq).write_table(table, path)

    columns = {column.name: column for column in read_data_file(path).tables[0].columns}

    assert columns["order"].values[0] == "9007199254740993"
    assert columns["amount"].values[0] == "12345678901234567.89"
    assert columns["when"].values[0] == '{"at": "2024-01-01T12:00:00"}'


def test_list_columns_read_as_json_and_long_text_is_clipped_before_it_unpacks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    long = "x" * 50_000
    table = pa.table(
        {
            "id": list(range(25)),
            "tags": [["a", "b"]] * 25,
            "body": pa.array([long] * 25).dictionary_encode(),
        }
    )
    path = tmp_path / "posts.parquet"
    cast(Any, pq).write_table(table, path)

    columns = {column.name: column for column in read_data_file(path).tables[0].columns}

    assert columns["tags"].values[0] == '["a", "b"]'
    assert len(str(columns["body"].values[0])) == 10_000
    monkeypatch.setattr(data_files, "MAX_CHARACTERS", 100_000)
    with pytest.raises(DataFileTooLargeError, match="characters"):
        read_data_file(path)


def test_an_open_document_cell_cannot_repeat_into_a_huge_page(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "repeat.ods"
    _ods(
        path,
        '<table:table-row table:number-rows-repeated="1000">'
        '<table:table-cell table:number-columns-repeated="100"><text:p>'
        + "y" * 10_800
        + "</text:p></table:table-cell></table:table-row>",
    )
    monkeypatch.setattr(data_files, "MAX_CELLS", 10_000_000)

    with pytest.raises(DataFileTooLargeError, match="characters"):
        read_data_file(path)


def test_wide_text_variables_are_refused_before_they_are_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    frame = pd.DataFrame({"note": ["z" * 500] * 40, "n": [float(row) for row in range(40)]})
    path = tmp_path / "notes.sav"
    pyreadstat.write_sav(frame, str(path))
    monkeypatch.setattr(data_files, "MAX_CHARACTERS", 10_000)

    with pytest.raises(DataFileTooLargeError, match="text variables"):
        read_data_file(path)


def test_json_that_is_no_table_is_a_document(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({"theme": "dark"}))
    file = LocalFileSource(path).list_files()[0]

    parsed = BuiltinTextOcrProvider().parse(file, OcrOptions())

    assert document_row("g", file, parsed)["kind"] == "document"
