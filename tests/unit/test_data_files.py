# SPDX-License-Identifier: Apache-2.0
"""Statistical, columnar, record and legacy spreadsheet files read as data tables."""

from __future__ import annotations

import json
import random
from datetime import date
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
