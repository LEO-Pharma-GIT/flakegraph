# SPDX-License-Identifier: Apache-2.0
"""Data files read as data tables: statistical, columnar and record formats, and
the spreadsheets ``builtin_text`` reads besides ``.xlsx``.

A statistical file (SPSS ``.sav``/``.zsav``/``.por``, Stata ``.dta``, SAS
``.sas7bdat``/``.xpt``), a columnar file (Parquet, Feather/Arrow) and a file
of JSON records is a table by construction: its reader gives each column's
values and whatever the file says they mean - a statistical file's variable
labels, value labels and measurement levels are its codebook - and the table
is built by ``kg_processor.application.data_tables.table_from_columns``. A
legacy Excel (``.xls``) or OpenDocument (``.ods``) workbook is read sheet by
sheet as text cells and tested for the shape of a table like an ``.xlsx``.

Each file reads as pages too: a table small enough to read row by row as its
rows, one too large as its description (see ``describe_data_table``).
"""

from __future__ import annotations

import json
import math
import zipfile
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import date, datetime, time
from decimal import Decimal
from pathlib import Path
from typing import Any, cast

import pyarrow as pa
import pyarrow.parquet as pq
import pyreadstat
import xlrd  # type: ignore[import-untyped]
from defusedxml import ElementTree
from pyarrow import ipc

from kg_processor.application.data_tables import (
    ColumnSource,
    SheetGrid,
    describe_data_table,
    read_data_tables,
    table_from_columns,
)
from kg_processor.domain.data_tables import DataTable, DataValue

STATISTICAL_SUFFIXES = frozenset({".sav", ".zsav", ".por", ".dta", ".sas7bdat", ".xpt"})
COLUMNAR_SUFFIXES = frozenset({".parquet", ".feather", ".arrow"})
RECORD_SUFFIXES = frozenset({".jsonl", ".ndjson", ".json"})
SPREADSHEET_SUFFIXES = frozenset({".xls", ".ods"})
DATA_FILE_SUFFIXES = (
    STATISTICAL_SUFFIXES | COLUMNAR_SUFFIXES | RECORD_SUFFIXES | SPREADSHEET_SUFFIXES
)

# A file is read whole into memory; one with more cells than this is refused
# with a reason rather than read in part, so no table is silently cut short.
MAX_CELLS = 50_000_000
# A variable label this long, or ending in a question mark, is a question.
_QUESTION_CHARACTERS = 80
# Nested JSON objects are flattened into dotted columns ("address.city") this deep.
_JSON_DEPTH = 3
# A JSON document's text, when it is not a list of records, reads as its page
# up to this many characters.
_JSON_PAGE_CHARACTERS = 200_000
# The measurement levels a statistical file declares, as the table builder takes them.
_LEVELS = frozenset({"nominal", "ordinal", "scale"})
_ODS_NS = {
    "office": "urn:oasis:names:tc:opendocument:xmlns:office:1.0",
    "table": "urn:oasis:names:tc:opendocument:xmlns:table:1.0",
    "text": "urn:oasis:names:tc:opendocument:xmlns:text:1.0",
    "draw": "urn:oasis:names:tc:opendocument:xmlns:drawing:1.0",
}
# Rows or columns an OpenDocument sheet repeats past its content (a sheet's
# formatting often runs to its millionth row) are read at most this often.
_ODS_REPEAT_LIMIT = 1_000


class DataFileTooLargeError(ValueError):
    """A data file holds more cells than are read into memory at once."""


@dataclass(frozen=True)
class DataFileRead:
    """A data file's tables, and the text each of its pages reads as, page 1 first."""

    tables: list[DataTable]
    pages: list[str]


def read_data_file(path: Path) -> DataFileRead:
    """Read a data file of any suffix in ``DATA_FILE_SUFFIXES``."""

    suffix = path.suffix.lower()
    if suffix in STATISTICAL_SUFFIXES:
        return _typed(path, *_statistical_columns(path))
    if suffix in COLUMNAR_SUFFIXES:
        return _typed(path, _columnar_columns(path), None)
    if suffix in RECORD_SUFFIXES:
        return _records(path)
    if suffix == ".xls":
        return _sheets(path, _xls_grids(path))
    if suffix == ".ods":
        return _sheets(path, _ods_grids(path))
    raise ValueError(f"not a data file: {path.name}")


def _typed(path: Path, columns: list[ColumnSource], labels_from: str | None) -> DataFileRead:
    """A file that is one table: the table, and the page it reads as."""

    if not columns:
        return DataFileRead(tables=[], pages=[""])
    table = table_from_columns(path.stem, 1, columns, labels_from=labels_from)
    if table.described:
        return DataFileRead(tables=[table], pages=[describe_data_table(table, path.name)])
    return DataFileRead(tables=[table], pages=[_rows_text(table)])


def _rows_text(table: DataTable) -> str:
    """A table's rows as tab-separated lines under its header, codes shown by their labels."""

    lines = ["\t".join(column.name for column in table.columns)]
    for row in range(table.row_count):
        cells = []
        for column in table.columns:
            value = column.values[row] if row < len(column.values) else None
            text = "" if value is None else _code(value)
            cells.append(column.value_labels.get(text, text))
        lines.append("\t".join(cells))
    return "\n".join(lines)


def _sheets(path: Path, grids: list[SheetGrid]) -> DataFileRead:
    """A workbook's sheets as pages, each tested for the shape of a data table."""

    read = read_data_tables(grids, path.name)
    pages = [
        read.pages.get(grid.page_number)
        or "\n".join("\t".join(row).rstrip() for row in grid.rows if any(row))
        for grid in grids
    ]
    return DataFileRead(tables=read.tables, pages=pages or [""])


# ---------------------------------------------------------------------------
# Statistical files


def _statistical_columns(path: Path) -> tuple[list[ColumnSource], str | None]:
    """A statistical file's columns, with its variable labels, value labels and levels."""

    readers: dict[str, Any] = {
        ".sav": pyreadstat.read_sav,
        ".zsav": pyreadstat.read_sav,
        ".por": pyreadstat.read_por,
        ".dta": pyreadstat.read_dta,
        ".sas7bdat": pyreadstat.read_sas7bdat,
        ".xpt": pyreadstat.read_xport,
    }
    reader = readers[path.suffix.lower()]
    # The cell count is known before the values are read.
    _, meta = reader(str(path), metadataonly=True)
    _check_size(path, int(meta.number_rows or 0) * len(meta.column_names))
    frame, meta = reader(str(path))
    names_to_labels = dict(meta.column_names_to_labels or {})
    value_labels = dict(meta.variable_value_labels or {})
    levels = dict(getattr(meta, "variable_measure", None) or {})
    columns = [
        ColumnSource(
            name=str(name),
            values=[_cell(value) for value in frame[name].tolist()],
            **_label_or_question(names_to_labels.get(name)),
            value_labels=_value_labels(value_labels.get(name, {})),
            level=_level(levels.get(name)),
        )
        for name in meta.column_names
    ]
    labelled = any(column.label or column.value_labels for column in columns)
    kind = {
        ".sav": "SPSS",
        ".zsav": "SPSS",
        ".por": "SPSS",
        ".dta": "Stata",
        ".sas7bdat": "SAS",
        ".xpt": "SAS",
    }[path.suffix.lower()]
    return columns, (f"the {kind} file's own variable and value labels" if labelled else None)


def _value_labels(labels: dict[object, object]) -> dict[str, str]:
    """A variable's value labels keyed by its codes as text: 1.0 is "1"."""

    coded: dict[str, str] = {}
    for code, label in labels.items():
        key = _cell(code)
        if key is not None and label is not None:
            coded[_code(key)] = str(label)
    return coded


def _level(value: object) -> str | None:
    level = str(value or "").lower()
    return level if level in _LEVELS else None


def _label_or_question(value: object) -> dict[str, str | None]:
    """A variable's label, which a survey file often writes as its question."""

    text = " ".join(str(value).split()) if value is not None else ""
    if not text:
        return {"label": None}
    if text.endswith("?") or len(text) > _QUESTION_CHARACTERS:
        return {"label": None, "question": text}
    return {"label": text}


# ---------------------------------------------------------------------------
# Columnar files


def _columnar_columns(path: Path) -> list[ColumnSource]:
    """A Parquet, Feather or Arrow file's columns, decoded to plain values."""

    suffix = path.suffix.lower()
    if suffix == ".parquet":
        parquet = cast(Any, pq).ParquetFile(path)
        _check_size(path, parquet.metadata.num_rows * parquet.metadata.num_columns)
        table = parquet.read()
    else:
        try:
            reader = cast(Any, ipc).open_file(path)
        except pa.ArrowInvalid:
            reader = cast(Any, ipc).open_stream(path)
        table = reader.read_all()
        _check_size(path, table.num_rows * table.num_columns)
    columns: list[ColumnSource] = []
    for field_, column in zip(table.schema, table.columns, strict=True):
        description = (field_.metadata or {}).get(b"description")
        columns.append(
            ColumnSource(
                name=field_.name,
                values=[_cell(value) for value in column.to_pylist()],
                label=description.decode("utf-8", "replace") if description else None,
            )
        )
    return columns


# ---------------------------------------------------------------------------
# JSON records


def _records(path: Path) -> DataFileRead:
    """A file of JSON records as a table; any other JSON document as a page of text."""

    text = path.read_text(encoding="utf-8-sig")
    records: list[object] | None
    if path.suffix.lower() in {".jsonl", ".ndjson"}:
        records = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:
        records = _json_records(json.loads(text))
    if not records or not all(isinstance(record, dict) for record in records):
        return DataFileRead(tables=[], pages=[text[:_JSON_PAGE_CHARACTERS]])
    rows = [_flat(cast(dict[str, object], record)) for record in records]
    names: dict[str, None] = {}
    for row in rows:
        names.update(dict.fromkeys(str(key) for key in row))
    _check_size(path, len(rows) * len(names))
    columns = [
        ColumnSource(name=name, values=[_cell(row.get(name)) for row in rows]) for name in names
    ]
    return _typed(path, columns, None)


def _flat(record: dict[str, object], prefix: str = "", depth: int = 1) -> dict[str, object]:
    """A record's nested objects as dotted columns; lists and deeper objects stay JSON."""

    flat: dict[str, object] = {}
    for key, value in record.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict) and depth < _JSON_DEPTH:
            flat.update(_flat(cast(dict[str, object], value), f"{name}.", depth + 1))
        else:
            flat[name] = value
    return flat


def _json_records(document: object) -> list[object] | None:
    """The records a JSON document holds: a list of them, or the one list an object wraps."""

    if isinstance(document, list):
        return document
    if isinstance(document, dict):
        lists = [value for value in document.values() if isinstance(value, list)]
        if len(lists) == 1:
            return cast(list[object], lists[0])
    return None


# ---------------------------------------------------------------------------
# Legacy Excel and OpenDocument spreadsheets


def _xls_grids(path: Path) -> list[SheetGrid]:
    """A legacy Excel workbook's worksheets as text cells, row by row."""

    book = xlrd.open_workbook(str(path), on_demand=True)
    try:
        cells = sum(sheet.nrows * sheet.ncols for sheet in book.sheets())
        _check_size(path, cells)
        grids = []
        for index, sheet in enumerate(book.sheets(), start=1):
            rows = []
            for row in range(sheet.nrows):
                rows.append(
                    [
                        _xls_text(sheet.cell(row, column), book.datemode)
                        for column in range(sheet.ncols)
                    ]
                )
            grids.append(SheetGrid(sheet.name, index, rows))
        return grids
    finally:
        book.release_resources()


def _xls_text(cell: Any, datemode: int) -> str:
    if cell.ctype == xlrd.XL_CELL_DATE:
        try:
            moment = xlrd.xldate_as_datetime(cell.value, datemode)
        except (ValueError, OverflowError):
            return str(cell.value)
        return _iso(moment)
    if cell.ctype == xlrd.XL_CELL_NUMBER:
        return _code(float(cell.value))
    if cell.ctype == xlrd.XL_CELL_BOOLEAN:
        return "1" if cell.value else "0"
    if cell.ctype in {xlrd.XL_CELL_EMPTY, xlrd.XL_CELL_BLANK, xlrd.XL_CELL_ERROR}:
        return ""
    return str(cell.value).strip()


def _ods_grids(path: Path) -> list[SheetGrid]:
    """An OpenDocument spreadsheet's sheets as text cells, row by row."""

    with zipfile.ZipFile(path) as archive:
        content = archive.read("content.xml")
    root = ElementTree.fromstring(content)
    table_tag = f"{{{_ODS_NS['table']}}}table"
    grids = []
    cells = 0
    for index, sheet in enumerate(root.iter(table_tag), start=1):
        rows = _ods_rows(sheet)
        cells += sum(len(row) for row in rows)
        _check_size(path, cells)
        drawings = any(True for _ in sheet.iter(f"{{{_ODS_NS['draw']}}}frame"))
        name = sheet.attrib.get(f"{{{_ODS_NS['table']}}}name")
        grids.append(SheetGrid(name, index, rows, drawings=drawings))
    return grids


def _ods_rows(sheet: Any) -> list[list[str]]:
    table = _ODS_NS["table"]
    rows: list[list[str]] = []
    for row in _ods_children(sheet, "table-row"):
        cells: list[str] = []
        for cell in row:
            tag = cell.tag.rsplit("}", 1)[-1]
            if tag not in {"table-cell", "covered-table-cell"}:
                continue
            repeat = int(cell.attrib.get(f"{{{table}}}number-columns-repeated", "1"))
            text = _ods_text(cell)
            cells.extend([text] * (min(repeat, _ODS_REPEAT_LIMIT) if text else repeat))
        while cells and not cells[-1]:
            cells.pop()
        repeat = int(row.attrib.get(f"{{{table}}}number-rows-repeated", "1"))
        rows.extend([cells] * (min(repeat, _ODS_REPEAT_LIMIT) if cells else 1))
    while rows and not rows[-1]:
        rows.pop()
    return [list(row) for row in rows]


def _ods_children(sheet: Any, name: str) -> Iterable[Any]:
    """A sheet's rows, including those inside row groups and header rows."""

    for child in sheet:
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == name:
            yield child
        elif tag in {"table-row-group", "table-header-rows", "table-rows"}:
            yield from _ods_children(child, name)


def _ods_text(cell: Any) -> str:
    office = _ODS_NS["office"]
    kind = cell.attrib.get(f"{{{office}}}value-type")
    if kind in {"float", "percentage", "currency"}:
        value = cell.attrib.get(f"{{{office}}}value")
        if value is not None:
            try:
                return _code(float(value))
            except ValueError:
                return str(value)
    if kind == "date":
        return str(cell.attrib.get(f"{{{office}}}date-value", ""))
    if kind == "time":
        return str(cell.attrib.get(f"{{{office}}}time-value", ""))
    if kind == "boolean":
        return "1" if cell.attrib.get(f"{{{office}}}boolean-value") == "true" else "0"
    paragraphs = cell.findall(f"{{{_ODS_NS['text']}}}p")
    return "\n".join("".join(paragraph.itertext()) for paragraph in paragraphs).strip()


# ---------------------------------------------------------------------------
# Values


def _cell(value: object) -> DataValue:
    """A decoded value as a data table keeps it: a number, text, or None for a blank."""

    cell: DataValue
    if value is None:
        cell = None
    elif isinstance(value, bool):
        cell = 1.0 if value else 0.0
    elif isinstance(value, int | float | Decimal):
        number = float(value)
        cell = number if math.isfinite(number) else None
    elif isinstance(value, datetime | date | time):
        cell = _iso(value)
    elif isinstance(value, bytes):
        cell = value.decode("utf-8", "replace").strip() or None
    elif isinstance(value, dict | list):
        cell = json.dumps(value, ensure_ascii=False, sort_keys=True)
    else:
        # Anything else as its text: a pandas Timestamp's is ISO; NaT is a blank.
        isoformat = getattr(value, "isoformat", None)
        text = str(isoformat() if callable(isoformat) else value).strip()
        cell = None if text in {"", "nan", "NaT"} else text
    return cell


def _iso(value: datetime | date | time) -> str:
    """A date as ISO text, without a time of midnight."""

    if isinstance(value, datetime) and value.time() == time(0) and value.tzinfo is None:
        return value.date().isoformat()
    return value.isoformat()


def _code(value: object) -> str:
    """A value as a codebook writes it: 1.0 is "1"."""

    if isinstance(value, float):
        return str(int(value)) if value.is_integer() else repr(value)
    return str(value)


def _check_size(path: Path, cells: int) -> None:
    if cells > MAX_CELLS:
        raise DataFileTooLargeError(
            f"{path.name} holds {cells:,} cells, more than the {MAX_CELLS:,} a data file "
            "may have to be read as data"
        )


__all__: Sequence[str] = (
    "DATA_FILE_SUFFIXES",
    "DataFileRead",
    "DataFileTooLargeError",
    "read_data_file",
)
