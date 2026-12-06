# SPDX-License-Identifier: Apache-2.0
"""Find the data tables in a spreadsheet or delimited file, and what they mean.

A sheet is a data table when it reads as records under one header row: enough
rows, each column holding one kind of value, little prose, and no picture or
chart on it. Such a sheet answers questions by aggregation, so it is kept as
data (see ``kg_processor.domain.data_tables``), whatever produced it - a
survey tool, a LIMS export, a sales report.

A codebook is a sheet whose rows name the table's columns and say what each
column and each coded value means; it is recognised by its shape, not by its
vendor's layout: one column names variables that are the table's headers, an
optional column holds codes, and the remaining text either changes with the
code (a value's label) or stays the same for the variable (the column's label
and question).

A table too large to read row by row - mostly numbers, and many cells - is
described on its page instead of read: its columns, their labels and codes.
Every other table keeps its page as it was and is kept as data besides, so a
small table's rows are still read for what they state.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime

from kg_processor.application.country_names import country_key
from kg_processor.domain.data_tables import (
    ColumnRole,
    ColumnType,
    DataColumn,
    DataTable,
    DataValue,
)

# A table has at least this many records and columns.
MIN_ROWS = 20
MIN_COLUMNS = 2
# The header is one of a sheet's first rows; rows above it are titles.
_HEADER_SEARCH_ROWS = 10
# A column holds one kind of value when this share of its cells do. A sheet is
# a table when its columns do, but for one in ten (one in a table of five or
# more): a lab's "<0.05" or a ledger's "n/a" among numbers is no layout.
_COLUMN_CONSISTENCY = 0.95
_INCONSISTENT_COLUMN_SHARE = 0.1
_INCONSISTENT_COLUMN_MIN_COLUMNS = 5
# Cells past the header's columns, as a share of the filled cells, that a table
# may carry (a stray total, a note) before the sheet reads as a layout instead.
_STRAY_SHARE = 0.02
# A cell this long, or of this many words, is prose. A column whose cells are
# this much prose is free text (comments, quotes); a sheet whose columns are at
# least half free text is read as text, not as records.
_PROSE_CHARACTERS = 80
_PROSE_WORDS = 12
_PROSE_COLUMN_SHARE = 0.3
_PROSE_COLUMNS = 0.5
# A header cell left blank still names a column the body fills this much (a
# data frame's unnamed index, say).
_UNNAMED_FILL = 0.5
# A header may repeat this share of its names; repeats are numbered.
_REPEATED_NAMES = 0.2
# Rows of a single text cell label blocks of records when a table of at least
# this many columns has at least this many of them.
_BLOCK_LABEL_MIN_COLUMNS = 3
_BLOCK_LABELS = 2
_MONTHS = 12
# A table is described rather than read when it has this many filled cells and
# at least this share of them are numbers.
DESCRIBE_MIN_CELLS = 10_000
_DESCRIBE_NUMERIC_SHARE = 0.5
# ... and whatever its cells hold, when it has this many: read row by row, a
# table of a few hundred thousand cells is thousands of extraction windows.
DESCRIBE_ALWAYS_CELLS = 200_000
# A text column with at most this many distinct values is a category, and so
# is a column of whole numbers with at most this many, labelled or not (codes,
# ratings).
_DIMENSION_DISTINCT = 50
_CODE_DISTINCT = 12
# A text column of more distinct values than this is not checked for spellings
# of one value.
_GROUP_DISTINCT = 200
# A group of columns sharing a name's stem has at most this many.
_GROUP_COLUMNS = 40
# A survey weight's values average about one.
_WEIGHT_MEAN = (0.2, 5.0)
# A codebook's variable column names at least this many of a table's columns
# (or this share of them), and its names are mostly that table's...
_CODEBOOK_MIN_MATCHES = 2
_CODEBOOK_TABLE_SHARE = 0.3
_CODEBOOK_OWN_SHARE = 0.5
# ... though naming this many of them is enough, however wide the table.
_CODEBOOK_ENOUGH = 5
# A codebook has a header and at least one row, and a few rows per variable -
# one per code - where a long table of records has many.
_CODEBOOK_MIN_ROWS = 2
_CODEBOOK_ROWS_PER_VARIABLE = 60
_CODEBOOK_DATED_SHARE = 0.5
_CODEBOOK_UNIQUE_CODES = 0.9
# A codebook's code column is mostly short codes.
_CODE_CHARACTERS = 12
_CODE_SHARE = 0.8
# How much a description lists.
_DESCRIPTION_LINES = 300
_DESCRIPTION_VALUE_LABELS = 8
_DESCRIPTION_TEXT = 160

_NUMBER_RE = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")
# Numbers as people write them: with a currency or percent sign, thousands
# separated by commas (1,234.50) or by points with a decimal comma (1.234,50),
# or a decimal comma alone (12,5).
_CURRENCY_RE = re.compile(r"^[$€£¥₹]\s*|\s*(?:[$€£¥₹%]|EUR|USD|GBP|CHF|DKK|SEK|NOK)$")
_GROUPED_POINT_RE = re.compile(r"[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?")
_GROUPED_COMMA_RE = re.compile(r"[+-]?\d{1,3}(?:\.\d{3})+(?:,\d+)?")
_DECIMAL_COMMA_RE = re.compile(r"[+-]?\d+,(?:\d{1,2}|\d{4,})")
# A number written with a meaningful leading zero (a postcode, "007") or more
# digits than a float keeps (an order number) is a code, kept as its text.
_ZERO_CODE_RE = re.compile(r"0\d+")
_LONG_INTEGER_RE = re.compile(r"[+-]?\d{16,}")
# Codes with leading zeros are kept as text when this share of a column's
# numbers write one and its numbers mostly have one length (a postcode, an id).
_ZERO_CODE_SHARE = 0.05
_CODE_LENGTH_SHARE = 0.9
# What a blank is written as in exported data.
_MISSING = frozenset(
    {"na", "n/a", "#n/a", "null", "none", "nan", "-", "--", ".", "nd", "n.d.", "missing", "?"}
)
# A row that totals the rows above it, or names the block below it, marks a
# report's layout: its rows are not all records.
_TOTAL_RE = re.compile(
    r"(?:grand\s+|sub-?)?totals?|sum|all|σ|gesamt|insgesamt|summe|i alt|total général",
    re.IGNORECASE,
)
_IDENTIFIER_RE = re.compile(
    r"(?:^|[_\s.-])(?:id|uid|uuid|respid|resp_id|respondent(?:_?id)?|record_?id|serial|case_?id"
    r"|[a-z]+[_\s.-](?:no|nr|num)"
    r"|(?:record|case|order|sample|patient|subject|invoice|ticket|item|account|customer)"
    r"[_\s.-]?number)$",
    re.IGNORECASE,
)
# A survey weight is named as one: "weight", "wgt", "final_weight", "w_total".
# A measured weight ("birth_weight", "sample_weight_g") is not.
_WEIGHT_RE = re.compile(
    r"^(?:(?:final|survey|sample|design|base|post|trim(?:med)?|strat|rake|raking|cal(?:ibrated)?"
    r"|pop|population|rim|nonresponse|nr|panel|cell|expansion|projection)"
    r"[_\s.-]?)*(?:weight|weights|weighting|wgt|wght|wt)"
    r"(?:[_\s.-]?(?:\d+|w\d+|wave\d*|final|total|factor|var|tot))*$",
    re.IGNORECASE,
)
_YEAR_RE = re.compile(r"1[89]\d\d|2[01]\d\d")
# A censored measurement - below or above what an assay reports ("<0.05",
# "> 1000") - is no number, but no sign that a column of numbers is text.
_CENSORED_RE = re.compile(r"[<>≤≥]\s*=?\s*[\d.,]+.*")
# A column named with a unit ("dose_mg", "length (cm)", "price_eur") holds a
# quantity, however few its values.
_UNIT_RE = re.compile(
    r"(?:[_\s.(-])(?:mg|g|kg|µg|ug|ml|l|mm|cm|m|km|s|sec|secs|min|mins|h|hrs|hours|days|"
    r"eur|usd|gbp|chf|dkk|sek|nok|pct|percent|%|°c|degc|hpa|bpm|mmhg|kcal|kwh)\)?$",
    re.IGNORECASE,
)
# Dates as data files write them: ISO (2024-03-15, 2024-03-15T10:30:00,
# 2024/03/15), day first with points (15.03.2024), and with slashes either way
# round when a column's values settle which.
_ISO_DATE_RE = re.compile(
    r"(\d{4})[-/](\d{1,2})[-/](\d{1,2})(?:[T ](\d{1,2}):(\d{2})(?::(\d{2})(?:\.\d+)?)?)?"
    r"(?:Z|[+-]\d{2}:?\d{2})?"
)
_DOTTED_DATE_RE = re.compile(
    r"(\d{1,2})\.(\d{1,2})\.(\d{4})(?:[ T](\d{1,2}):(\d{2})(?::(\d{2}))?)?"
)
_SLASHED_DATE_RE = re.compile(r"(\d{1,2})/(\d{1,2})/(\d{4})(?:[ T](\d{1,2}):(\d{2})(?::(\d{2}))?)?")


@dataclass
class SheetGrid:
    """A sheet's cells as text, row by row, as its parser read them.

    ``rows`` keeps each row's cells under their columns (an empty string for a
    gap).
    """

    name: str | None
    page_number: int
    rows: list[list[str]]


@dataclass
class _Candidate:
    grid: SheetGrid
    header: list[str]
    positions: list[int]
    body: list[list[str]]
    numeric_cells: int = 0
    filled_cells: int = 0
    # The heading each record sits under, when rows of one text cell head
    # blocks of records (see ``_sections``).
    sections: list[str] | None = None


@dataclass
class _Codebook:
    sheet: str | None
    labels: dict[str, str] = field(default_factory=dict)
    questions: dict[str, str] = field(default_factory=dict)
    value_labels: dict[str, dict[str, str]] = field(default_factory=dict)


@dataclass
class ColumnSource:
    """One column as a file gives it: its values and what is known of their meaning.

    A sheet's columns come from its cells and its codebook; a statistical or
    columnar file's from its own schema and labels. ``level`` is the
    measurement level a file declares - "nominal", "ordinal" or "scale" - when
    it does.
    """

    name: str
    values: list[DataValue]
    label: str | None = None
    question: str | None = None
    value_labels: dict[str, str] = field(default_factory=dict)
    level: str | None = None


@dataclass
class DataTableRead:
    """What a file's sheets hold as data, and which pages read as descriptions."""

    tables: list[DataTable]
    # Page number to the text that page reads as, for each described table and
    # for each codebook whose table is described.
    pages: dict[int, str]


def read_data_tables(sheets: Sequence[SheetGrid], file_name: str) -> DataTableRead:
    """Find every data table among a file's sheets, with what its codebook says."""

    candidates = [candidate for grid in sheets if (candidate := _candidate(grid)) is not None]
    tables: list[DataTable] = []
    pages: dict[int, str] = {}
    codebook_pages: set[int] = set()
    for candidate in candidates:
        codebook, codebook_page = _find_codebook(candidate, sheets)
        table = _table(candidate, codebook)
        tables.append(table)
        if codebook_page is not None:
            codebook_pages.add(codebook_page)
        if table.described:
            pages[table.page_number] = describe_data_table(table, file_name)
            if codebook_page is not None:
                pages.setdefault(
                    codebook_page,
                    f'Codebook of the data table "{table.name}" in {file_name}: what its '
                    "columns and coded values mean. Its labels are part of that table's "
                    "description.",
                )
    # A sheet that is only a codebook is not a table of its own.
    tables = [table for table in tables if table.page_number not in codebook_pages]
    return DataTableRead(tables=tables, pages=pages)


# A column's values are stored in segments of this many rows, bounding every
# stored value however long a table is.
DATA_VALUE_SEGMENT_ROWS = 50_000
# A column's profile lists at most this many of its commonest values.
_PROFILE_TOP_VALUES = 12


def column_profile(
    values: Sequence[DataValue], spellings: dict[str, list[str]] | None = None
) -> dict[str, object]:
    """What a column's values look like, for matching a question to it unread.

    ``answered`` counts rows with a value and ``numbers`` those that are
    numbers; ``distinct`` counts different values; ``zeros`` says whether a 0
    occurs (a ticked option that records 0 marks who was asked). ``min``,
    ``max`` and ``mean`` are over the numbers; ``top`` lists the commonest
    values as codes with their counts, commonest first. ``spellings`` lists,
    under a value, the other spellings of it the column was merged from.
    """

    present = [value for value in values if value is not None]
    numbers = [value for value in present if isinstance(value, float)]
    counts = Counter(_code(value) for value in present)
    return {
        "answered": len(present),
        "numbers": len(numbers),
        "distinct": len(counts),
        "zeros": any(value == 0 for value in numbers),
        "min": min(numbers) if numbers else None,
        "max": max(numbers) if numbers else None,
        "mean": math.fsum(numbers) / len(numbers) if numbers else None,
        "top": [[value, count] for value, count in counts.most_common(_PROFILE_TOP_VALUES)],
        **({"spellings": spellings} if spellings else {}),
    }


def table_from_columns(
    name: str,
    page_number: int,
    columns: Sequence[ColumnSource],
    *,
    labels_from: str | None = None,
) -> DataTable:
    """A data table from the columns a typed data file declares.

    Statistical and columnar formats (SPSS, Stata, SAS, Parquet, JSON records)
    are tables by construction; their columns' types, roles and groups are
    inferred as a sheet's are. ``labels_from`` says where the labels came from
    (the file's own metadata, say), as a sheet's codebook does.
    """

    built = [_typed_column(index, source) for index, source in enumerate(columns)]
    _assign_groups(built)
    filled = sum(1 for column in built for value in column.values if value is not None)
    numeric = sum(1 for column in built for value in column.values if isinstance(value, float))
    return DataTable(
        name=name,
        sheet=None,
        page_number=page_number,
        row_count=max((len(source.values) for source in columns), default=0),
        columns=built,
        codebook=labels_from,
        described=_described(filled, numeric),
    )


def _described(filled: int, numeric: int) -> bool:
    """Whether a table is too large to read row by row, and reads as its description."""

    return filled >= DESCRIBE_ALWAYS_CELLS or (
        filled >= DESCRIBE_MIN_CELLS and numeric >= _DESCRIBE_NUMERIC_SHARE * filled
    )


def describe_data_table(table: DataTable, file_name: str) -> str:
    """The text a described table's page reads as: its size, columns and codes."""

    lines = [
        f'Data table "{table.name}" in {file_name}: {table.row_count:,} rows, '
        f"{len(table.columns):,} columns. Its values are kept as data and answer "
        "questions by counting, averaging and comparing them."
    ]
    if table.codebook:
        source = f'the sheet "{table.codebook}"' if table.sheet else table.codebook
        lines.append(f"What the columns and codes mean comes from {source}.")
    weights = [column.name for column in table.columns if column.role == "weight"]
    if weights:
        lines.append(f"Weight column: {', '.join(weights)}.")
    lines.append("Columns:")
    listed = 0
    grouped: dict[str, list[DataColumn]] = defaultdict(list)
    order: list[str] = []
    for column in table.columns:
        key = column.group or f"\x00{column.position}"
        if key not in grouped:
            order.append(key)
        grouped[key].append(column)
    for key in order:
        if len(lines) >= _DESCRIPTION_LINES:
            break
        columns = grouped[key]
        listed += len(columns)
        lines.append(_group_line(columns))
    if listed < len(table.columns):
        lines.append(f"... and {len(table.columns) - listed:,} more columns.")
    return "\n".join(lines)


def _group_line(columns: list[DataColumn]) -> str:
    first = columns[0]
    if len(columns) == 1:
        text = first.name
        label = first.label if first.label and first.label != first.question else None
        if label:
            text += f" ({_short(label)})"
        if first.question:
            text += f" - {_short(first.question)}"
        text += f" [{first.role}]"
        if first.value_labels:
            text += ": " + _value_list(first.value_labels)
        return f"- {text}"
    question = first.question or first.group or ""
    items = [
        column.name + (f" = {_short(column.label, 60)}" if column.label else "")
        for column in columns[: _DESCRIPTION_VALUE_LABELS * 2]
    ]
    more = f"; ... {len(columns) - len(items)} more" if len(columns) > len(items) else ""
    roles = "/".join(sorted({column.role for column in columns}))
    head = f"- {_short(question)} " if question else "- "
    return f"{head}[{len(columns)} columns, {roles}]: " + "; ".join(items) + more


def _value_list(labels: dict[str, str]) -> str:
    items = [
        f"{code} = {_short(label, 60)}"
        for code, label in list(labels.items())[:_DESCRIPTION_VALUE_LABELS]
    ]
    more = f"; ... {len(labels) - len(items)} more" if len(labels) > len(items) else ""
    return "; ".join(items) + more


def _short(text: str, limit: int = _DESCRIPTION_TEXT) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def _candidate(grid: SheetGrid) -> _Candidate | None:
    """The sheet as a header and records, when it reads as a data table.

    Each of the first rows that reads as a header is tried, and the one whose
    records pass with the most columns is the header: a title row of two
    cells ("Exported: 2024") reads as a header too, but its records do not.
    """

    rows = [row for row in grid.rows if any(cell.strip() for cell in row)]
    best: _Candidate | None = None
    best_named = 0
    for header_index, header_row in enumerate(rows[:_HEADER_SEARCH_ROWS]):
        if not _is_header(header_row):
            continue
        body = rows[header_index + 1 :]
        if len(body) < MIN_ROWS:
            break
        if _report_layout(body):
            continue
        body, sections = _sections(body)
        if len(body) < MIN_ROWS:
            continue
        positions = _header_positions(header_row, body)
        if len(positions) < MIN_COLUMNS:
            continue
        census = _census(body, set(positions))
        if not census.records() or _echoed(header_row, body):
            continue
        named = sum(
            1 for index in positions if index < len(header_row) and header_row[index].strip()
        )
        if best is None or (named, len(positions)) > (best_named, len(best.positions)):
            best_named = named
            best = _Candidate(
                grid=grid,
                header=_column_names(header_row, positions),
                positions=positions,
                body=body,
                numeric_cells=census.numeric,
                filled_cells=census.filled,
                sections=sections,
            )
    return best


def _sections(body: list[list[str]]) -> tuple[list[list[str]], list[str] | None]:
    """The records, and the heading each sits under when headings break them into blocks.

    A row of one text cell among records that fill several ("Patient journey -
    pathway" above the quotes on it) heads the records below it: it is no
    record, and what it says is the section each of those records is in. A
    table needs a few such rows, each a short text rather than a quote, and
    records of at least three cells, for them to read as headings rather than
    as sparse records.
    """

    def filled(row: list[str]) -> list[str]:
        return [cell.strip() for cell in row if not _blank(cell.strip())]

    headings = {
        index
        for index, row in enumerate(body)
        if len(cells := filled(row)) == 1
        and _number(cells[0]) is None
        and len(cells[0]) < _PROSE_CHARACTERS
        and len(cells[0].split()) < _PROSE_WORDS
    }
    records = [row for index, row in enumerate(body) if index not in headings]
    if len(headings) < _BLOCK_LABELS or not records:
        return body, None
    widths = sorted(len(filled(row)) for row in records)
    if widths[len(widths) // 2] < _BLOCK_LABEL_MIN_COLUMNS:
        return body, None
    sections: list[str] = []
    current = ""
    for index, row in enumerate(body):
        if index in headings:
            current = " ".join(filled(row)[0].split())
        else:
            sections.append(current)
    return records, sections


def _echoed(header: list[str], body: list[list[str]]) -> bool:
    """Whether a row reads as a record: most of its cells recur as values below them."""

    named = [(index, cell.strip()) for index, cell in enumerate(header) if cell.strip()]
    recurring = sum(
        1
        for index, cell in named
        if any(index < len(row) and row[index].strip() == cell for row in body)
    )
    return recurring * 2 > len(named)


def _header_positions(header: list[str], body: list[list[str]]) -> list[int]:
    """The columns a header names, and those it leaves blank that the body fills."""

    width = max(len(header), *(len(row) for row in body))
    filled = Counter(
        index for row in body for index, cell in enumerate(row) if not _blank(cell.strip())
    )
    return [
        index
        for index in range(width)
        if (index < len(header) and header[index].strip())
        or filled[index] >= _UNNAMED_FILL * len(body)
    ]


def _column_names(header: list[str], positions: list[int]) -> list[str]:
    """Each column's name: its header cell, numbered when repeated or left blank.

    Runs of spaces and line breaks a header cell is padded with are one space:
    "Specialty   Derms, GPs" is named as it reads.
    """

    names: list[str] = []
    seen: Counter[str] = Counter()
    for index in positions:
        name = " ".join(header[index].split()) if index < len(header) else ""
        name = name or f"column {index + 1}"
        seen[name.casefold()] += 1
        names.append(name if seen[name.casefold()] == 1 else f"{name} ({seen[name.casefold()]})")
    return names


def _report_layout(body: list[list[str]]) -> bool:
    """Whether the rows are a report's: totals of rows above, or labels of blocks below.

    Summing such rows would count their records twice, so the sheet is read
    as text, not kept as data.
    """

    if any(_TOTAL_RE.fullmatch(_first_text(row).rstrip(":").strip()) for row in body):
        return True
    width = max(len(row) for row in body)
    if width < _BLOCK_LABEL_MIN_COLUMNS:
        return False
    # A row of one text cell in the first column, over records that leave the
    # first column empty, labels the block below it.
    labels = [
        index
        for index, row in enumerate(body[:-1])
        if row
        and row[0].strip()
        and len([cell for cell in row if cell.strip()]) == 1
        and _number(row[0]) is None
        and not _blank(row[0].strip())
        and not (body[index + 1] and body[index + 1][0].strip())
    ]
    return len(labels) >= _BLOCK_LABELS


def _first_text(row: list[str]) -> str:
    return next((cell.strip() for cell in row if cell.strip()), "")


@dataclass
class _Census:
    """What a sheet's body holds: filled, stray, numeric and prose cells, by column."""

    filled: int = 0
    stray: int = 0
    numeric: int = 0
    kinds: dict[int, Counter[str]] = field(default_factory=lambda: defaultdict(Counter))

    def records(self) -> bool:
        """Whether the body reads as records: few strays, consistent columns, not all prose."""

        if self.filled == 0 or self.stray > _STRAY_SHARE * self.filled:
            return False
        used = [counts for counts in self.kinds.values() if counts]
        if not used:
            return False
        prose = sum(
            1 for counts in used if counts["prose"] >= _PROSE_COLUMN_SHARE * sum(counts.values())
        )
        if prose >= _PROSE_COLUMNS * len(used):
            return False
        inconsistent = sum(
            1
            for counts in used
            if counts["number"] < _COLUMN_CONSISTENCY * sum(counts.values())
            and counts["number"] > (1 - _COLUMN_CONSISTENCY) * sum(counts.values())
        )
        allowed = (
            max(1, math.floor(_INCONSISTENT_COLUMN_SHARE * len(used)))
            if len(used) >= _INCONSISTENT_COLUMN_MIN_COLUMNS
            else 0
        )
        return inconsistent <= allowed


def _census(body: list[list[str]], wanted: set[int]) -> _Census:
    census = _Census()
    for row in body:
        for index, cell in enumerate(row):
            value = cell.strip()
            if not value:
                continue
            census.filled += 1
            if index not in wanted:
                census.stray += 1
                continue
            if _blank(value) or _CENSORED_RE.fullmatch(value):
                continue
            if _number(value) is not None:
                census.kinds[index]["number"] += 1
                census.numeric += 1
            elif len(value) >= _PROSE_CHARACTERS or len(value.split()) >= _PROSE_WORDS:
                census.kinds[index]["prose"] += 1
            else:
                census.kinds[index]["text"] += 1
    return census


def _is_header(row: list[str]) -> bool:
    """A header names at least two columns, mostly each once, and not only with numbers.

    A name may be a year heading its column beside names that are words; any
    other number makes the row a record.
    """

    names = [cell.strip() for cell in row if cell.strip()]
    if len(names) < MIN_COLUMNS:
        return False
    numbers = [name for name in names if _NUMBER_RE.fullmatch(name)]
    if len(numbers) == len(names) or any(not _YEAR_RE.fullmatch(name) for name in numbers):
        return False
    # A record holds a date or two among other cells; a header of dates heads
    # a column per day or month.
    dated = len(_dates(names) or {})
    if dated and dated * 2 < len(names):
        return False
    folded = [name.casefold() for name in names]
    return len(folded) - len(set(folded)) <= max(1, _REPEATED_NAMES * len(folded))


def _table(candidate: _Candidate, codebook: _Codebook | None) -> DataTable:
    columns = [
        _column(position, index, name, candidate.body, codebook)
        for index, (position, name) in enumerate(
            zip(candidate.positions, candidate.header, strict=True)
        )
    ]
    if candidate.sections is not None:
        taken = {column.name.casefold() for column in columns}
        name = next(
            label
            for label in ("Section", *(f"Section ({n})" for n in range(2, len(columns) + 3)))
            if label.casefold() not in taken
        )
        values: list[DataValue] = [section or None for section in candidate.sections]
        columns.append(_typed_column(len(columns), ColumnSource(name=name, values=values)))
    _assign_groups(columns)
    _harmonize_roles(columns)
    name = candidate.grid.name or "table"
    return DataTable(
        name=name,
        sheet=candidate.grid.name,
        page_number=candidate.grid.page_number,
        row_count=len(candidate.body),
        columns=columns,
        codebook=codebook.sheet if codebook else None,
        described=_described(candidate.filled_cells, candidate.numeric_cells),
    )


def _column(
    position: int,
    index: int,
    name: str,
    body: list[list[str]],
    codebook: _Codebook | None,
) -> DataColumn:
    raw = [(row[position].strip() if position < len(row) else "") for row in body]
    # A column of codes written as numbers ("007", an 18-digit order number)
    # keeps them as text: as floats they would merge or lose their zeros.
    codes = _codes(raw)
    values: list[DataValue] = [
        None if _blank(cell) else cell if codes else _value(cell) for cell in raw
    ]
    key = _name_key(name)
    return _typed_column(
        index,
        ColumnSource(
            name=name,
            values=values,
            label=codebook.labels.get(key) if codebook else None,
            question=codebook.questions.get(key) if codebook else None,
            value_labels=dict(codebook.value_labels.get(key, {})) if codebook else {},
        ),
    )


def _codes(raw: list[str]) -> bool:
    """Whether a column's numbers are codes that floats would spoil.

    An integer of more than 15 digits loses its last ones as a float; a column
    of fixed-length numbers some of which start with 0 (postcodes, ids) loses
    the zeros. A stray "05" in a column of doses is neither.
    """

    numbers = [cell for cell in raw if cell and _NUMBER_RE.fullmatch(cell)]
    if not numbers:
        return False
    if any(_LONG_INTEGER_RE.fullmatch(cell) for cell in numbers):
        return True
    zeros = sum(1 for cell in numbers if _ZERO_CODE_RE.fullmatch(cell))
    if zeros < _ZERO_CODE_SHARE * len(numbers):
        return False
    lengths = Counter(len(cell) for cell in numbers)
    return lengths.most_common(1)[0][1] >= _CODE_LENGTH_SHARE * len(numbers)


def _typed_column(index: int, source: ColumnSource) -> DataColumn:
    """A column from its values and what is known of their meaning."""

    values = list(source.values)
    present = [value for value in values if value is not None]
    numbers = [value for value in present if isinstance(value, float)]
    censored = sum(
        1 for value in present if isinstance(value, str) and _CENSORED_RE.fullmatch(value)
    )
    dates = _dates([value for value in present if isinstance(value, str)])
    column_type: ColumnType
    if not present:
        column_type = "empty"
    elif numbers and len(numbers) >= _COLUMN_CONSISTENCY * (len(present) - censored):
        column_type = "number"
        # The odd text cell in a numeric column ("n/a", "<0.05") is no value.
        values = [value if isinstance(value, float) else None for value in values]
    elif dates is not None and sum(
        1 for value in present if value in dates
    ) >= _COLUMN_CONSISTENCY * len(present):
        column_type = "date"
        values = [dates.get(value) if isinstance(value, str) else None for value in values]
    else:
        column_type = "text"
        values = [None if value is None else _text(value) for value in values]
    spellings: dict[str, list[str]] = {}
    if column_type == "text" and not source.value_labels and not _IDENTIFIER_RE.search(source.name):
        values, spellings = _merged_spellings(values)
    role = _role(source.name, index, column_type, values, source.value_labels)
    # A file that declares a column's measurement level settles whether its
    # numbers are categories or quantities.
    if source.level == "scale" and role == "dimension" and column_type == "number":
        role = "measure"
    elif source.level in {"nominal", "ordinal"} and role == "measure":
        role = "dimension"
    return DataColumn(
        position=index,
        name=source.name,
        label=source.label,
        question=source.question,
        type=column_type,
        role=role,
        value_labels=dict(source.value_labels),
        spellings=spellings,
        values=values,
    )


# A column names countries when this share of its values and of its rows do,
# and at least two of its values.
_COUNTRY_SHARE = 0.6
_MIN_SPELLINGS = 2


def _merged_spellings(values: list[DataValue]) -> tuple[list[DataValue], dict[str, list[str]]]:
    """A category's values with each value's spellings merged into one.

    Spellings that differ only in case or spacing ("Germany", "germany ") are
    one value, and so, in a column of countries, are a country's names and
    codes ("Germany", "DE"). Each merges into the spelling its rows use most;
    the others are returned under it, so nothing is merged unseen. Free text
    is left as written.
    """

    counts = Counter(value for value in values if isinstance(value, str))
    if not counts or len(counts) > _GROUP_DISTINCT:
        return values, {}
    if any(len(text) >= _PROSE_CHARACTERS for text in counts):
        return values, {}
    keys = {text: " ".join(text.split()).casefold() for text in counts}
    countries = {text: country_key(text) for text in counts}
    named = [text for text, key in countries.items() if key]
    rows = sum(counts[text] for text in named)
    if (
        len(named) >= _MIN_SPELLINGS
        and len(named) >= _COUNTRY_SHARE * len(counts)
        and rows >= _COUNTRY_SHARE * sum(counts.values())
    ):
        keys = {
            text: f"\x00{countries[text]}" if countries[text] else keys[text] for text in counts
        }
    groups: dict[str, list[str]] = defaultdict(list)
    for text in counts:
        groups[keys[text]].append(text)
    canonical: dict[str, str] = {}
    spellings: dict[str, list[str]] = {}
    for members in groups.values():
        chosen = max(members, key=lambda text: (counts[text], len(text), text))
        for text in members:
            canonical[text] = chosen
        others = sorted(text for text in members if text != chosen)
        if others:
            spellings[chosen] = others
    if not spellings:
        return values, {}
    return [canonical[value] if isinstance(value, str) else value for value in values], spellings


def _value(cell: str) -> DataValue:
    if _blank(cell):
        return None
    number = _number(cell)
    return cell if number is None else number


def _blank(cell: str) -> bool:
    """Whether a cell holds no value: empty, or a word for missing ("n/a", "NA", "-")."""

    return not cell or cell.casefold() in _MISSING


def _number(cell: str) -> float | None:
    """The number a cell writes, however it is written; None when it writes none."""

    text = cell.strip()
    if not text:
        return None
    if not _NUMBER_RE.fullmatch(text):
        text = _CURRENCY_RE.sub("", text).strip()
        if _GROUPED_POINT_RE.fullmatch(text):
            text = text.replace(",", "")
        elif _GROUPED_COMMA_RE.fullmatch(text):
            text = text.replace(".", "").replace(",", ".")
        elif _DECIMAL_COMMA_RE.fullmatch(text):
            text = text.replace(",", ".")
        if not _NUMBER_RE.fullmatch(text):
            return None
    number = float(text)
    # A number too large for a float ("1e999") is no number.
    return number if math.isfinite(number) else None


def _dates(texts: list[str]) -> dict[str, str] | None:
    """Each text that writes a date, as its ISO date (and time); None when none do.

    A slashed date is read day first or month first as the column's values
    settle: one whose first part passes 12 is day first, one whose second
    does is month first, and a column that settles neither is left as text.
    """

    if not texts:
        return None
    slashed = [match for text in texts if (match := _SLASHED_DATE_RE.fullmatch(text))]
    day_first: bool | None = None
    if slashed:
        if any(int(match.group(1)) > _MONTHS for match in slashed):
            day_first = True
        elif any(int(match.group(2)) > _MONTHS for match in slashed):
            day_first = False
    found: dict[str, str] = {}
    for text in set(texts):
        iso = _iso_date(text, day_first)
        if iso is not None:
            found[text] = iso
    return found or None


def _iso_date(text: str, day_first: bool | None) -> str | None:
    if match := _ISO_DATE_RE.fullmatch(text):
        year, month, day, hour, minute, second = match.groups()
    elif match := _DOTTED_DATE_RE.fullmatch(text):
        day, month, year, hour, minute, second = match.groups()
    elif (match := _SLASHED_DATE_RE.fullmatch(text)) and day_first is not None:
        first, other, year, hour, minute, second = match.groups()
        day, month = (first, other) if day_first else (other, first)
    else:
        return None
    try:
        moment = datetime(
            int(year), int(month), int(day), int(hour or 0), int(minute or 0), int(second or 0)
        )
    except ValueError:
        return None
    return moment.date().isoformat() if hour is None else moment.isoformat()


def _text(value: DataValue) -> str:
    if isinstance(value, float):
        return _code(value)
    return str(value)


def _code(value: float | str) -> str:
    """A value as a codebook writes it: 1.0 is "1"."""

    if isinstance(value, float):
        return str(int(value)) if value.is_integer() else repr(value)
    text = value.strip()
    if _NUMBER_RE.fullmatch(text):
        return _code(float(text))
    return text


def _role(
    name: str,
    index: int,
    column_type: ColumnType,
    values: list[DataValue],
    labels: dict[str, str],
) -> ColumnRole:
    present = [value for value in values if value is not None]
    distinct = {_text(value) for value in present}
    if column_type == "number" and _WEIGHT_RE.fullmatch(name.strip()) and _weights(present):
        return "weight"
    if column_type == "date":
        return "dimension"
    if _IDENTIFIER_RE.search(name) or (
        index == 0
        and len(present) == len(values)
        and len(distinct) == len(values)
        and len(values) >= MIN_ROWS
        and (column_type == "text" or all(isinstance(v, float) and v.is_integer() for v in present))
    ):
        return "identifier"
    if column_type == "number" and present and distinct <= {"0", "1"} and len(labels) <= 1:
        return "flag"
    if column_type == "number" and not labels and _UNIT_RE.search(name):
        return "measure"
    return _category_or_measure(column_type, present, distinct, labels)


def _weights(present: Sequence[DataValue]) -> bool:
    """Whether a column's values are survey weights: none negative, about 1 on average."""

    numbers = [float(value) for value in present if isinstance(value, float)]
    if not numbers or min(numbers) < 0:
        return False
    return _WEIGHT_MEAN[0] <= sum(numbers) / len(numbers) <= _WEIGHT_MEAN[1]


def _category_or_measure(
    column_type: ColumnType,
    present: Sequence[DataValue],
    distinct: set[str],
    labels: dict[str, str],
) -> ColumnRole:
    if len(labels) > 1:
        return "dimension"
    if column_type == "text":
        # Prose is free text however few its distinct values.
        prose = sum(
            1
            for value in distinct
            if len(value) >= _PROSE_CHARACTERS or len(value.split()) >= _PROSE_WORDS
        )
        if prose >= _PROSE_COLUMN_SHARE * len(distinct):
            return "text"
        return "dimension" if len(distinct) <= _DIMENSION_DISTINCT else "text"
    whole = all(isinstance(value, float) and value.is_integer() for value in present)
    if whole and len(distinct) <= _CODE_DISTINCT and not labels:
        return "dimension"
    return "measure"


def _assign_groups(columns: list[DataColumn]) -> None:
    """Columns answering one question, or sharing a name's stem, form a group.

    A name's stem is its shortest leading run of "_"-separated parts that a few
    other columns share - "S08" for S08_oral_JAK and S08_biologic, but
    "GRID_QS09" rather than "GRID" when hundreds of columns start "GRID_".
    """

    by_question = Counter(column.question for column in columns if column.question)
    for column in columns:
        if column.question and by_question[column.question] > 1:
            column.group = column.question
    loose = [column for column in columns if column.group is None]
    prefixes = Counter(prefix for column in loose for prefix in _prefixes(column.name))
    for column in loose:
        column.group = next(
            (prefix for prefix in _prefixes(column.name) if 1 < prefixes[prefix] <= _GROUP_COLUMNS),
            None,
        )


# Roles a grid's number columns share, decided from all of their values together.
_GRID_ROLES = frozenset({"flag", "dimension", "measure"})
_GRID_MIN_COLUMNS = 2


def _harmonize_roles(columns: list[DataColumn]) -> None:
    """Give the number columns of one group the role their values together settle.

    The options of a grid answer one question on one scale, but each column
    alone holds what its respondents happened to answer: a share column
    holding only 0 and 100 reads as codes, a count column of zeros as a
    flag. Pooled, the grid's values say what all its columns are. A grid
    whose columns a codebook labels with codes keeps each column's role.
    """

    groups: dict[str, list[DataColumn]] = defaultdict(list)
    empty: dict[str, list[DataColumn]] = defaultdict(list)
    for column in columns:
        if column.group and column.type == "number" and column.role in _GRID_ROLES:
            groups[column.group].append(column)
        elif column.group and column.type == "empty":
            empty[column.group].append(column)
    for group, members in groups.items():
        if len(members) < _GRID_MIN_COLUMNS or any(
            len(column.value_labels) > 1 for column in members
        ):
            continue
        pooled = [value for column in members for value in column.values if value is not None]
        distinct = {_text(value) for value in pooled}
        role: ColumnRole
        if distinct <= {"0", "1"}:
            role = "flag"
        else:
            role = _category_or_measure("number", pooled, distinct, {})
        # An option nobody ticked holds no values, but is still one of the grid's.
        for column in [*members, *empty.get(group, [])]:
            column.role = role


def _prefixes(name: str) -> list[str]:
    parts = name.split("_")
    return ["_".join(parts[:length]) for length in range(1, len(parts)) if parts[length - 1]]


def _find_codebook(
    candidate: _Candidate, sheets: Sequence[SheetGrid]
) -> tuple[_Codebook | None, int | None]:
    """The sheet, other than the table's own, whose rows say what its columns mean."""

    names = {_name_key(name) for name in candidate.header}
    best: tuple[int, SheetGrid, list[str], list[list[str]], int] | None = None
    for grid in sheets:
        if grid.page_number == candidate.grid.page_number:
            continue
        rows = [row for row in grid.rows if any(cell.strip() for cell in row)]
        if len(rows) < _CODEBOOK_MIN_ROWS:
            continue
        header, body = rows[0], rows[1:]
        width = max(len(row) for row in rows)
        for column in range(width):
            values = {_name_key(_cell(row, column)) for row in body} - {""}
            if not values:
                continue
            matches = len(values & names)
            # The shape is checked last: it reads the whole sheet.
            if (
                matches
                >= max(
                    _CODEBOOK_MIN_MATCHES, min(_CODEBOOK_ENOUGH, _CODEBOOK_TABLE_SHARE * len(names))
                )
                and matches >= _CODEBOOK_OWN_SHARE * len(values)
                and (best is None or matches > best[0])
                and _codebook_shaped(body, column)
            ):
                best = (matches, grid, header, body, column)
    if best is None:
        return None, None
    _, grid, header, body, variable = best
    return _codebook(grid.name, header, body, variable), grid.page_number


def _codebook_shaped(body: list[list[str]], variable: int) -> bool:
    """Whether a sheet's rows describe variables rather than record their values.

    A codebook gives a variable one row, or one per code; a long table of
    records ("timestamp, variable, value") gives each variable a row per
    record, and its values are no codes.
    """

    per_variable = sorted(
        Counter(key for row in body if (key := _name_key(_cell(row, variable)))).values()
    )
    if not per_variable:
        return False
    median = per_variable[len(per_variable) // 2]
    if median > _CODEBOOK_ROWS_PER_VARIABLE:
        return False
    width = max(len(row) for row in body)
    others = [column for column in range(width) if column != variable]
    # A codebook's texts are labels and questions; a column of dates or
    # timestamps beside the variable makes the sheet a log of readings.
    for column in others:
        texts = [cell for row in body if (cell := _cell(row, column))]
        if texts and len(_dates(texts) or {}) and _dated_share(texts) >= _CODEBOOK_DATED_SHARE:
            return False
    coded = _code_column(body, others)
    if coded is None:
        # Without codes, a codebook has a row per variable.
        return median <= 1
    # A codebook lists each of a variable's codes once; answers repeat them.
    # Any column of numbers that changes within a variable must list each of
    # its values once there - a column the same for the whole variable (its
    # position, say) is no code.
    for column in others:
        if column != coded and _code_column(body, [column]) is None:
            continue
        values: dict[str, Counter[str]] = defaultdict(Counter)
        for row in body:
            if (key := _name_key(_cell(row, variable))) and (value := _cell(row, column)):
                values[key][value] += 1
        varying = [counts for counts in values.values() if len(counts) > 1]
        listed = sum(len(counts) for counts in varying)
        rows = sum(sum(counts.values()) for counts in varying)
        if rows and listed < _CODEBOOK_UNIQUE_CODES * rows:
            return False
    return True


def _dated_share(texts: list[str]) -> float:
    dates = _dates(texts) or {}
    return sum(1 for text in texts if text in dates) / len(texts)


def _codebook(
    sheet: str | None, header: list[str], body: list[list[str]], variable: int
) -> _Codebook:
    width = max(len(row) for row in body)
    others = [column for column in range(width) if column != variable]
    code = _code_column(body, others)
    texts = [column for column in others if column != code]
    groups: dict[str, list[list[str]]] = defaultdict(list)
    for row in body:
        key = _name_key(_cell(row, variable))
        if key:
            groups[key].append(row)
    common = _value_label_column(groups, code, texts)
    asked = _question_column(header, texts)
    found = {
        key: _variable_texts(rows, code, texts, _labels_column(key, rows, code, texts, common))
        for key, rows in groups.items()
    }
    # A text many variables share is the question their grid asks; what is
    # left is what tells each variable apart.
    shared = Counter(
        text for _, constant in found.values() for text in {text for _, text in constant}
    )
    book = _Codebook(sheet=sheet)
    for key, (labels, constant) in found.items():
        if labels:
            book.value_labels[key] = labels
        label, question = _label_and_question(constant, shared, asked)
        if label:
            book.labels[key] = label
        if question:
            book.questions[key] = question
    return book


# What a ticked option's lone label says when it says only that it was ticked.
_TICK_WORDS = frozenset({"yes", "ja", "oui", "si", "sí", "selected", "checked", "ticked", "x"})

# A codebook column headed as the question's wording holds each variable's question.
_QUESTION_HEADER_RE = re.compile(
    r"(?:question|wording|frage|item text|question text|survey question)s?(?:\s*text)?",
    re.IGNORECASE,
)


def _question_column(header: list[str], texts: list[int]) -> int | None:
    """The text column the codebook's header names as the questions' wording, if one."""

    named = [
        column
        for column in texts
        if column < len(header) and _QUESTION_HEADER_RE.fullmatch(" ".join(header[column].split()))
    ]
    return named[0] if len(named) == 1 else None


def _name_key(name: str) -> str:
    """A variable's name as a codebook and a header are matched: case and spacing aside."""

    return " ".join(name.split()).casefold()


def _labels_column(
    key: str, rows: list[list[str]], code: int | None, texts: list[int], common: int | None
) -> int | None:
    """Where one variable's value labels are: most use one column, some another.

    A variable whose coded rows leave the common column empty has its labels
    in whichever text changes with its code.
    """

    if code is None or common is None:
        return common
    coded = [row for row in rows if _cell(row, code)]
    if len(coded) > 1 and not any(_cell(row, common) for row in coded):
        return _value_label_column({key: rows}, code, texts)
    return common


def _variable_texts(
    rows: list[list[str]], code: int | None, texts: list[int], value_column: int | None
) -> tuple[dict[str, str], list[tuple[int, str]]]:
    """One variable's value labels, and the texts that hold for the whole variable.

    Each text that holds is given with its column; a lone coded option's
    label, which also names the column ("1 = Oral JAK inhibitors"), is given
    with column -1.
    """

    labels: dict[str, str] = {}
    constant: list[tuple[int, str]] = []
    if value_column is not None:
        for row in rows:
            text = _cell(row, value_column)
            code_value = _cell(row, code)
            if code_value and text:
                label = _value_label(_code(code_value), text)
                if label:
                    labels[_code(code_value)] = label
            elif text:
                constant.append((value_column, text))
    for column in texts:
        if column == value_column and code is not None:
            continue
        seen = {_cell(row, column) for row in rows} - {""}
        if len(seen) == 1:
            constant.append((column, next(iter(seen))))
    if len(labels) == 1:
        constant.append((-1, next(iter(labels.values()))))
    return labels, constant


def _value_label(code: str, text: str) -> str | None:
    """A coded value's label without the code a codebook writes around it.

    "1 = Strongly disagree 1" labels code 1 "Strongly disagree"; a label that
    only repeats its code ("2" for 2) labels nothing.
    """

    label = " ".join(text.split())
    escaped = re.escape(code)
    label = re.sub(rf"^{escaped}\s*[=:.)\-]\s*", "", label)
    label = re.sub(rf"\s+{escaped}$", "", label).strip()
    return label if label and label != code else None


def _code_column(body: list[list[str]], columns: Iterable[int]) -> int | None:
    best: tuple[float, int] | None = None
    for column in columns:
        values = [_cell(row, column) for row in body]
        present = [value for value in values if value]
        if len(present) < 0.2 * len(values):
            continue
        # Codes are short whole numbers: 1 = Germany, 99 = don't know.
        short = sum(
            1
            for value in present
            if len(value) <= _CODE_CHARACTERS
            and _NUMBER_RE.fullmatch(value)
            and float(value).is_integer()
        )
        share = short / len(present)
        if share >= _CODE_SHARE and (best is None or share > best[0]):
            best = (share, column)
    return best[1] if best else None


def _value_label_column(
    groups: dict[str, list[list[str]]], code: int | None, texts: list[int]
) -> int | None:
    """The text column that changes with a variable's code: its values' labels."""

    if code is None or not texts:
        return None
    varies: Counter[int] = Counter()
    present: Counter[int] = Counter()
    for rows in groups.values():
        coded = [row for row in rows if _cell(row, code)]
        for column in texts:
            seen = [_cell(row, column) for row in coded if _cell(row, column)]
            present[column] += len(seen)
            if len(set(seen)) > 1:
                varies[column] += 1
    if varies:
        return max(texts, key=lambda column: (varies[column], present[column]))
    return max(texts, key=lambda column: present[column]) if any(present.values()) else None


def _label_and_question(
    texts: list[tuple[int, str]], shared: Counter[str], asked: int | None
) -> tuple[str | None, str | None]:
    """A variable's label and question from the texts that hold for it.

    The question is the text in the column the header names as the
    question's, or else the question-like text (a "?" or prose) the most
    variables share - a grid's stem repeats across its items, while the item
    ("Topical corticosteroids", a statement to agree with) is the variable's
    own. Every other text is part of the label, in the codebook's column
    order: a grid of therapies by severity labels each column with both, and
    a grid of products by attribute names the product its ticked option
    stands for ("1 = Alitretinoin") beside the attribute. A tick that only
    says it was ticked ("1 = Yes") adds nothing.
    """

    unique: dict[str, int] = {}
    for column, text in texts:
        unique.setdefault(" ".join(text.split()), column)
    unique.pop("", None)
    if not unique:
        return None, None
    question = next((text for text, column in unique.items() if column == asked), None)
    if question is None:
        candidates = [
            text for text in unique if text.endswith("?") or len(text) > _PROSE_CHARACTERS
        ]
        question = (
            max(candidates, key=lambda text: (shared[text], len(text))) if candidates else None
        )
    rest = [
        text
        for text, column in unique.items()
        if text != question and not (column == -1 and text.casefold() in _TICK_WORDS)
    ]
    return (" - ".join(rest) if rest else None), question


def _cell(row: list[str], column: int | None) -> str:
    if column is None or column >= len(row):
        return ""
    return row[column].strip()
