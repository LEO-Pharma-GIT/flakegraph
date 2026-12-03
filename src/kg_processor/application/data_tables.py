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
# A column holds one kind of value when this share of its cells do, and a
# sheet is a table when this share of its columns hold one kind.
_COLUMN_CONSISTENCY = 0.95
_TABLE_CONSISTENCY = 0.9
# Cells past the header's columns, as a share of the filled cells, that a table
# may carry (a stray total, a note) before the sheet reads as a layout instead.
_STRAY_SHARE = 0.02
# A cell this long, or of this many words, is prose; a sheet whose filled cells
# are this much prose is read as text (quotes, comments, a narrative).
_PROSE_CHARACTERS = 80
_PROSE_WORDS = 12
_PROSE_SHARE = 0.1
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
# A codebook has a header and at least one row.
_CODEBOOK_MIN_ROWS = 2
# A codebook's code column is mostly short codes.
_CODE_CHARACTERS = 12
_CODE_SHARE = 0.8
# How much a description lists.
_DESCRIPTION_LINES = 300
_DESCRIPTION_VALUE_LABELS = 8
_DESCRIPTION_TEXT = 160

_NUMBER_RE = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")
_IDENTIFIER_RE = re.compile(
    r"(?:^|[_\s.-])(?:id|uid|uuid|respid|resp_id|respondent(?:_?id)?|record(?:_?id)?|serial|case(?:_?id)?)$",
    re.IGNORECASE,
)
_WEIGHT_RE = re.compile(
    r"(?:^|[_\s.-])(?:weight|weighting|wgt|wght|wt)(?:$|[_\s.-]|\d)", re.IGNORECASE
)


@dataclass
class SheetGrid:
    """A sheet's cells as text, row by row, as its parser read them.

    ``rows`` keeps each row's cells under their columns (an empty string for a
    gap); ``drawings`` says whether a chart or picture sits on the sheet.
    """

    name: str | None
    page_number: int
    rows: list[list[str]]
    drawings: bool = False


@dataclass
class _Candidate:
    grid: SheetGrid
    header: list[str]
    positions: list[int]
    body: list[list[str]]
    numeric_cells: int = 0
    filled_cells: int = 0


@dataclass
class _Codebook:
    sheet: str | None
    labels: dict[str, str] = field(default_factory=dict)
    questions: dict[str, str] = field(default_factory=dict)
    value_labels: dict[str, dict[str, str]] = field(default_factory=dict)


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
        if codebook_page is not None and codebook_page == candidate.grid.page_number:
            continue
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


def column_profile(values: Sequence[DataValue]) -> dict[str, object]:
    """What a column's values look like, for matching a question to it unread.

    ``answered`` counts rows with a value and ``numbers`` those that are
    numbers; ``distinct`` counts different values; ``zeros`` says whether a 0
    occurs (a ticked option that records 0 marks who was asked). ``min``,
    ``max`` and ``mean`` are over the numbers; ``top`` lists the commonest
    values as codes with their counts, commonest first.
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
    }


def describe_data_table(table: DataTable, file_name: str) -> str:
    """The text a described table's page reads as: its size, columns and codes."""

    lines = [
        f'Data table "{table.name}" in {file_name}: {table.row_count:,} rows, '
        f"{len(table.columns):,} columns. Its values are kept as data and answer "
        "questions by counting, averaging and comparing them."
    ]
    if table.codebook:
        lines.append(f'What the columns and codes mean comes from the sheet "{table.codebook}".')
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
    """The sheet as a header and records, when it reads as a data table."""

    if grid.drawings:
        return None
    rows = [row for row in grid.rows if any(cell.strip() for cell in row)]
    header_index = next(
        (index for index, row in enumerate(rows[:_HEADER_SEARCH_ROWS]) if _is_header(row)),
        None,
    )
    if header_index is None:
        return None
    header_row = rows[header_index]
    positions = [index for index, cell in enumerate(header_row) if cell.strip()]
    body = rows[header_index + 1 :]
    if len(positions) < MIN_COLUMNS or len(body) < MIN_ROWS:
        return None
    census = _census(body, set(positions))
    if not census.records():
        return None
    return _Candidate(
        grid=grid,
        header=[header_row[index].strip() for index in positions],
        positions=positions,
        body=body,
        numeric_cells=census.numeric,
        filled_cells=census.filled,
    )


@dataclass
class _Census:
    """What a sheet's body holds: filled, stray, numeric and prose cells, by column."""

    filled: int = 0
    stray: int = 0
    numeric: int = 0
    prose: int = 0
    kinds: dict[int, Counter[str]] = field(default_factory=lambda: defaultdict(Counter))

    def records(self) -> bool:
        """Whether the body reads as records: few strays, little prose, consistent columns."""

        if self.filled == 0 or self.stray > _STRAY_SHARE * self.filled:
            return False
        if self.prose >= _PROSE_SHARE * self.filled:
            return False
        used = [counts for counts in self.kinds.values() if counts]
        consistent = sum(
            1
            for counts in used
            if max(counts.values()) >= _COLUMN_CONSISTENCY * sum(counts.values())
        )
        return bool(used) and consistent >= _TABLE_CONSISTENCY * len(used)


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
            kind = "number" if _NUMBER_RE.fullmatch(value) else "text"
            census.kinds[index][kind] += 1
            if kind == "number":
                census.numeric += 1
            elif len(value) >= _PROSE_CHARACTERS or len(value.split()) >= _PROSE_WORDS:
                census.prose += 1
    return census


def _is_header(row: list[str]) -> bool:
    """A header names at least two columns, each once, and none is a number."""

    names = [cell.strip() for cell in row if cell.strip()]
    if len(names) < MIN_COLUMNS:
        return False
    if any(_NUMBER_RE.fullmatch(name) for name in names):
        return False
    folded = [name.casefold() for name in names]
    return len(set(folded)) == len(folded)


def _table(candidate: _Candidate, codebook: _Codebook | None) -> DataTable:
    columns = [
        _column(position, index, name, candidate.body, codebook)
        for index, (position, name) in enumerate(
            zip(candidate.positions, candidate.header, strict=True)
        )
    ]
    _assign_groups(columns)
    described = candidate.filled_cells >= DESCRIBE_ALWAYS_CELLS or (
        candidate.filled_cells >= DESCRIBE_MIN_CELLS
        and candidate.numeric_cells >= _DESCRIBE_NUMERIC_SHARE * candidate.filled_cells
    )
    name = candidate.grid.name or "table"
    return DataTable(
        name=name,
        sheet=candidate.grid.name,
        page_number=candidate.grid.page_number,
        row_count=len(candidate.body),
        columns=columns,
        codebook=codebook.sheet if codebook else None,
        described=described,
    )


def _column(
    position: int,
    index: int,
    name: str,
    body: list[list[str]],
    codebook: _Codebook | None,
) -> DataColumn:
    raw = [(row[position].strip() if position < len(row) else "") for row in body]
    values: list[DataValue] = [_value(cell) for cell in raw]
    present = [value for value in values if value is not None]
    numbers = [value for value in present if isinstance(value, float)]
    column_type: ColumnType = (
        "empty"
        if not present
        else "number"
        if len(numbers) >= _COLUMN_CONSISTENCY * len(present)
        else "text"
    )
    if column_type == "number" and len(numbers) < len(present):
        # The odd text cell in a numeric column ("n/a", "-") is no value.
        values = [value if isinstance(value, float) else None for value in values]
    elif column_type == "text":
        values = [None if value is None else _text(value) for value in values]
    key = name.casefold()
    labels = dict(codebook.value_labels.get(key, {})) if codebook else {}
    label = codebook.labels.get(key) if codebook else None
    question = codebook.questions.get(key) if codebook else None
    role = _role(name, index, column_type, values, labels)
    return DataColumn(
        position=index,
        name=name,
        label=label,
        question=question,
        type=column_type,
        role=role,
        value_labels=labels,
        values=values,
    )


def _value(cell: str) -> DataValue:
    if not cell:
        return None
    if _NUMBER_RE.fullmatch(cell):
        number = float(cell)
        # A number too large for a float ("1e999") stays as its text.
        return number if math.isfinite(number) else cell
    return cell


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
    if column_type == "number" and _WEIGHT_RE.search(name) and _weights(present):
        return "weight"
    if _IDENTIFIER_RE.search(name) or (
        index == 0
        and len(present) == len(values)
        and len(distinct) == len(values)
        and len(values) >= MIN_ROWS
    ):
        return "identifier"
    if column_type == "number" and present and distinct <= {"0", "1"} and len(labels) <= 1:
        return "flag"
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


def _prefixes(name: str) -> list[str]:
    parts = name.split("_")
    return ["_".join(parts[:length]) for length in range(1, len(parts)) if parts[length - 1]]


def _find_codebook(
    candidate: _Candidate, sheets: Sequence[SheetGrid]
) -> tuple[_Codebook | None, int | None]:
    """The sheet, other than the table's own, whose rows say what its columns mean."""

    names = {name.casefold() for name in candidate.header}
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
            values = {_cell(row, column).casefold() for row in body} - {""}
            if not values:
                continue
            matches = len(values & names)
            if (
                matches
                >= max(
                    _CODEBOOK_MIN_MATCHES, min(_CODEBOOK_ENOUGH, _CODEBOOK_TABLE_SHARE * len(names))
                )
                and matches >= _CODEBOOK_OWN_SHARE * len(values)
                and (best is None or matches > best[0])
            ):
                best = (matches, grid, header, body, column)
    if best is None:
        return None, None
    _, grid, _, body, variable = best
    return _codebook(grid.name, body, variable), grid.page_number


def _codebook(sheet: str | None, body: list[list[str]], variable: int) -> _Codebook:
    width = max(len(row) for row in body)
    others = [column for column in range(width) if column != variable]
    code = _code_column(body, others)
    texts = [column for column in others if column != code]
    groups: dict[str, list[list[str]]] = defaultdict(list)
    for row in body:
        key = _cell(row, variable).casefold()
        if key:
            groups[key].append(row)
    common = _value_label_column(groups, code, texts)
    book = _Codebook(sheet=sheet)
    for key, rows in groups.items():
        labels, constant = _variable_texts(
            rows, code, texts, _labels_column(key, rows, code, texts, common)
        )
        if labels:
            book.value_labels[key] = labels
        label, question = _label_and_question(constant)
        if label:
            book.labels[key] = label
        if question:
            book.questions[key] = question
    return book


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
) -> tuple[dict[str, str], list[str]]:
    """One variable's value labels, and the texts that hold for the whole variable."""

    labels: dict[str, str] = {}
    constant: list[str] = []
    if value_column is not None:
        for row in rows:
            text = _cell(row, value_column)
            code_value = _cell(row, code)
            if code_value and text:
                labels[_code(code_value)] = text
            elif text:
                constant.append(text)
    for column in texts:
        if column == value_column and code is not None:
            continue
        seen = {_cell(row, column) for row in rows} - {""}
        if len(seen) == 1:
            constant.append(next(iter(seen)))
    if len(labels) == 1:
        # One coded option ("1 = Oral JAK inhibitors") also names the column.
        constant.append(next(iter(labels.values())))
    return labels, constant


def _code_column(body: list[list[str]], columns: Iterable[int]) -> int | None:
    best: tuple[float, int] | None = None
    for column in columns:
        values = [_cell(row, column) for row in body]
        present = [value for value in values if value]
        if len(present) < 0.2 * len(values):
            continue
        short = sum(
            1 for value in present if len(value) <= _CODE_CHARACTERS and _NUMBER_RE.fullmatch(value)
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


def _label_and_question(texts: list[str]) -> tuple[str | None, str | None]:
    unique = list(dict.fromkeys(" ".join(text.split()) for text in texts if text.strip()))
    if not unique:
        return None, None
    questions = [text for text in unique if text.endswith("?") or len(text) > _PROSE_CHARACTERS]
    question = max(questions, key=len) if questions else None
    rest = [text for text in unique if text != question]
    label = min(rest, key=len) if rest else None
    return label, question


def _cell(row: list[str], column: int | None) -> str:
    if column is None or column >= len(row):
        return ""
    return row[column].strip()
