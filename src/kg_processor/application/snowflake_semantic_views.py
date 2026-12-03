# SPDX-License-Identifier: Apache-2.0
"""Each data table as a Snowflake table and semantic view, for Cortex Analyst and BI.

A graph keeps a data table's values in ``KG_DATA_VALUE`` - JSON segments of
each column - which Ask reads a few columns at a time. Snowflake's own tools
read relational tables and semantic views. After a graph is written, each of
its data tables is therefore built in Snowflake as a table of rows
(``KG_DT_<id>``), from ``KG_DATA_VALUE`` inside Snowflake, and described by a
semantic view (``KG_SV_<id>``): its number columns as facts, its categories,
dates and texts as dimensions - a coded column labelled by its codebook - and
its named measures (``application.data_table_models``) as metrics, weighted by
the table's weight column as Ask weighs them.

A table of thousands of columns is built with at most ``MAX_VIEW_COLUMNS`` of
them, the ones a question most likely needs: its keys, weight and time column,
then its categories, quantities and dates, the most answered first. Every
column stays in ``KG_DATA_VALUE`` for Ask.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

MAX_VIEW_COLUMNS = 400
_IDENTIFIER_LENGTH = 48
_COMMENT_LENGTH = 900
_CATEGORY_ROLES = ("identifier", "weight", "dimension", "flag")
_ROLE_ORDER = {"identifier": 0, "weight": 1, "dimension": 3, "measure": 4, "flag": 5, "text": 6}
_UNSAFE_IDENTIFIER = re.compile(r"[^A-Za-z0-9]+")
_ISO_DATE = re.compile(r"^\d{4}(-\d{2}(-\d{2}([T ]\d{2}(:\d{2}(:\d{2})?)?)?)?)?$")


@dataclass(frozen=True)
class ViewColumn:
    """One column of a data table as its Snowflake table and view name it."""

    row: Mapping[str, Any]
    identifier: str

    @property
    def kind(self) -> str:
        """The column's type: number, text or date."""
        return str(self.row.get("type") or "")

    @property
    def role(self) -> str:
        """The column's role in its table."""
        return str(self.row.get("role") or "")

    @property
    def fact(self) -> str:
        """The view's name for the column as a fact."""
        return f"f_{self.identifier.lower()}"

    @property
    def dimension(self) -> str:
        """The view's name for the column as a dimension."""
        return f"d_{self.identifier.lower()}"


def object_names(table_id: str) -> tuple[str, str]:
    """The Snowflake table and semantic view a data table is built as."""

    key = table_id.removeprefix("data_table_").upper()
    return f"KG_DT_{key}", f"KG_SV_{key}"


def view_columns(
    table: Mapping[str, Any], columns: Sequence[Mapping[str, Any]]
) -> list[ViewColumn]:
    """The columns a table's view holds: at most ``MAX_VIEW_COLUMNS``, the most needed first."""

    special = {str(table.get("time_column") or "")}
    special |= set(_json_list(table.get("key_columns_json")))
    measured = {
        column
        for measure in _json_list(table.get("measures_json"))
        if isinstance(measure, dict)
        for column in [
            *measure.get("columns", []),
            *(item.get("column") for item in measure.get("filters", []) if isinstance(item, dict)),
        ]
    }

    # A ticked option's question's other options give its base (who was asked it).
    questions = {
        _question(row) for row in columns if row.get("name") in measured and _question(row)
    }
    measured |= {
        str(row.get("name"))
        for row in columns
        if row.get("role") == "flag" and _question(row) and _question(row) in questions
    }

    def priority(row: Mapping[str, Any]) -> tuple[int, int, int]:
        name = str(row.get("name"))
        named = (
            0 if name in special or row.get("role") == "weight" else 1 if name in measured else 2
        )
        answered = int(_json_object(row.get("profile_json")).get("answered") or 0)
        return (named, _ROLE_ORDER.get(str(row.get("role")), 9), -answered)

    usable = [row for row in columns if row.get("type") != "empty"]
    chosen = sorted(usable, key=priority)[:MAX_VIEW_COLUMNS]
    chosen.sort(key=lambda row: int(row.get("position") or 0))
    return [ViewColumn(row, _identifier(row)) for row in chosen]


def build_table_statement(
    table: Mapping[str, Any], columns: Sequence[ViewColumn]
) -> tuple[str, list[object]]:
    """CTAS that builds a data table's rows from its value segments, inside Snowflake."""

    table_name, _ = object_names(str(table["id"]))
    selects = ",\n  ".join(
        f"MAX(IFF(COLUMN_ID = {_literal(str(column.row['id']))}, {_cast(column)}, NULL)) "
        f"AS {column.identifier}"
        for column in columns
    )
    ids = ", ".join(_literal(str(column.row["id"])) for column in columns)
    sql = (
        f"CREATE OR REPLACE TABLE {table_name} AS\n"
        "WITH CELLS AS (\n"
        "  SELECT v.COLUMN_ID, v.ROW_START + f.INDEX AS ROW_INDEX, f.VALUE AS V\n"
        "  FROM KG_DATA_VALUE v, LATERAL FLATTEN(INPUT => PARSE_JSON(v.VALUES_JSON)) f\n"
        f"  WHERE v.GRAPH_ID = ? AND v.TABLE_ID = ? AND v.COLUMN_ID IN ({ids})\n"
        ")\n"
        f"SELECT ROW_INDEX,\n  {selects}\nFROM CELLS GROUP BY ROW_INDEX"
    )
    return sql, [str(table["graph_id"]), str(table["id"])]


def build_semantic_view_statement(
    table: Mapping[str, Any],
    columns: Sequence[ViewColumn],
    file_name: str | None = None,
    table_columns: Sequence[Mapping[str, Any]] | None = None,
) -> str:
    """The semantic view of a built data table: facts, dimensions and metrics.

    ``table_columns`` are all the table's columns, of which a ticked option's
    question's other options are found; without them, those in the view."""

    table_name, view_name = object_names(str(table["id"]))
    by_name = {str(column.row.get("name")): column for column in columns}
    weight = next((column for column in columns if column.role == "weight"), None)
    described = " ".join(
        part
        for part in (
            str(table.get("description") or ""),
            f"One row per {table['grain']}." if table.get("grain") else "",
            f"From {file_name}." if file_name else "",
        )
        if part
    )
    facts = [
        f"t.{column.fact} AS {column.identifier} COMMENT = {_comment(_column_comment(column))}"
        for column in columns
        if column.kind == "number"
    ]
    dimensions = [
        f"t.{column.dimension} AS {_dimension_expression(column)}"
        f"{_synonyms(column)} COMMENT = {_comment(_column_comment(column))}"
        for column in columns
        if column.role in _CATEGORY_ROLES or column.kind in {"date", "text"}
    ]
    weight_expression = f"COALESCE(t.{weight.fact}, 0)" if weight else "1"
    metrics = [
        f"t.row_count AS SUM({weight_expression}) COMMENT = "
        + _comment("Rows" + (f", weighted by {weight.row.get('name')}" if weight else ""))
    ]
    names = {"row_count"}
    for index, measure in enumerate(_json_list(table.get("measures_json"))):
        if not isinstance(measure, dict):
            continue
        expression = metric_expression(
            measure,
            by_name,
            weight_expression,
            table_columns if table_columns is not None else [c.row for c in columns],
        )
        if expression is None:
            continue
        safe = _UNSAFE_IDENTIFIER.sub("_", str(measure.get("name") or "")).strip("_").lower()
        name = f"m_{safe or 'measure'}"[: _IDENTIFIER_LENGTH - 4]
        if name in names:
            name = f"{name}_{index}"
        names.add(name)
        comment = f"{measure.get('description') or measure.get('name')} (proposed from the columns)"
        metrics.append(f"t.{name} AS {expression} COMMENT = {_comment(comment)}")
    sections = [
        f"TABLES ( t AS {table_name} PRIMARY KEY (ROW_INDEX)"
        f" WITH SYNONYMS = ({_literal(str(table.get('name') or 'data table'))})"
        f" COMMENT = {_comment(described or str(table.get('name') or 'Data table'))} )",
    ]
    if facts:
        sections.append("FACTS (\n    " + ",\n    ".join(facts) + "\n  )")
    if dimensions:
        sections.append("DIMENSIONS (\n    " + ",\n    ".join(dimensions) + "\n  )")
    sections.append("METRICS (\n    " + ",\n    ".join(_unique(metrics)) + "\n  )")
    return (
        f"CREATE OR REPLACE SEMANTIC VIEW {view_name}\n  "
        + "\n  ".join(sections)
        + f"\n  COMMENT = {_comment(described or 'Data table ' + str(table.get('name')))}"
    )


def drop_statements(table_ids: Sequence[str]) -> list[str]:
    """Drop what a data table was built as in Snowflake: its semantic view, then its table."""

    statements = []
    for table_id in table_ids:
        table_name, view_name = object_names(table_id)
        statements += [
            f"DROP SEMANTIC VIEW IF EXISTS {view_name}",
            f"DROP TABLE IF EXISTS {table_name}",
        ]
    return statements


def metric_expression(
    measure: Mapping[str, Any],
    by_name: Mapping[str, ViewColumn],
    weight: str,
    table_columns: Sequence[Mapping[str, Any]] | None = None,
) -> str | None:
    """A named measure as a semantic view metric, computed as Ask computes it; None when
    it is no single number (a distribution) or uses a column the view leaves out."""

    kind = str(measure.get("measure") or "")
    names = [str(name) for name in measure.get("columns") or []]
    if kind == "distribution" or len(names) > 1 or any(name not in by_name for name in names):
        return None
    conditions = [_filter(item, by_name) for item in measure.get("filters") or []]
    if any(condition is None for condition in conditions):
        return None
    where = " AND ".join(str(condition) for condition in conditions) or "TRUE"
    if kind == "count":
        # Of the rows a column names, those that answered it.
        counted = f"{where} AND {_value(by_name[names[0]])} IS NOT NULL" if names else where
        return f"SUM(IFF({counted}, {weight}, 0))"
    if not names:
        return None
    column = by_name[names[0]]
    if kind == "share":
        rows = table_columns if table_columns is not None else [c.row for c in by_name.values()]
        return _share_metric(measure, column, where, weight, _options(column.row, rows), by_name)
    return _number_metric(kind, column, where, weight) if column.kind == "number" else None


def _value(column: ViewColumn) -> str:
    """A column as a metric reads it: a number as a fact, else as a dimension."""

    return f"t.{column.fact}" if column.kind == "number" else f"t.{column.dimension}"


def _share_metric(
    measure: Mapping[str, Any],
    column: ViewColumn,
    where: str,
    weight: str,
    options: Sequence[Mapping[str, Any]],
    by_name: Mapping[str, ViewColumn],
) -> str | None:
    value = _value(column)
    hit = _share_hit(measure, column, value)
    if hit is None:
        return None
    base = measure.get("base") or _default_base(column, options)
    if base == "asked":
        # Who was asked the question: the rows that ticked any of its options.
        names = [str(option.get("name")) for option in options]
        if any(name not in by_name for name in names):
            return None
        ticked = " OR ".join(f"{_value(by_name[name])} IS NOT NULL" for name in names)
        over = f"{where} AND ({ticked})"
    elif base == "answered":
        over = f"{where} AND {value} IS NOT NULL"
    else:
        over = where
    return f"SUM(IFF({over} AND {hit}, {weight}, 0)) / NULLIF(SUM(IFF({over}, {weight}, 0)), 0)"


def _number_metric(kind: str, column: ViewColumn, where: str, weight: str) -> str | None:
    value = f"t.{column.fact}"
    answered = f"{where} AND {value} IS NOT NULL"
    weighted = weight != "1"
    # Weighted, a row of no weight counts for nothing - not for a minimum either.
    counted = f"{answered} AND {weight} > 0" if weighted else answered
    expressions = {
        "mean": (
            f"SUM(IFF({answered}, {value} * {weight}, 0)) / "
            f"NULLIF(SUM(IFF({answered}, {weight}, 0)), 0)"
        ),
        "sum": f"SUM(IFF({answered}, {value} * {weight}, 0))",
        "min": f"MIN(IFF({counted}, {value}, NULL))",
        "max": f"MAX(IFF({counted}, {value}, NULL))",
    }
    if not weighted:
        # Snowflake has no weighted median; a weighted table's is left to Ask.
        expressions["median"] = f"MEDIAN(IFF({answered}, {value}, NULL))"
    return expressions.get(kind)


def _share_hit(measure: Mapping[str, Any], column: ViewColumn, value: str) -> str | None:
    values = [str(item) for item in measure.get("values") or []]
    if not values:
        if column.role != "flag":
            return None
        ticked = "0" if column.kind == "number" else "'0'"
        return f"{value} IS NOT NULL AND {value} <> {ticked}"
    return _inside(value, values, column)


def _filter(item: Mapping[str, Any], by_name: Mapping[str, ViewColumn]) -> str | None:
    column = by_name.get(str(item.get("column")))
    if column is None:
        return None
    value = _value(column)
    op = str(item.get("op") or "")
    condition: str | None = None
    if op == "answered":
        condition = f"{value} IS NOT NULL"
    elif op == "unanswered":
        condition = f"{value} IS NULL"
    elif op in {"in", "not_in"}:
        inside = _inside(value, [str(entry) for entry in item.get("values") or []], column)
        if inside:
            condition = inside if op == "in" else f"{value} IS NOT NULL AND NOT {inside}"
    elif op == "between":
        bounds = [
            _bound(value, str(item[key]), column, ">=" if key == "min" else "<=")
            for key in ("min", "max")
            if item.get(key) not in (None, "")
        ]
        condition = None if not bounds or None in bounds else " AND ".join(map(str, bounds))
    return condition


def _inside(value: str, values: Sequence[str], column: ViewColumn) -> str | None:
    """Whether a row holds one of the values, as Ask matches them: a label as its
    code, a number as a number, a text without regard to case or spaces around it."""

    labels = _json_object(column.row.get("value_labels_json"))
    by_label = {str(label).strip().casefold(): code for code, label in labels.items()}
    codes = [
        str(by_label.get(item.strip().casefold(), item)).strip() if labels else item.strip()
        for item in values
    ]
    if not codes:
        return None
    if column.kind == "number":
        if not all(_is_number(code) for code in codes):
            return None
        return f"{value} IN ({', '.join(repr(float(code)) for code in codes)})"
    if column.kind != "text":
        return None
    listed = ", ".join(_literal(code.upper()) for code in codes)
    # The dimension of a text column is the column as it is, its codes unlabelled.
    return f"UPPER(TRIM({value})) IN ({listed})"


def _bound(value: str, bound: str, column: ViewColumn, op: str) -> str | None:
    """One end of a between: a number, or an ISO date at its own precision, as
    Ask compares them - "2024-03" holds every day of March."""

    if column.kind == "number":
        return f"{value} {op} {repr(float(bound))}" if _is_number(bound) else None
    if column.kind != "date" or not _ISO_DATE.match(bound.strip()):
        return None
    bound = bound.strip().replace(" ", "T")
    written = f"LEFT(TO_VARCHAR({value}, 'YYYY-MM-DD\"T\"HH24:MI:SS'), {len(bound)})"
    return f"{written} {op} {_literal(bound)}"


def _default_base(column: ViewColumn, options: Sequence[Mapping[str, Any]]) -> str:
    """Ask's default base: a ticked option of 1 or blank is a share of those asked its
    question when it is one of its options, of every row alone; else of those answering."""

    zeros = bool(_json_object(column.row.get("profile_json")).get("zeros"))
    if column.role != "flag" or zeros:
        return "answered"
    return "asked" if len(options) > 1 else "all"


def _question(row: Mapping[str, Any]) -> str:
    return str(row.get("question") or "").strip()


def _options(row: Mapping[str, Any], rows: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    """A ticked option's question's options: the table's flags that share its question."""

    question = _question(row)
    if not question:
        return [row]
    return [other for other in rows if other.get("role") == "flag" and _question(other) == question]


def _cast(column: ViewColumn) -> str:
    if column.kind == "number":
        return "TRY_TO_DOUBLE(V::STRING)"
    if column.kind == "date":
        return "TRY_TO_TIMESTAMP_NTZ(V::STRING)"
    return "V::STRING"


def _dimension_expression(column: ViewColumn) -> str:
    """A category by its label where a codebook labels its codes, else as it is."""

    labels = _json_object(column.row.get("value_labels_json"))
    if not labels or column.kind != "number":
        return column.identifier
    cases = " ".join(
        f"WHEN {repr(float(code))} THEN {_literal(str(label))}"
        for code, label in labels.items()
        if _is_number(code)
    )
    return f"CASE {column.identifier} {cases} ELSE TO_VARCHAR({column.identifier}) END"


def _synonyms(column: ViewColumn) -> str:
    names = [str(column.row.get(key)) for key in ("name", "label") if column.row.get(key)]
    unique = list(dict.fromkeys(names))
    return (
        f" WITH SYNONYMS = ({', '.join(_literal(name[:200]) for name in unique)})" if unique else ""
    )


def _column_comment(column: ViewColumn) -> str:
    row = column.row
    parts = [str(row.get("name"))]
    for key in ("label", "question", "description"):
        if row.get(key):
            parts.append(str(row[key]))
    if row.get("unit"):
        parts.append(f"Unit: {row['unit']}")
    return " - ".join(parts)


def _identifier(row: Mapping[str, Any]) -> str:
    """A column's Snowflake name: its position, then its name made safe."""

    safe = _UNSAFE_IDENTIFIER.sub("_", str(row.get("name") or "")).strip("_").upper() or "COLUMN"
    return f"C{int(row.get('position') or 0)}_{safe}"[:_IDENTIFIER_LENGTH]


def _literal(text: str) -> str:
    return "'" + text.replace("\\", "\\\\").replace("'", "''") + "'"


def _comment(text: str) -> str:
    return _literal(text[:_COMMENT_LENGTH])


def _is_number(text: str) -> bool:
    try:
        float(text)
    except ValueError:
        return False
    return True


def _unique(items: list[str]) -> list[str]:
    seen: set[str] = set()
    kept = []
    for item in items:
        name = item.split(" AS ", 1)[0]
        if name not in seen:
            seen.add(name)
            kept.append(item)
    return kept


def _json_object(value: object) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if not isinstance(value, str) or not value:
        return {}
    try:
        parsed = json.loads(value)
    except ValueError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _json_list(value: object) -> list[Any]:
    if isinstance(value, list):
        return value
    if not isinstance(value, str) or not value:
        return []
    try:
        parsed = json.loads(value)
    except ValueError:
        return []
    return parsed if isinstance(parsed, list) else []


# ---------------------------------------------------------------------------
# Publishing


def existing_table_ids(cursor: Any, batch: Any) -> list[str]:
    """The data tables the write replaces, so those it no longer has lose their
    table and view: the whole graph's when it rewrites the graph, else those of
    the files it rewrites. None in a schema without data tables."""

    if getattr(batch, "write_scope", "graph_snapshot") == "graph_snapshot":
        sql, params = "SELECT ID FROM KG_DATA_TABLE WHERE GRAPH_ID = ?", [batch.graph_id]
    else:
        file_ids = sorted(
            {str(row.get("file_id")) for row in batch.documents if row.get("file_id")}
            | {str(file_id) for file_id in getattr(batch, "reindex_file_ids", []) if file_id}
        )
        if not file_ids:
            return []
        placeholders = ", ".join(["?"] * len(file_ids))
        sql = f"SELECT ID FROM KG_DATA_TABLE WHERE GRAPH_ID = ? AND FILE_ID IN ({placeholders})"
        params = [batch.graph_id, *file_ids]
    try:
        cursor.execute(sql, params)
        return [str(row[0]) for row in cursor.fetchall()]
    except Exception as error:  # noqa: BLE001 - a schema from before data tables has none.
        _LOGGER.info("No earlier data tables to replace: %s", error)
        return []


def publish_semantic_views(cursor: Any, batch: Any, previous: Sequence[str]) -> list[str]:
    """Build each written data table and its semantic view; drop those of tables gone.

    Runs after the graph's rows are committed - Snowflake commits a transaction
    on any DDL - so a table that cannot be built leaves the graph as written:
    its failure is logged and returned, and Ask still answers from
    ``KG_DATA_VALUE``.
    """

    failures: list[str] = []
    current = {str(row.get("id")) for row in batch.data_tables}
    for statement in drop_statements(
        [table_id for table_id in previous if table_id not in current]
    ):
        _execute(cursor, statement, [], failures)
    names = {
        str(row.get("file_id")): str(row.get("source_uri") or "").rsplit("/", 1)[-1]
        for row in batch.documents
    }
    for table in batch.data_tables:
        columns = [row for row in batch.data_columns if row.get("table_id") == table.get("id")]
        chosen = view_columns(table, columns)
        if not chosen:
            continue
        sql, params = build_table_statement(table, chosen)
        if not _execute(cursor, sql, params, failures):
            if _not_allowed(failures[-1]):
                break
            continue
        view = build_semantic_view_statement(
            table, chosen, names.get(str(table.get("file_id"))), columns
        )
        if not _execute(cursor, view, [], failures) and _not_allowed(failures[-1]):
            # A role that may not create semantic views fails every table alike.
            break
    if failures:
        _LOGGER.error(
            "%d data table view statement(s) failed; Ask still reads the values: %s",
            len(failures),
            "; ".join(failures[:3]),
        )
    return failures


def _execute(cursor: Any, sql: str, params: Sequence[object], failures: list[str]) -> bool:
    try:
        cursor.execute(sql, list(params)) if params else cursor.execute(sql)
    except Exception as error:  # noqa: BLE001 - one table's view never fails a written graph.
        failures.append(f"{sql.split(chr(10), 1)[0]}: {error}")
        return False
    return True


def _not_allowed(failure: str) -> bool:
    text = failure.lower()
    return "insufficient privileges" in text or "not authorized" in text


_LOGGER = logging.getLogger(__name__)
