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
        f"  WHERE v.GRAPH_ID = %s AND v.TABLE_ID = %s AND v.COLUMN_ID IN ({ids})\n"
        ")\n"
        f"SELECT ROW_INDEX,\n  {selects}\nFROM CELLS GROUP BY ROW_INDEX"
    )
    return sql, [str(table["graph_id"]), str(table["id"])]


def build_semantic_view_statement(
    table: Mapping[str, Any], columns: Sequence[ViewColumn], file_name: str | None = None
) -> str:
    """The semantic view of a built data table: facts, dimensions and metrics."""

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
        f"t.{column.fact} AS {column.identifier} COMMENT = {_literal(_column_comment(column))}"
        for column in columns
        if column.kind == "number"
    ]
    dimensions = [
        f"t.{column.dimension} AS {_dimension_expression(column)}"
        f"{_synonyms(column)} COMMENT = {_literal(_column_comment(column))}"
        for column in columns
        if column.role in _CATEGORY_ROLES or column.kind in {"date", "text"}
    ]
    weight_expression = f"COALESCE(t.{weight.fact}, 0)" if weight else "1"
    metrics = [
        f"t.row_count AS SUM({weight_expression}) COMMENT = "
        + _literal("Rows" + (f", weighted by {weight.row.get('name')}" if weight else ""))
    ]
    for measure in _json_list(table.get("measures_json")):
        if not isinstance(measure, dict):
            continue
        expression = metric_expression(measure, by_name, weight_expression)
        if expression is None:
            continue
        name = f"m_{_UNSAFE_IDENTIFIER.sub('_', str(measure.get('name'))).strip('_').lower()}"[
            :_IDENTIFIER_LENGTH
        ]
        comment = f"{measure.get('description') or measure.get('name')} (proposed from the columns)"
        metrics.append(f"t.{name} AS {expression} COMMENT = {_literal(comment)}")
    sections = [
        f"TABLES ( t AS {table_name} PRIMARY KEY (ROW_INDEX)"
        f" WITH SYNONYMS = ({_literal(str(table.get('name') or 'data table'))})"
        f" COMMENT = {_literal(described or str(table.get('name') or 'Data table'))} )",
    ]
    if facts:
        sections.append("FACTS (\n    " + ",\n    ".join(facts) + "\n  )")
    if dimensions:
        sections.append("DIMENSIONS (\n    " + ",\n    ".join(dimensions) + "\n  )")
    sections.append("METRICS (\n    " + ",\n    ".join(_unique(metrics)) + "\n  )")
    return (
        f"CREATE OR REPLACE SEMANTIC VIEW {view_name}\n  "
        + "\n  ".join(sections)
        + f"\n  COMMENT = {_literal(described or 'Data table ' + str(table.get('name')))}"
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
    measure: Mapping[str, Any], by_name: Mapping[str, ViewColumn], weight: str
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
        return f"SUM(IFF({where}, {weight}, 0))"
    column = by_name[names[0]]
    if kind == "share":
        return _share_metric(measure, column, where, weight)
    return _number_metric(kind, column, where, weight) if column.kind == "number" else None


def _share_metric(
    measure: Mapping[str, Any], column: ViewColumn, where: str, weight: str
) -> str | None:
    value = f"t.{column.fact}" if column.kind == "number" else f"t.{column.dimension}"
    hit = _share_hit(measure, column, value)
    if hit is None:
        return None
    base = measure.get("base") or _default_base(column)
    over = f"{where} AND {value} IS NOT NULL" if base == "answered" else where
    return f"SUM(IFF({over} AND {hit}, {weight}, 0)) / NULLIF(SUM(IFF({over}, {weight}, 0)), 0)"


def _number_metric(kind: str, column: ViewColumn, where: str, weight: str) -> str | None:
    value = f"t.{column.fact}"
    answered = f"{where} AND {value} IS NOT NULL"
    expressions = {
        "mean": (
            f"SUM(IFF({answered}, {value} * {weight}, 0)) / "
            f"NULLIF(SUM(IFF({answered}, {weight}, 0)), 0)"
        ),
        "sum": f"SUM(IFF({answered}, {value} * {weight}, 0))",
        "min": f"MIN(IFF({where}, {value}, NULL))",
        "max": f"MAX(IFF({where}, {value}, NULL))",
        "median": f"MEDIAN(IFF({where}, {value}, NULL))",
    }
    return expressions.get(kind)


def _share_hit(measure: Mapping[str, Any], column: ViewColumn, value: str) -> str | None:
    values = [str(item) for item in measure.get("values") or []]
    if not values:
        return f"{value} IS NOT NULL AND {value} <> 0" if column.role == "flag" else None
    codes = _codes(values, column)
    return f"{value} IN ({codes})" if codes else None


def _filter(item: Mapping[str, Any], by_name: Mapping[str, ViewColumn]) -> str | None:
    column = by_name.get(str(item.get("column")))
    if column is None:
        return None
    value = f"t.{column.fact}" if column.kind == "number" else f"t.{column.dimension}"
    op = str(item.get("op") or "")
    condition: str | None = None
    if op == "answered":
        condition = f"{value} IS NOT NULL"
    elif op == "unanswered":
        condition = f"{value} IS NULL"
    elif op in {"in", "not_in"}:
        codes = _codes([str(value) for value in item.get("values") or []], column)
        if codes:
            inside = f"{value} IN ({codes})"
            condition = inside if op == "in" else f"{value} IS NOT NULL AND NOT {inside}"
    elif op == "between":
        bounds = []
        if item.get("min") not in (None, ""):
            bounds.append(f"{value} >= {_bound(item['min'], column)}")
        if item.get("max") not in (None, ""):
            bounds.append(f"{value} <= {_bound(item['max'], column)}")
        condition = " AND ".join(bounds) or None
    return condition


def _codes(values: Sequence[str], column: ViewColumn) -> str:
    """Values as the column holds them: a label as its code, a number as a number."""

    labels = _json_object(column.row.get("value_labels_json"))
    by_label = {str(label).casefold(): code for code, label in labels.items()}
    items = []
    for value in values:
        code = by_label.get(value.casefold(), value) if labels else value
        if column.kind == "number":
            try:
                items.append(repr(float(code)))
            except ValueError:
                return ""
        elif labels and code in labels:
            items.append(_literal(str(labels[code])))
        else:
            items.append(_literal(str(code)))
    return ", ".join(items)


def _bound(value: object, column: ViewColumn) -> str:
    if column.kind == "number":
        return repr(float(str(value)))
    return _literal(str(value))


def _default_base(column: ViewColumn) -> str:
    zeros = bool(_json_object(column.row.get("profile_json")).get("zeros"))
    return "all" if column.role == "flag" and not zeros else "answered"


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
    clipped = text[:_COMMENT_LENGTH]
    return "'" + clipped.replace("\\", "\\\\").replace("'", "''") + "'"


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
    """The data tables the batch's files had before it was written, so those it
    no longer has lose their table and view. None in a schema without data tables."""

    file_ids = sorted({str(row.get("file_id")) for row in batch.documents if row.get("file_id")})
    if not file_ids:
        return []
    placeholders = ", ".join(["%s"] * len(file_ids))
    try:
        cursor.execute(
            f"SELECT ID FROM KG_DATA_TABLE WHERE GRAPH_ID = %s AND FILE_ID IN ({placeholders})",
            [batch.graph_id, *file_ids],
        )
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
        if _execute(cursor, sql, params, failures):
            view = build_semantic_view_statement(
                table, chosen, names.get(str(table.get("file_id")))
            )
            _execute(cursor, view, [], failures)
    return failures


def _execute(cursor: Any, sql: str, params: Sequence[object], failures: list[str]) -> bool:
    try:
        cursor.execute(sql, list(params)) if params else cursor.execute(sql)
    except Exception as error:  # noqa: BLE001 - one table's view never fails a written graph.
        _LOGGER.warning("Data table view statement failed: %s", error)
        failures.append(f"{sql.split(chr(10), 1)[0]}: {error}")
        return False
    return True


_LOGGER = logging.getLogger(__name__)
