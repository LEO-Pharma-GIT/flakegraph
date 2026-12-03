# SPDX-License-Identifier: Apache-2.0
"""The semantic model of a data table: what it is, and how questions compute from it.

Ingestion finds a table's columns and what a codebook or the file says they
mean (``application.data_tables``); that is enough to count and compare, but
not to know what the table is about, what one row is, which column places a
row in time, or which measures its users ask for. Rules give each table what
its columns settle - a date or wave column as its time column, its identifiers
as its keys, the unit a column's name carries - and one model call per table
adds the rest: a description, the grain, short descriptions and units of
cryptic columns, corrections of a column's role between category and
quantity, and named measures. Codebook and file labels always win: the model
never labels a code.

The model's answer travels as a trace event (``DATA_TABLE_MODEL_STAGE``) from
the stage that asks it to the stage that writes the graph, as a dataset's
profile does, and ``apply_data_table_models`` folds it into the rows.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from kg_processor.application.extraction_contracts import data_table_model_request
from kg_processor.domain.data_tables import DataColumn, DataTable
from kg_processor.ports.llm import StructuredCompletionRequest

DATA_TABLE_MODEL_STAGE = "data_table_model"
MEASURES = ("count", "share", "mean", "median", "sum", "min", "max", "distribution")
FILTER_OPERATIONS = ("in", "not_in", "between", "answered", "unanswered")
# Roles the model may move a column between, and the types each admits.
_ROLE_TYPES = {"dimension": {"number", "text", "date"}, "measure": {"number"}, "text": {"text"}}
_MAX_MEASURES = 12
_MAX_DESCRIPTION = 600
_MAX_COLUMN_DESCRIPTION = 300
_MAX_GRAIN = 60
_MAX_UNIT = 30
_MAX_NAME = 80
# A column named as a time or a wave places its rows in time.
_TIME_NAME_RE = re.compile(
    r"(?:^|[_\s.-])(?:wave|period|year|month|quarter|week|date|day|time|timestamp|datum|jahr|"
    r"monat)(?:$|[_\s.-]|\d)",
    re.IGNORECASE,
)
# The unit a column's name ends with: "dose_mg", "price (EUR)", "share_pct".
_UNIT_RE = re.compile(
    r"(?:[_\s.(-])(mg|g|kg|µg|ug|ml|l|mm|cm|m|km|s|sec|min|h|hrs|hours|days|eur|usd|gbp|chf|"
    r"dkk|sek|nok|pct|percent|%|°c|degc|hpa|bpm|mmhg|kcal|kwh)\)?$",
    re.IGNORECASE,
)
_UNIT_NAMES = {"pct": "%", "percent": "%", "degc": "°C", "°c": "°C", "ug": "µg"}


# ---------------------------------------------------------------------------
# What rules settle


def time_column(table: DataTable) -> str | None:
    """The column that places a row in time: a date column, or a dimension named as a time."""

    dates = [column for column in table.columns if column.type == "date"]
    if dates:
        return dates[0].name
    named = [
        column
        for column in table.columns
        if column.role == "dimension" and _TIME_NAME_RE.search(column.name)
    ]
    return named[0].name if named else None


def key_columns(table: DataTable) -> list[str]:
    """The columns that identify a row."""

    return [column.name for column in table.columns if column.role == "identifier"]


def column_unit(column: DataColumn) -> str | None:
    """The unit a column's name carries, if it carries one."""

    if column.type != "number":
        return None
    match = _UNIT_RE.search(column.name)
    if not match:
        return None
    unit = match.group(1)
    return _UNIT_NAMES.get(unit.lower(), unit)


# ---------------------------------------------------------------------------
# Asking the model


def model_request(
    table_row: Mapping[str, Any],
    column_rows: Sequence[Mapping[str, Any]],
    *,
    file_name: str,
    model: str,
    timeout_seconds: int,
    seed: int,
) -> StructuredCompletionRequest:
    """The request that writes one table's semantic model from its stored rows."""

    columns = sorted(column_rows, key=lambda row: int(row.get("position") or 0))
    return data_table_model_request(
        {
            "file_name": file_name,
            "table": str(table_row.get("name") or ""),
            "rows": int(table_row.get("row_count") or 0),
            "labels_from": table_row.get("codebook"),
            "columns": prompt_columns(columns),
        },
        column_names=[str(row.get("name") or "") for row in columns],
        model=model,
        timeout_seconds=timeout_seconds,
        seed=seed,
    )


# The column lines a prompt lists at most; a wider table lists its groups.
_PROMPT_LINES = 300
_PROMPT_GROUP_MEMBERS = 6
_PROMPT_TEXT = 160


def prompt_columns(columns: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """A table's columns as the prompt lists them, wide tables group by group."""

    if len(columns) <= _PROMPT_LINES:
        return [_prompt_column(row) for row in columns]
    listed: list[dict[str, Any]] = []
    groups: dict[str, list[Mapping[str, Any]]] = {}
    order: list[str] = []
    for row in columns:
        key = str(row.get("group_name") or "") or f"\x00{row.get('name')}"
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(row)
    for key in order:
        if len(listed) >= _PROMPT_LINES:
            break
        members = groups[key]
        if len(members) == 1:
            listed.append(_prompt_column(members[0]))
            continue
        listed.append(
            {
                "group": _clip(str(members[0].get("question") or key), _PROMPT_TEXT),
                "columns": len(members),
                "examples": [_prompt_column(row) for row in members[:_PROMPT_GROUP_MEMBERS]],
            }
        )
    return listed


def _prompt_column(row: Mapping[str, Any]) -> dict[str, Any]:
    profile = _json_object(row.get("profile_json"))
    labels = _json_object(row.get("value_labels_json"))
    item: dict[str, Any] = {
        "name": row.get("name"),
        "role": row.get("role"),
        "type": row.get("type"),
        "answered": profile.get("answered"),
    }
    for key in ("label", "question"):
        if row.get(key):
            item[key] = _clip(str(row[key]), _PROMPT_TEXT)
    if labels:
        item["codes"] = {code: _clip(str(label), 60) for code, label in list(labels.items())[:12]}
    elif row.get("type") == "number" and profile.get("distinct", 0) > len(profile.get("top") or []):
        item["range"] = [profile.get("min"), profile.get("max"), profile.get("mean")]
    else:
        item["values"] = [
            [_clip(str(value), 40), count] for value, count in (profile.get("top") or [])[:8]
        ]
    return item


# ---------------------------------------------------------------------------
# Reading its answer


def model_event(
    payload: Mapping[str, Any],
    table_row: Mapping[str, Any],
    column_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """The model's answer as a trace event, kept only where it fits the table.

    Column names are matched without regard to case; a column the table lacks,
    a role its type does not admit, and a measure that names a missing column
    or a share without its values are left out, each counted.
    """

    by_name = {str(row.get("name") or "").casefold(): row for row in column_rows}
    dropped = 0

    def known(name: object) -> str | None:
        row = by_name.get(str(name or "").casefold())
        return str(row.get("name")) if row is not None else None

    columns: list[dict[str, Any]] = []
    for item in _list(payload.get("columns")):
        name = known(item.get("name"))
        if name is None:
            dropped += 1
            continue
        row = by_name[name.casefold()]
        update: dict[str, Any] = {"name": name}
        if description := _clip(str(item.get("description") or ""), _MAX_COLUMN_DESCRIPTION):
            update["description"] = description
        if unit := _clip(str(item.get("unit") or ""), _MAX_UNIT):
            update["unit"] = unit
        role = str(item.get("role") or "")
        if role and role != row.get("role"):
            if row.get("role") in _ROLE_TYPES and row.get("type") in _ROLE_TYPES.get(role, set()):
                update["role"] = role
            else:
                dropped += 1
        if len(update) > 1:
            columns.append(update)
    measures: list[dict[str, Any]] = []
    names: set[str] = set()
    for item in _list(payload.get("measures"))[:_MAX_MEASURES]:
        measure = _measure(item, by_name, known)
        if measure is None or measure["name"].casefold() in names:
            dropped += 1
            continue
        names.add(measure["name"].casefold())
        measures.append(measure)
    keys = [name for item in _list_of_text(payload.get("key_columns")) if (name := known(item))]
    return {
        "stage": DATA_TABLE_MODEL_STAGE,
        "document_id": str(table_row.get("document_id") or table_row.get("file_id") or ""),
        "table_id": str(table_row.get("id") or ""),
        "model_json": json.dumps(
            {
                "description": _clip(str(payload.get("description") or ""), _MAX_DESCRIPTION),
                "grain": _clip(str(payload.get("grain") or ""), _MAX_GRAIN),
                "time_column": known(payload.get("time_column")),
                "key_columns": keys,
                "columns": columns,
                "measures": measures,
            },
            ensure_ascii=False,
        ),
        "dropped": dropped,
    }


def _measure(
    item: Mapping[str, Any],
    by_name: Mapping[str, Mapping[str, Any]],
    known: Any,
) -> dict[str, Any] | None:
    name = _clip(str(item.get("name") or ""), _MAX_NAME)
    kind = str(item.get("measure") or "")
    if not name or kind not in MEASURES:
        return None
    columns = [known(column) for column in _list_of_text(item.get("columns"))]
    if any(column is None for column in columns) or (kind != "count" and not columns):
        return None
    values = [str(value) for value in _list_of_text(item.get("values")) if str(value).strip()]
    if (
        kind == "share"
        and not values
        and any(by_name[c.casefold()].get("role") != "flag" for c in columns)
    ):
        return None
    filters = _measure_filters(item, known)
    if filters is None:
        return None
    measure: dict[str, Any] = {
        "name": name,
        "description": _clip(str(item.get("description") or ""), _MAX_COLUMN_DESCRIPTION),
        "measure": kind,
        "columns": columns,
    }
    if values:
        measure["values"] = values
    if filters:
        measure["filters"] = filters
    if item.get("base") in {"answered", "all"}:
        measure["base"] = item["base"]
    return measure


def _measure_filters(item: Mapping[str, Any], known: Any) -> list[dict[str, Any]] | None:
    """A measure's filters as the table can apply them; None when one cannot be."""

    filters = []
    for entry in _list(item.get("filters")):
        column = known(entry.get("column"))
        op = str(entry.get("op") or "")
        if column is None or op not in FILTER_OPERATIONS:
            return None
        clean: dict[str, Any] = {"column": column, "op": op}
        if op in {"in", "not_in"}:
            clean["values"] = [str(value) for value in _list_of_text(entry.get("values"))]
            if not clean["values"]:
                return None
        if op == "between":
            for bound in ("min", "max"):
                if entry.get(bound) not in (None, ""):
                    clean[bound] = entry[bound]
        filters.append(clean)
    return filters


# ---------------------------------------------------------------------------
# Folding answers into the rows


def apply_data_table_models(
    table_rows: Sequence[Mapping[str, Any]],
    column_rows: Sequence[Mapping[str, Any]],
    trace: Iterable[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """The rows with each table's model folded in; a table without one keeps its rules' model."""

    models = table_models(trace)
    tables = [_modelled_table(row, models.get(str(row.get("id")))) for row in table_rows]
    updates = column_updates(models)
    columns = [
        {**row, **updates.get((str(row.get("table_id")), str(row.get("name"))), {})}
        for row in column_rows
    ]
    return tables, columns


def table_models(trace: Iterable[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Each table's model from the trace, the last one for a table winning."""

    models: dict[str, dict[str, Any]] = {}
    for event in trace:
        if event.get("stage") != DATA_TABLE_MODEL_STAGE or not event.get("table_id"):
            continue
        model = _json_object(event.get("model_json"))
        if model:
            models[str(event["table_id"])] = model
    return models


def column_updates(
    models: Mapping[str, Mapping[str, Any]],
) -> dict[tuple[str, str], dict[str, Any]]:
    """What each model changes in its table's columns, by (table id, column name)."""

    updates: dict[tuple[str, str], dict[str, Any]] = {}
    for table_id, model in models.items():
        for item in _list(model.get("columns")):
            change = {key: item[key] for key in ("description", "unit", "role") if item.get(key)}
            if change:
                updates[(table_id, str(item.get("name")))] = change
    return updates


def _modelled_table(row: Mapping[str, Any], model: Mapping[str, Any] | None) -> dict[str, Any]:
    # A model that said nothing leaves the table its rules' model.
    if not model or not any(model.get(key) for key in ("description", "grain", "measures")):
        return dict(row)
    updated = dict(row)
    for key in ("description", "grain"):
        if model.get(key):
            updated[key] = model[key]
    if model.get("time_column"):
        updated["time_column"] = model["time_column"]
    if model.get("key_columns"):
        updated["key_columns_json"] = json.dumps(model["key_columns"], ensure_ascii=False)
    updated["measures_json"] = json.dumps(model.get("measures") or [], ensure_ascii=False)
    updated["model_source"] = "model"
    return updated


def _list(value: object) -> list[Mapping[str, Any]]:
    return [item for item in value if isinstance(item, Mapping)] if isinstance(value, list) else []


def _list_of_text(value: object) -> list[object]:
    return (
        [item for item in value if isinstance(item, str | int | float)]
        if isinstance(value, list)
        else []
    )


def _json_object(value: object) -> dict[str, Any]:
    if isinstance(value, Mapping):
        return dict(value)
    if not isinstance(value, str) or not value:
        return {}
    try:
        parsed = json.loads(value)
    except ValueError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _clip(text: str, limit: int) -> str:
    single = " ".join(text.split())
    return single if len(single) <= limit else single[: limit - 1].rstrip() + "…"
