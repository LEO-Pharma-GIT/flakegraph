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
import math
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
# A dimension with more values than this cannot be grouped by, and may be free text.
_GROUP_VALUES = 200
_ISO_DATE_RE = re.compile(r"\d{4}(-\d{2}(-\d{2})?)?")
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
            "column_count": len(columns),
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

    Column names are matched without regard to case. What the table's own
    columns settle is not the model's to change: a labelled column keeps its
    role, a dimension becomes free text only when it has too many values to
    group, a unit goes only to a number column, the time column is a date or a
    dimension, and keys are the rules' when the table has identifiers. A
    measure computes only from columns that can give it and counts only codes,
    labels or values the column holds. Everything else is left out, counted.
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
        update, refused = _column_update(item, by_name[name.casefold()])
        dropped += refused
        if len(update) > 1:
            columns.append(update)
    measures: list[dict[str, Any]] = []
    names: set[str] = set()
    rows = int(table_row.get("row_count") or 0)
    for item in _list(payload.get("measures"))[:_MAX_MEASURES]:
        measure = _measure(item, by_name, known, rows)
        if measure is None or measure["name"].casefold() in names:
            dropped += 1
            continue
        names.add(measure["name"].casefold())
        measures.append(measure)
    time = known(payload.get("time_column"))
    if time is not None and not _time_like(by_name[time.casefold()]):
        time, dropped = None, dropped + 1
    identifiers = [str(row.get("name")) for row in column_rows if row.get("role") == "identifier"]
    keys = identifiers or [
        name for item in _list_of_text(payload.get("key_columns")) if (name := known(item))
    ]
    return {
        "stage": DATA_TABLE_MODEL_STAGE,
        "document_id": str(table_row.get("document_id") or table_row.get("file_id") or ""),
        "table_id": str(table_row.get("id") or ""),
        "model_json": json.dumps(
            {
                "description": _plain(str(payload.get("description") or ""), _MAX_DESCRIPTION),
                "grain": _plain(str(payload.get("grain") or ""), _MAX_GRAIN),
                "time_column": time,
                "key_columns": keys,
                "columns": columns,
                "measures": measures,
            },
            ensure_ascii=False,
        ),
        "dropped": dropped,
    }


def _column_update(item: Mapping[str, Any], row: Mapping[str, Any]) -> tuple[dict[str, Any], int]:
    """What the model may change in one column, and how many of its changes were refused.

    Its unit joins its description: a unit the column's own name gives stays
    the only one stored as the column's unit.
    """

    refused = 0
    update: dict[str, Any] = {"name": row.get("name")}
    description = _plain(str(item.get("description") or ""), _MAX_COLUMN_DESCRIPTION)
    unit = _plain(str(item.get("unit") or ""), _MAX_UNIT)
    if unit and row.get("type") != "number":
        unit, refused = "", refused + 1
    if unit and not row.get("unit"):
        sentence = description if not description or description[-1] in ".!?" else f"{description}."
        description = f"{sentence} Unit: {unit}." if sentence else f"Unit: {unit}."
    if description:
        update["description"] = description
    role = str(item.get("role") or "")
    if role and role != row.get("role"):
        if _role_change_allowed(row, role):
            update["role"] = role
        else:
            refused += 1
    return update, refused


def _role_change_allowed(row: Mapping[str, Any], role: str) -> bool:
    if row.get("role") not in _ROLE_TYPES or row.get("type") not in _ROLE_TYPES.get(role, set()):
        return False
    # Codes a codebook or the file labels are categories.
    if _json_object(row.get("value_labels_json")):
        return False
    # A category becomes free text only when it has too many values to group by.
    if role == "text":
        return int(_json_object(row.get("profile_json")).get("distinct") or 0) > _GROUP_VALUES
    return True


def _time_like(row: Mapping[str, Any]) -> bool:
    """A date, or a category that reads as a time: named as one ("wave", "month"), or text."""

    if row.get("type") == "date":
        return True
    named = bool(_TIME_NAME_RE.search(str(row.get("name") or "")))
    return row.get("role") == "dimension" and (named or row.get("type") == "text")


def _measure(
    item: Mapping[str, Any],
    by_name: Mapping[str, Mapping[str, Any]],
    known: Any,
    rows: int = 0,
) -> dict[str, Any] | None:
    name = _plain(str(item.get("name") or ""), _MAX_NAME)
    kind = str(item.get("measure") or "")
    if not name or kind not in MEASURES:
        return None
    columns = [known(column) for column in _list_of_text(item.get("columns"))]
    if any(column is None for column in columns) or (kind != "count" and not columns):
        return None
    columns_rows = [by_name[column.casefold()] for column in columns]
    values = [str(value) for value in _list_of_text(item.get("values")) if str(value).strip()]
    if not _computable(kind, columns_rows, values):
        return None
    filters = _measure_filters(item, by_name, known)
    if filters is None:
        return None
    measure: dict[str, Any] = {
        "name": name,
        "description": _with_coverage(
            _plain(str(item.get("description") or ""), _MAX_COLUMN_DESCRIPTION),
            columns_rows,
            rows,
        ),
        "measure": kind,
        "columns": columns,
    }
    if values:
        measure["values"] = values
    if filters:
        measure["filters"] = filters
    if item.get("base") in {"answered", "asked", "all"}:
        measure["base"] = item["base"]
    return measure


# A measure whose columns this share of a table's rows or fewer answered says so.
_PARTLY_ANSWERED = 0.9


def _with_coverage(description: str, columns: Sequence[Mapping[str, Any]], rows: int) -> str:
    """A measure's description, with how many rows its columns answered when few did.

    A question asked of half the respondents gives a share of those asked;
    without its base a 98% reads as nearly everyone.
    """

    answered = [int(_json_object(row.get("profile_json")).get("answered") or 0) for row in columns]
    if not answered or rows <= 0 or min(answered) >= _PARTLY_ANSWERED * rows:
        return description
    sentence = description if not description or description[-1] in ".!?" else f"{description}."
    note = f"Answered by {min(answered):,} of {rows:,} rows."
    return f"{sentence} {note}" if sentence else note


def _computable(kind: str, rows: list[Mapping[str, Any]], values: list[str]) -> bool:
    """Whether a measure of this kind can be computed from these columns.

    A mean, median, sum, minimum or maximum is of quantities: numbers that
    neither identify a row nor weigh it (and, for the earliest or latest, a
    date). A share counts values its column holds, or a flag's ticks.
    """

    if kind in {"mean", "median", "sum"}:
        return all(_quantity(row) for row in rows)
    if kind in {"min", "max"}:
        return all(_quantity(row) or row.get("type") == "date" for row in rows)
    if kind == "share":
        if not values:
            return all(row.get("role") == "flag" for row in rows)
        return bool(rows) and all(_held(value, rows[0]) for value in values)
    return True


def _quantity(row: Mapping[str, Any]) -> bool:
    return row.get("type") == "number" and row.get("role") not in {"identifier", "weight"}


def _held(value: str, row: Mapping[str, Any]) -> bool:
    """Whether a value names a code, a label or a value the column holds."""

    wanted = value.strip().casefold()
    labels = _json_object(row.get("value_labels_json"))
    top = _json_object(row.get("profile_json")).get("top") or []
    known = {str(code).casefold() for code in labels} | {
        str(label).casefold() for label in labels.values()
    }
    known |= {str(item[0]).casefold() for item in top if isinstance(item, list) and item}
    return wanted in known or (_number(wanted) is not None and not labels)


def _number(text: str) -> float | None:
    try:
        number = float(text)
    except ValueError:
        return None
    return number if math.isfinite(number) else None


def _measure_filters(
    item: Mapping[str, Any], by_name: Mapping[str, Mapping[str, Any]], known: Any
) -> list[dict[str, Any]] | None:
    """A measure's filters as the table can apply them; None when one cannot be."""

    filters = []
    for entry in _list(item.get("filters")):
        column = known(entry.get("column"))
        op = str(entry.get("op") or "")
        if column is None or op not in FILTER_OPERATIONS:
            return None
        row = by_name[column.casefold()]
        clean: dict[str, Any] = {"column": column, "op": op}
        if op in {"in", "not_in"}:
            clean["values"] = [str(value) for value in _list_of_text(entry.get("values"))]
            if not clean["values"] or not all(_held(value, row) for value in clean["values"]):
                return None
        if op == "between":
            for bound in ("min", "max"):
                given = entry.get(bound)
                if given in (None, ""):
                    continue
                text = str(given).strip()
                if row.get("type") == "date":
                    if not _ISO_DATE_RE.fullmatch(text):
                        return None
                    clean[bound] = text
                elif (number := _number(text)) is not None:
                    clean[bound] = number
                else:
                    return None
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
    columns_by_table: dict[str, list[Mapping[str, Any]]] = {}
    for row in column_rows:
        columns_by_table.setdefault(str(row.get("table_id")), []).append(row)
    tables = [
        _modelled_table(
            _with_rules(row, columns_by_table.get(str(row.get("id")), [])),
            models.get(str(row.get("id"))),
        )
        for row in table_rows
    ]
    updates = column_updates(models)
    columns = [
        {**row, **updates.get((str(row.get("table_id")), str(row.get("name"))), {})}
        for row in column_rows
    ]
    return tables, columns


def table_models(trace: Iterable[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Each table's model from the trace, the last one for a table winning."""

    models: dict[str, dict[str, Any]] = {}
    # One model per table; were there two (a rerun), the same one wins on
    # every engine whatever order the events come in.
    events = sorted(
        (event for event in trace if event.get("stage") == DATA_TABLE_MODEL_STAGE),
        key=lambda event: (str(event.get("table_id")), str(event.get("model_json"))),
    )
    for event in events:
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
            change = {key: item[key] for key in ("description", "role") if item.get(key)}
            if change:
                updates[(table_id, str(item.get("name")))] = change
    return updates


def _with_rules(row: Mapping[str, Any], columns: Sequence[Mapping[str, Any]]) -> Mapping[str, Any]:
    """A table row prepared before semantic models, given what its columns' rows settle."""

    if row.get("model_source"):
        return row
    ordered = sorted(columns, key=lambda column: int(column.get("position") or 0))
    dated = [column for column in ordered if column.get("type") == "date"]
    named = [
        column
        for column in ordered
        if column.get("role") == "dimension" and _TIME_NAME_RE.search(str(column.get("name")))
    ]
    times = dated or named
    time = times[0] if times else None
    keys = [str(column.get("name")) for column in ordered if column.get("role") == "identifier"]
    return {
        **row,
        "time_column": time.get("name") if time else None,
        "key_columns_json": json.dumps(keys, ensure_ascii=False),
        "measures_json": row.get("measures_json") or "[]",
        "model_source": "rules",
    }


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


def _plain(text: str, limit: int) -> str:
    """Model text as one plain line: no line breaks or heading marks to pass as structure."""

    return _clip(text.replace("#", "").replace("`", "'"), limit)


def _clip(text: str, limit: int) -> str:
    single = " ".join(text.split())
    return single if len(single) <= limit else single[: limit - 1].rstrip() + "…"
