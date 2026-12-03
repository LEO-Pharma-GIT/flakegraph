# SPDX-License-Identifier: Apache-2.0
"""Data tables built in Snowflake as tables and semantic views."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest

from kg_processor.application import snowflake_semantic_views as views
from kg_processor.application.snowflake_semantic_views import (
    build_semantic_view_statement,
    build_table_statement,
    drop_statements,
    metric_expression,
    object_names,
    publish_semantic_views,
    view_columns,
)

_TABLE_ID = "data_table_" + "ab" * 16


def _column(position: int, name: str, kind: str, role: str, **extra: Any) -> dict[str, Any]:
    return {
        "id": f"col{position}",
        "table_id": _TABLE_ID,
        "position": position,
        "name": name,
        "type": kind,
        "role": role,
        "label": extra.get("label"),
        "question": extra.get("question"),
        "description": extra.get("description"),
        "unit": extra.get("unit"),
        "value_labels_json": json.dumps(extra.get("labels", {})),
        "profile_json": json.dumps(extra.get("profile", {"answered": 10})),
    }


def _table(**extra: Any) -> dict[str, Any]:
    return {
        "id": _TABLE_ID,
        "graph_id": "g1",
        "file_id": "f1",
        "name": "Answers",
        "description": "An invented survey; it's one row per respondent.",
        "grain": "respondent",
        "time_column": "visited",
        "key_columns_json": '["resp_id"]',
        "measures_json": json.dumps(extra.get("measures", [])),
    }


_COLUMNS = [
    _column(0, "resp_id", "text", "identifier"),
    _column(
        1, "region", "number", "dimension", labels={"1": "North", "2": "South"}, label="Region"
    ),
    _column(2, "visits", "number", "measure", unit="visits", question="How many visits?"),
    _column(3, "weight", "number", "weight"),
    _column(4, "Q5 alpha", "number", "flag", profile={"answered": 5, "zeros": False}),
    _column(5, "visited", "date", "dimension"),
    _column(6, "note", "text", "text"),
    _column(7, "empty", "empty", "measure"),
]


def test_names_follow_the_table_id() -> None:
    assert object_names(_TABLE_ID) == ("KG_DT_" + "AB" * 16, "KG_SV_" + "AB" * 16)
    assert drop_statements([_TABLE_ID]) == [
        "DROP SEMANTIC VIEW IF EXISTS KG_SV_" + "AB" * 16,
        "DROP TABLE IF EXISTS KG_DT_" + "AB" * 16,
    ]


def test_a_wide_table_keeps_its_keys_weight_time_and_measured_columns_first(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(views, "MAX_VIEW_COLUMNS", 4)
    measures = [{"name": "alpha", "measure": "share", "columns": ["Q5 alpha"]}]

    chosen = view_columns(_table(measures=measures), _COLUMNS)

    # In table order: the key, the weight, the time column and the measured flag.
    assert [column.identifier for column in chosen] == [
        "C0_RESP_ID",
        "C3_WEIGHT",
        "C4_Q5_ALPHA",
        "C5_VISITED",
    ]


def test_the_table_is_built_from_its_value_segments_inside_snowflake() -> None:
    chosen = view_columns(_table(), _COLUMNS)

    sql, params = build_table_statement(_table(), chosen)

    assert sql.startswith("CREATE OR REPLACE TABLE KG_DT_")
    assert "LATERAL FLATTEN(INPUT => PARSE_JSON(v.VALUES_JSON))" in sql
    assert "MAX(IFF(COLUMN_ID = 'col2', TRY_TO_DOUBLE(V::STRING), NULL)) AS C2_VISITS" in sql
    assert "TRY_TO_TIMESTAMP_NTZ(V::STRING)" in sql
    assert "col7" not in sql
    assert params == ["g1", _TABLE_ID]


def test_the_view_has_facts_labelled_dimensions_and_weighted_metrics() -> None:
    measures = [
        {"name": "south share", "measure": "share", "columns": ["region"], "values": ["South"]},
        {
            "name": "visits north",
            "measure": "mean",
            "columns": ["visits"],
            "filters": [{"column": "region", "op": "in", "values": ["North"]}],
        },
        {"name": "by region", "measure": "distribution", "columns": ["region"]},
    ]
    table = _table(measures=measures)

    sql = build_semantic_view_statement(table, view_columns(table, _COLUMNS), "survey.xlsx")

    assert sql.startswith("CREATE OR REPLACE SEMANTIC VIEW KG_SV_")
    assert "t.f_c2_visits AS C2_VISITS COMMENT = 'visits - How many visits? - Unit: visits'" in sql
    assert "CASE C1_REGION WHEN 1.0 THEN 'North' WHEN 2.0 THEN 'South'" in sql
    assert "WITH SYNONYMS = ('region', 'Region')" in sql
    # Quotes in text are escaped.
    assert "it''s one row per respondent" in sql
    assert "t.row_count AS SUM(COALESCE(t.f_c3_weight, 0))" in sql
    assert (
        "t.m_south_share AS SUM(IFF(TRUE AND t.f_c1_region IS NOT NULL AND t.f_c1_region IN (2.0), "
        "COALESCE(t.f_c3_weight, 0), 0))" in sql
    )
    assert "t.m_visits_north AS SUM(IFF(t.f_c1_region IN (1.0) AND t.f_c2_visits IS NOT NULL" in sql
    # A distribution is no single number.
    assert "m_by_region" not in sql


def test_a_ticked_option_is_shared_over_every_row_and_odd_measures_are_left_out() -> None:
    chosen = {column.row["name"]: column for column in view_columns(_table(), _COLUMNS)}

    flag = metric_expression({"measure": "share", "columns": ["Q5 alpha"]}, chosen, "1")
    assert flag == (
        "SUM(IFF(TRUE AND t.f_c4_q5_alpha IS NOT NULL AND t.f_c4_q5_alpha <> 0, 1, 0)) / "
        "NULLIF(SUM(IFF(TRUE, 1, 0)), 0)"
    )
    assert (
        metric_expression({"measure": "mean", "columns": ["visits", "weight"]}, chosen, "1") is None
    )
    assert metric_expression({"measure": "mean", "columns": ["missing"]}, chosen, "1") is None
    assert (
        metric_expression(
            {"measure": "count", "filters": [{"column": "region", "op": "in", "values": ["West"]}]},
            chosen,
            "1",
        )
        is None
    )


class _Cursor:
    def __init__(self, failing: str | None = None) -> None:
        self.statements: list[str] = []
        self.failing = failing

    def execute(self, sql: str, params: list[object] | None = None) -> None:
        self.statements.append(sql)
        if self.failing and self.failing in sql:
            raise RuntimeError("refused")


def test_publishing_builds_each_table_and_drops_those_gone() -> None:
    batch = SimpleNamespace(
        graph_id="g1",
        documents=[{"file_id": "f1", "source_uri": "file:///x/survey.xlsx"}],
        data_tables=[_table()],
        data_columns=_COLUMNS,
    )
    cursor = _Cursor()

    failures = publish_semantic_views(cursor, batch, ["data_table_" + "cd" * 16, _TABLE_ID])

    assert failures == []
    assert cursor.statements[:2] == drop_statements(["data_table_" + "cd" * 16])
    assert cursor.statements[2].startswith("CREATE OR REPLACE TABLE KG_DT_" + "AB" * 16)
    assert cursor.statements[3].startswith("CREATE OR REPLACE SEMANTIC VIEW KG_SV_" + "AB" * 16)
    assert "From survey.xlsx." in cursor.statements[3]


def test_a_table_that_cannot_be_built_is_reported_and_leaves_the_graph_written() -> None:
    batch = SimpleNamespace(
        graph_id="g1", documents=[], data_tables=[_table()], data_columns=_COLUMNS
    )
    cursor = _Cursor(failing="CREATE OR REPLACE TABLE")

    failures = publish_semantic_views(cursor, batch, [])

    assert len(failures) == 1 and "refused" in failures[0]
    # No view over a table that was not built.
    assert not any("SEMANTIC VIEW" in statement for statement in cursor.statements)
