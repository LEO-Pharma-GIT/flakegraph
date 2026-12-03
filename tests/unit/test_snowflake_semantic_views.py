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
    existing_table_ids,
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
    # Parameters as every Snowflake adapter here binds them.
    assert "v.GRAPH_ID = ? AND v.TABLE_ID = ?" in sql and "%s" not in sql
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


def test_measures_count_what_ask_counts() -> None:
    columns = [
        *_COLUMNS,
        _column(8, "brand", "text", "dimension", labels={"A1": "Alpha", "B2": "Beta"}),
        _column(9, "ticked", "text", "flag"),
    ]
    chosen = {column.row["name"]: column for column in view_columns(_table(), columns)}
    weight = "COALESCE(t.f_c3_weight, 0)"

    # A text column's dimension holds its codes: a label is matched as its code,
    # without regard to case or spaces.
    brand = metric_expression(
        {"measure": "share", "columns": ["brand"], "values": [" beta "]}, chosen, "1"
    )
    assert brand is not None and "UPPER(TRIM(t.d_c8_brand)) IN ('B2')" in brand
    # A count of a column counts those who answered it.
    assert metric_expression({"measure": "count", "columns": ["visits"]}, chosen, weight) == (
        f"SUM(IFF(TRUE AND t.f_c2_visits IS NOT NULL, {weight}, 0))"
    )
    # Weighted, a row of no weight is no minimum; a weighted median is left to Ask.
    low = metric_expression({"measure": "min", "columns": ["visits"]}, chosen, weight)
    assert low is not None and f"{weight} > 0" in low
    assert metric_expression({"measure": "median", "columns": ["visits"]}, chosen, weight) is None
    assert metric_expression({"measure": "median", "columns": ["visits"]}, chosen, "1") == (
        "MEDIAN(IFF(TRUE AND t.f_c2_visits IS NOT NULL, t.f_c2_visits, NULL))"
    )
    # A ticked text option compares as text.
    ticked = metric_expression({"measure": "share", "columns": ["ticked"]}, chosen, "1")
    assert ticked is not None and "t.d_c9_ticked <> '0'" in ticked
    # A date bound at its own precision: "2024-03" holds all of March.
    dated = metric_expression(
        {
            "measure": "count",
            "filters": [{"column": "visited", "op": "between", "min": "2024-03", "max": "2024-03"}],
        },
        chosen,
        "1",
    )
    assert dated is not None
    assert "LEFT(TO_VARCHAR(t.d_c5_visited, 'YYYY-MM-DD\"T\"HH24:MI:SS'), 7) >= '2024-03'" in dated
    assert "<= '2024-03'" in dated
    # A bound that is no date, on a date column, is refused rather than compared as text.
    assert (
        metric_expression(
            {"measure": "count", "filters": [{"column": "visited", "op": "between", "min": "x"}]},
            chosen,
            "1",
        )
        is None
    )


def test_an_option_of_a_question_not_everyone_was_asked_is_shared_among_those_asked() -> None:
    asked = "Which do you prescribe?"
    columns = [
        *_COLUMNS,
        _column(8, "Q8 alpha", "number", "flag", question=asked, profile={"answered": 3}),
        _column(9, "Q8 beta", "number", "flag", question=asked, profile={"answered": 2}),
    ]
    measures = [{"name": "alpha", "measure": "share", "columns": ["Q8 alpha"]}]
    table = _table(measures=measures)
    chosen = view_columns(table, columns)
    by_name = {column.row["name"]: column for column in chosen}

    share = metric_expression(measures[0], by_name, "1", columns)
    assert share is not None
    assert "(t.f_c8_q8_alpha IS NOT NULL OR t.f_c9_q8_beta IS NOT NULL)" in share
    # Its other option left out of the view, the base cannot be counted: no metric.
    del by_name["Q8 beta"]
    assert metric_expression(measures[0], by_name, "1", columns) is None


def test_metric_names_stay_distinct_and_literals_are_never_clipped() -> None:
    long_label = "L" * 1200
    columns = [*_COLUMNS[:1], _column(1, "region", "number", "dimension", labels={"1": long_label})]
    measures = [
        {"name": "Größe", "measure": "count"},
        {"name": "größe", "measure": "count"},
        {"name": "日本", "measure": "count"},
        {"name": "long", "measure": "share", "columns": ["region"], "values": ["1"]},
    ]
    table = _table(measures=measures)

    sql = build_semantic_view_statement(table, view_columns(table, columns))

    assert "t.m_gr_e AS" in sql and "t.m_gr_e_1 AS" in sql and "t.m_measure AS" in sql
    assert f"THEN '{long_label}'" in sql


class _Cursor:
    def __init__(self, failing: str | None = None, rows: list[tuple[str]] | None = None) -> None:
        self.statements: list[str] = []
        self.params: list[list[object] | None] = []
        self.failing = failing
        self.rows = rows or []

    def execute(self, sql: str, params: list[object] | None = None) -> None:
        self.statements.append(sql)
        self.params.append(params)
        if self.failing and self.failing in sql:
            raise RuntimeError(
                f"SQL access control error: Insufficient privileges ({self.failing})"
            )

    def fetchall(self) -> list[tuple[str]]:
        return self.rows


def test_the_tables_replaced_are_the_graphs_or_the_files_rewritten() -> None:
    snapshot = SimpleNamespace(graph_id="g1", write_scope="graph_snapshot", documents=[])
    cursor = _Cursor(rows=[("data_table_x",)])

    assert existing_table_ids(cursor, snapshot) == ["data_table_x"]
    assert cursor.statements[-1] == "SELECT ID FROM KG_DATA_TABLE WHERE GRAPH_ID = ?"

    files = SimpleNamespace(
        graph_id="g1",
        write_scope="file_batch",
        documents=[{"file_id": "f2"}],
        reindex_file_ids=["f1", "f2"],
    )
    existing_table_ids(cursor, files)
    assert cursor.statements[-1].endswith("FILE_ID IN (?, ?)")
    assert cursor.params[-1] == ["g1", "f1", "f2"]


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

    assert len(failures) == 1 and "Insufficient privileges" in failures[0]
    # No view over a table that was not built.
    assert not any("SEMANTIC VIEW" in statement for statement in cursor.statements)


def test_a_role_that_may_not_create_views_stops_after_the_first() -> None:
    second = dict(_table(), id="data_table_" + "ef" * 16)
    batch = SimpleNamespace(
        graph_id="g1",
        documents=[],
        data_tables=[_table(), second],
        data_columns=[*_COLUMNS, *(dict(row, table_id=second["id"]) for row in _COLUMNS)],
    )
    cursor = _Cursor(failing="CREATE OR REPLACE SEMANTIC VIEW")

    failures = publish_semantic_views(cursor, batch, [])

    assert len(failures) == 1
    assert sum("SEMANTIC VIEW" in statement for statement in cursor.statements) == 1
