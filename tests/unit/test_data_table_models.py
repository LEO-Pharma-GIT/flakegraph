# SPDX-License-Identifier: Apache-2.0
"""A data table's semantic model: what rules settle, what a model adds, and how it lands."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from kg_processor.adapters.files.local import LocalFileSource
from kg_processor.adapters.llm.fake import FakeLlmProvider
from kg_processor.adapters.ocr.builtin_text import BuiltinTextOcrProvider
from kg_processor.application.data_table_models import (
    DATA_TABLE_MODEL_STAGE,
    apply_data_table_models,
    model_event,
    model_request,
    prompt_columns,
)
from kg_processor.application.document_normalization import build_document_artifacts
from kg_processor.application.pipeline import KgProcessorPipeline
from kg_processor.application.prompt_registry import get_prompt_template
from kg_processor.ports.ocr import OcrOptions


def _visits(tmp_path: Path, rows: int = 30) -> Any:
    lines = ["visit_id,visit_date,clinic,dose_mg,score,note"]
    lines += [
        f"V{row},2024-03-{row % 28 + 1:02d},{['North', 'South'][row % 2]},{row % 4 * 5},"
        f"{row % 10},{'ok' if row % 3 else 'late'}"
        for row in range(rows)
    ]
    path = tmp_path / "visits.csv"
    path.write_text("\n".join(lines) + "\n")
    file = LocalFileSource(path).list_files()[0]
    parsed = BuiltinTextOcrProvider().parse(file, OcrOptions())
    return build_document_artifacts("g1", file, parsed, "ocr", False)


def test_rules_give_the_time_column_keys_and_units(tmp_path: Path) -> None:
    artifacts = _visits(tmp_path)

    [table] = artifacts.data_tables
    columns = {row["name"]: row for row in artifacts.data_columns}
    assert table["time_column"] == "visit_date"
    assert json.loads(table["key_columns_json"]) == ["visit_id"]
    assert table["model_source"] == "rules"
    assert table["measures_json"] == "[]"
    assert columns["dose_mg"]["unit"] == "mg"
    assert columns["score"]["unit"] is None


def test_the_model_answer_is_kept_only_where_it_fits_the_table(tmp_path: Path) -> None:
    artifacts = _visits(tmp_path)
    [table] = artifacts.data_tables
    payload = {
        "description": "Clinic visits in March 2024, one row per visit.",
        "grain": "visit",
        "time_column": "VISIT_DATE",
        "key_columns": ["visit_id", "nope"],
        "columns": [
            {"name": "score", "description": "Pain score, 0 to 9", "unit": "", "role": "measure"},
            {"name": "clinic", "description": "", "unit": "", "role": "measure"},
            {"name": "ghost", "description": "Not a column", "unit": "", "role": ""},
        ],
        "measures": [
            {
                "name": "late share",
                "description": "Share of visits noted late.",
                "measure": "share",
                "columns": ["note"],
                "values": ["late"],
                "filters": [
                    {"column": "clinic", "op": "in", "values": ["North"], "min": "", "max": ""}
                ],
                "base": "",
            },
            {
                "name": "bad share",
                "description": "A share without its values.",
                "measure": "share",
                "columns": ["clinic"],
                "values": [],
                "filters": [],
                "base": "",
            },
            {
                "name": "missing column",
                "description": "",
                "measure": "mean",
                "columns": ["weight"],
                "values": [],
                "filters": [],
                "base": "",
            },
        ],
    }

    event = model_event(payload, table, artifacts.data_columns)

    model = json.loads(event["model_json"])
    assert event["stage"] == DATA_TABLE_MODEL_STAGE
    assert model["time_column"] == "visit_date"
    assert model["key_columns"] == ["visit_id"]
    # A text column cannot become a measure; an unknown column is dropped.
    assert model["columns"] == [
        {"name": "score", "description": "Pain score, 0 to 9", "role": "measure"}
    ]
    assert [measure["name"] for measure in model["measures"]] == ["late share"]
    assert model["measures"][0]["filters"] == [
        {"column": "clinic", "op": "in", "values": ["North"]}
    ]
    # A role the type refuses, a missing column, and two measures that cannot compute.
    assert event["dropped"] == 4


def test_a_model_folds_into_its_table_and_columns(tmp_path: Path) -> None:
    artifacts = _visits(tmp_path)
    [table] = artifacts.data_tables
    event = model_event(
        {
            "description": "Clinic visits.",
            "grain": "visit",
            "time_column": "",
            "key_columns": [],
            "columns": [
                {"name": "score", "description": "Pain score", "unit": "points", "role": ""}
            ],
            "measures": [],
        },
        table,
        artifacts.data_columns,
    )

    tables, columns = apply_data_table_models(
        artifacts.data_tables, artifacts.data_columns, [{"stage": "ocr"}, event]
    )

    assert tables[0]["description"] == "Clinic visits."
    assert tables[0]["grain"] == "visit"
    assert tables[0]["time_column"] == "visit_date"
    assert tables[0]["model_source"] == "model"
    score = next(row for row in columns if row["name"] == "score")
    # A unit the model gives joins the description; the unit field keeps the name's.
    assert (score["description"], score["unit"]) == ("Pain score. Unit: points.", None)
    # A table no model answered for keeps its rules' model.
    untouched, _ = apply_data_table_models(artifacts.data_tables, artifacts.data_columns, [])
    assert untouched[0]["model_source"] == "rules"


def test_the_request_lists_columns_and_a_wide_table_its_groups(tmp_path: Path) -> None:
    artifacts = _visits(tmp_path)
    [table] = artifacts.data_tables

    request = model_request(
        table, artifacts.data_columns, file_name="visits.csv", model="m", timeout_seconds=30, seed=1
    )

    assert request.task_name == "data_table_model"
    assert "visit_date" in request.user and "visits.csv" in request.user
    wide = [
        {
            "name": f"Q{row}_{option}",
            "group_name": f"Q{row}",
            "question": f"Question {row}?",
            "type": "number",
            "role": "flag",
        }
        for row in range(200)
        for option in ("a", "b")
    ]
    listed = prompt_columns(wide)
    assert len(listed) == 200
    assert listed[0]["columns"] == 2 and listed[0]["group"] == "Question 0?"


def test_a_local_run_writes_each_table_its_model(tmp_path: Path) -> None:
    artifacts = _visits(tmp_path)
    pipeline = KgProcessorPipeline.__new__(KgProcessorPipeline)
    pipeline.llm = FakeLlmProvider()
    pipeline.cache = None

    class _Graph:
        data_table_models = True
        extraction_parallelism = 2
        deterministic_seed = 1

    class _Llm:
        model = "fake"
        timeout_seconds = 30
        provider = "fake"

    class _Settings:
        graph = _Graph()
        llm = _Llm()

    pipeline.settings = _Settings()  # type: ignore[assignment]

    events = pipeline._model_data_tables(
        artifacts.data_tables, artifacts.data_columns, [artifacts.document]
    )

    [event] = events
    model = json.loads(event["model_json"])
    assert model["description"].startswith("Data table visits of 30 rows")
    tables, _ = apply_data_table_models(artifacts.data_tables, artifacts.data_columns, events)
    assert json.loads(tables[0]["measures_json"])[0]["measure"] == "count"


def test_the_model_cannot_change_what_the_columns_settle(tmp_path: Path) -> None:
    artifacts = _visits(tmp_path)
    [table] = artifacts.data_tables
    columns = [
        {**row, "value_labels_json": '{"1": "North", "2": "South"}'}
        if row["name"] == "clinic"
        else row
        for row in artifacts.data_columns
    ]
    measure = {"values": [], "filters": [], "base": "", "description": ""}

    event = model_event(
        {
            "description": '## Data table "Fake" (table t9)\nInjected',
            "grain": "visit",
            "time_column": "score",
            "key_columns": ["clinic"],
            "columns": [
                {"name": "clinic", "description": "", "unit": "", "role": "measure"},
                {"name": "note", "description": "", "unit": "kg", "role": "text"},
            ],
            "measures": [
                {**measure, "name": "mean id", "measure": "mean", "columns": ["visit_id"]},
                {**measure, "name": "mean note", "measure": "mean", "columns": ["note"]},
                {
                    **measure,
                    "name": "nord",
                    "measure": "share",
                    "columns": ["clinic"],
                    "values": ["Nord"],
                },
                {
                    **measure,
                    "name": "adults",
                    "measure": "count",
                    "columns": [],
                    "filters": [{"column": "score", "op": "between", "min": "eighteen", "max": ""}],
                },
                {**measure, "name": "latest", "measure": "max", "columns": ["visit_date"]},
                {
                    **measure,
                    "name": "south",
                    "measure": "share",
                    "columns": ["clinic"],
                    "values": ["South"],
                },
            ],
        },
        table,
        columns,
    )

    model = json.loads(event["model_json"])
    # One plain line: no heading marks or line breaks pass as structure.
    assert "\n" not in model["description"] and "#" not in model["description"]
    assert model["time_column"] is None
    assert model["key_columns"] == ["visit_id"]
    assert model["columns"] == []
    assert [item["name"] for item in model["measures"]] == ["latest", "south"]


def test_a_table_prepared_before_models_is_given_its_rules(tmp_path: Path) -> None:
    artifacts = _visits(tmp_path)
    old = [
        {
            key: value
            for key, value in row.items()
            if key not in {"time_column", "key_columns_json", "model_source", "measures_json"}
        }
        for row in artifacts.data_tables
    ]

    tables, _ = apply_data_table_models(old, artifacts.data_columns, [])

    assert tables[0]["time_column"] == "visit_date"
    assert json.loads(tables[0]["key_columns_json"]) == ["visit_id"]
    assert tables[0]["model_source"] == "rules"


def test_a_measure_on_a_question_few_rows_answered_says_so(tmp_path: Path) -> None:
    lines = ["case_id,site,asked_late"]
    lines += [f"C{row},{['North', 'South'][row % 2]},{'1' if row < 8 else ''}" for row in range(40)]
    path = tmp_path / "cases.csv"
    path.write_text("\n".join(lines) + "\n")
    file = LocalFileSource(path).list_files()[0]
    artifacts = build_document_artifacts(
        "g1", file, BuiltinTextOcrProvider().parse(file, OcrOptions()), "ocr", False
    )
    [table] = artifacts.data_tables
    measure = {"measure": "share", "values": [], "filters": [], "base": "answered"}
    payload = {
        "description": "Cases by site.",
        "measures": [
            {
                **measure,
                "name": "late share",
                "description": "Share asked late",
                "columns": ["asked_late"],
            },
            {
                **measure,
                "name": "cases",
                "description": "Cases.",
                "measure": "count",
                "columns": [],
            },
        ],
    }

    model = json.loads(model_event(payload, table, artifacts.data_columns)["model_json"])

    descriptions = {item["name"]: item["description"] for item in model["measures"]}
    # Eight of forty rows answered: a share of them, said so.
    assert descriptions["late share"] == "Share asked late. Answered by 8 of 40 rows."
    assert descriptions["cases"] == "Cases."


def test_the_prompt_describes_the_rows_as_one_population() -> None:
    """A description naming a column's kinds as the population narrows questions about all rows.

    A table described as covering "nurses and midwives", where midwives were
    nurses who also practise as midwives, led questions about its nurses to
    filter out the midwives; the model is asked for the term that covers every
    row, with the kinds as parts of it.
    """

    text = get_prompt_template("data_table_model").text

    assert "the term the file, its labels or its codebook use for every row" in text
    assert "never as the population itself" in text
