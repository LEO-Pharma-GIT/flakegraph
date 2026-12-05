# SPDX-License-Identifier: Apache-2.0
"""A data file's tables, kept as data that can be counted and compared.

A sheet of records - one row per respondent, sample or sale, one column per
variable - answers questions by aggregation ("what share of dermatologists in
Germany prescribe X?"), which no reading of its rows as text can do. Such a
sheet is kept whole as a data table: its columns with their values, and what a
codebook or the header says each column and value means. This is the semantic
model a question is answered against.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

DataValue = float | str | None
# A date column holds ISO dates ("2024-03-15", or with a time "2024-03-15T10:30:00").
ColumnType = Literal["number", "text", "date", "empty"]
# What a column is for when a question is answered against its table:
#   identifier - names each row (a respondent or record number); never aggregated
#   weight     - a survey weight each row counts with
#   flag       - marks a row as having something (a ticked option: 1 or blank, 0/1)
#   dimension  - a category rows are grouped or filtered by (country, specialty)
#   measure    - a quantity that is summed, averaged or compared
#   text       - free text: open answers, comments, names
ColumnRole = Literal["identifier", "weight", "flag", "dimension", "measure", "text"]


class DataColumn(BaseModel):
    """One column of a data table: its values, and what they mean."""

    position: int = Field(ge=0)
    name: str
    # What the column holds, as a codebook or a second header row says it;
    # ``question`` is the question a survey column answers.
    label: str | None = None
    question: str | None = None
    # Columns answering one question (the options of a grid) share a group.
    group: str | None = None
    type: ColumnType
    role: ColumnRole
    # What each coded value stands for: {"1": "Germany", "2": "Switzerland"}.
    value_labels: dict[str, str] = Field(default_factory=dict)
    # Spellings of one value merged into the one its rows say most often:
    # {"Germany": ["DE"]} when a column writes Germany both ways.
    spellings: dict[str, list[str]] = Field(default_factory=dict)
    values: list[DataValue] = Field(default_factory=list)


class DataTable(BaseModel):
    """A sheet or delimited file read as records under one header row."""

    name: str
    # The sheet, and the page of the document it is read on (a workbook's
    # sheets are its pages, from 1); a delimited file has one page.
    sheet: str | None = None
    page_number: int = Field(ge=1)
    row_count: int = Field(ge=0)
    columns: list[DataColumn]
    # The sheet whose rows said what the columns and codes mean, if one did.
    codebook: str | None = None
    # Whether the sheet's page reads as a description of the table rather than
    # as its cells: a table too large to read row by row is described.
    described: bool = False
