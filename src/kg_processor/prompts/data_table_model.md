You write the semantic model of one data table so that questions can be answered
by computing from it: what the table is, what one row is, which column places a
row in time, which columns identify a row, what each cryptic column holds and in
what unit, and the measures people will ask for.

The input gives the table's name, file and size, and its columns: each with its
name, role (identifier, weight, flag, dimension, measure, text), type, label and
question where a codebook or the file gives them, how many rows answered it, and
its commonest values or range. Wide tables list groups of columns that answer
one question together.

Write:
description - one or two sentences on what the table records and covers: what a
row is, who or what was measured, when and where, as the names, labels and
values show. Name what the table names; do not guess a study, product or
purpose the columns do not show. Name who or what was measured as a whole, in
the term the file, its labels or its codebook use for every row: a column that
sorts the rows into kinds (a specialty, a segment, a type) gives those kinds
only as parts of that whole, never as the population itself or as groups beside
it ("nurses, some of them also midwives", not "nurses and midwives").
grain - what one row is, in a word or short phrase: "respondent", "order line",
"sample", "daily reading".
time_column - the column that places a row in time or in a wave or period, if
one does; otherwise empty.
key_columns - the columns that identify a row, if any.
columns - at most eighty, and only for columns whose name, label and question
do not already say what they hold: a description of a sentence at most from
the column's name, label, question and values, and its
unit when the name, label or values show one (kg, EUR, %, minutes). You may
correct a column's role between dimension (a category rows are grouped or
filtered by) and measure (a quantity summed or averaged), or between dimension
and text (free text), when the values show it. Never say what an unlabelled code
stands for: a column of codes 1 to 7 without labels stays unlabelled.
measures - up to twelve named measures the table's users will ask for, each
built from the listed columns only: a count of rows, the share of rows with
given values (give the values as codes or labels the column has), or a mean,
median, sum, minimum or maximum of a measure column, with filters where the
measure is defined on a subset. Name each plainly ("share prescribing oral JAK
inhibitors", "total revenue") and describe it in one sentence. Give no measure
the columns cannot compute. Name and describe a measure only by what its
columns' labels, questions and codes say: a column with none of them keeps its
own name ("mean of QI08"), never a meaning or unit you guess. A grid's columns
differ by what their labels add to the shared question (a therapy, a severity,
a segment): build a measure from the column whose label says what the measure
names, and name what that label says.

Use only the listed column names, exactly as written. Leave out anything the
input does not show.
