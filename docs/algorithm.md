# How FlakeGraph Builds A Knowledge Graph

FlakeGraph converts source documents into canonical nodes and evidence-backed
edges through one provider-neutral processing contract. The same logical stages
run locally, across a Kubernetes fleet, or with Snowflake providers and storage.

[![Detailed FlakeGraph pipeline showing document preparation, entity-first relation extraction, corpus finalization, provider adapters, and runtime mappings](assets/flakegraph-pipeline.svg)](assets/flakegraph-pipeline.svg)

## Processing Stages

| Stage | Input | Work performed | Durable result |
| --- | --- | --- | --- |
| Prepare | Source files | OCR or text extraction with tables, charts and speaker notes kept as structured blocks, optional picture reading, layout normalization, stable document identity, bibliography- and table-aware chunking, and bounded document windows | Documents, pages, blocks, assets, and chunks with source offsets |
| Document context | Bounded front matter | Identify ontology-declared focal subjects such as the paper, method, product, or organization once per document; profile a dataset instead (catalogue, measurements, or other) and map a catalogue's columns to ontology relations; write each document's catalogue card | Reusable grounded context mentions for every body window; a dataset's kind, summary, and column relations; each document's card |
| Entity extraction | Bounded document windows | Extract grounded entity mentions in parallel, with bounded gleaning and cue-based audits | Independently mergeable mention observations |
| Entity inventory | Every entity window for one document | Deduplicate mentions into one immutable document-wide endpoint vocabulary | A complete entity inventory shared by relation windows |
| Relation extraction | Bounded document windows plus the document inventory and opening | Extract and ground relations, then verify them and the window's entities, in parallel | Independently mergeable relation observations with quotes, stated values, confidence, and provenance |
| Finalize | All observation shards in the corpus | Resolve identity, assemble canonical edges, remove invalid or isolated records, merge descriptions, embed graph records, detect communities, and evaluate quality | Canonical graph tables, evidence, communities, metrics, and traces |
| Publish | Validated graph tables | Write a complete version and atomically move the graph head | Local artifacts, Snowflake tables, or an exported distributed graph |

A document's chunks overlap by a few tokens, and a chunk whose text repeats an
earlier chunk of the same document - a sheet copied into another, a page
printed twice - is left out: the facts it holds keep the first copy as their
evidence, and no extraction call reads the same text twice.

## The Two-Pass Contract

“Two-pass” describes two parallel phases per document. It is not two complete
serial runs over the corpus.

1. **Entity pass.** Independently queueable windows emit typed mentions grounded
   to chunk spans. FlakeGraph applies ontology constraints and can run bounded
   gleaning or cue-based audits for missed mentions. Local threads or fleet
   workers process these windows concurrently.
2. **Inventory barrier.** FlakeGraph deduplicates all accepted mentions for one
   document. This is a metadata-only operation with no provider calls.
3. **Relation pass.** Every window receives the complete document inventory and
   a table of which relations each of its entity types may start and end. A
   relation references accepted IDs, so it can connect an endpoint introduced
   in another window. With `graph.relation_new_endpoints` (off by default),
   when its other end is a named thing of an ontology type the inventory lacks,
   the response may add it as a new endpoint (up to six a call); an added
   endpoint is grounded like any entity and joins the inventory, even if the
   relation that needed it is rejected. Relation windows
   remain independent and run concurrently. Each observation carries source
   evidence, and candidates requiring semantic judgment pass through the
   configured verifier.

Before these passes, the document-context stage inspects bounded front matter.
It makes document-level subjects available to body windows without repeating
the title and contribution framing in every model call. Bibliography-only
windows are excluded from ordinary extraction. On Kubernetes every window is a
task of its own, so a worker slot that finishes early takes the next window of
any document, and a retry repeats one window's model calls and no others.

## What The Model Is Told

The prompts (`src/kg_processor/prompts/`) are the same for any corpus; what a
domain means by its types and relations reaches the model in the ontology,
which every call carries as data - each type's and relation's description,
types, evidence cues, `guidance`, and `counter_examples`. The entity and
relation prompts ask for every stated thing and statement, and carry a few
conditional rules that apply only when an ontology configures the types they
name (goals and tasks, models, publication metadata). A prompt that tells a
model what not to return costs true entities and relations along with the false
ones, so exclusions are left to validation and verification. The reading rules
verification applies:

- A certificate, form, label, or data sheet names its subject in the header;
  each row is an attribute of that subject, and its limit and result are
  values, never entities. A column of codes names a method only where a cell
  holds a method's name. Signature, prepared-by, and page lines state nothing.
- A table cell relates to its row label and its column header.
- Position alone is not a relation: neighbouring lines, a shared list, or a
  heading above do not relate things, and a listed item is not part of the
  document that lists it.
- A cited work is the source of a claim, not its subject.
- A number or label that a legend defines ("compound 3") stands for the name
  the legend gives: the name is the entity, the number its alias there. A code
  that identifies a thing is its alias too.
- Class terms and headings ("suppliers", a section title) are not entities.

A prompt change bumps `TWO_PASS_PROMPT_REVISION`, which every extraction trace
and cache key records.

## Evidence Grounding

Every entity and relation keeps an exact span of source text as its evidence.
Grounding is the deterministic check - string matching, no model call - that
makes this true. The model returns a quote and names the chunk it came from;
grounding then:

1. Looks for the quote in that chunk, tolerating differences in whitespace,
   letter case, compatibility characters such as ligatures, and line-break
   hyphens (a quote may keep the hyphen or drop it), but never a changed or
   missing word. HTML character references a parser left in the text ("&amp;")
   read as their characters, and table markup - HTML cell tags and cell bars -
   reads as whitespace, so a quote that reads across a table row as prose
   ("Item label: NORTHWIND BASE") matches the cells it spans.
2. For a relation, requires each endpoint's name, alias, or local surface as a
   whole-word match inside the quote, the two mentions not overlapping. Letters
   and digits within a name may be written together or apart ("GG918",
   "GG-918"); a name's last word may carry a plural or genitive ending ("Acme
   Pharmas", "tablets"); an underscore separates words, as in file names and
   codes ("DOC_731902"). A name that contains the other endpoint's name is
   evidence of their relation on its own: "10% urea foam" is a foam.
3. Otherwise finds the shortest run of one to three sentences in that chunk
   that names both endpoints. A sentence ends at a line break, at the end of an
   HTML table row, or at terminal punctuation followed by whitespace, so a
   decimal such as "0.10" stays whole.
4. Otherwise accepts a quote given in pieces joined by "...", when every piece
   occurs exactly in the chunk and the pieces together name both endpoints; the
   evidence is the exact stretch of source from the first piece to the last.
   This is how a form, certificate, label, or table states a fact: the subject
   in a header, the value in a field below.
5. Last, runs steps 1 to 4 again reading the text OCR-tolerantly, for text
   whose OCR ran words together ("NorthwindChemicalsLtd") or misread a letter
   ("Stab1lity"). This view compares letters and digits only, and a few known
   misreadings count as the same character: l, 1, I and j; c, e and o; o and
   0; s and 5; b and 8; and "rn", "cl" and "ii" for "m", "d" and "u". A name
   may lose or gain spaces here once it has six letters and digits, and may
   have one misread character in every eight once it has five; a letter pair
   read as one only in a name of eight. A digit may stand for a letter only in
   a word of letters, and a letter for a digit only inside a number, so a code
   whose letters meet its digits must match as written. A match may begin or
   end inside a longer word only where the text there is glued - where a space
   in the name falls inside that same word of the text - so "Test Method" is
   not found in "the latest method", a one-word name is never found inside
   another word, and a number is never cut short. On a table row a change of
   case marks an edge too, for a cell that lists several values with nothing
   between them: "Northwind" is found in "Acme ApSNorthwindGlobex Ltd"; in prose
   a change of case stays inside a name. The evidence is still the
   exact source text, recorded with `evidence_method: ocr_tolerant`
   (`ocr_tolerant_grounding` in the window's record actions).
6. Drops the record as `ungrounded_quote`.

An entity is grounded the same way, with its name in the quote. When the model
put the name in its own words - "pH measurement" for "the pH of the syrups was
measured" - the entity is kept if its quote is verbatim and every word of the
name is a word of the quote, short words exactly and longer ones up to their
ending (`repaired_rephrased_name`). The OCR-tolerant reading comes after that.
A document-context entity's name must be in its quote; the OCR-tolerant
reading applies there too, so a subject the model named "Orion 43204" from a
header printed "ORION 432O4" is kept as `ocr_tolerant`. A relation whose
evidence names an endpoint only as OCR printed it keeps that exact text as the
endpoint's surface, and an entity whose name occurs in a window only as OCR
printed it is still offered to that window's relation call.

An entity type marked `document_subject` names what a document itself is or
describes - a paper's own title, the material a certificate or data sheet
covers. When the document-context pass finds such an entity, a statement about
it may leave its name out: its field or sentence grounds the target alone.

Evidence that lies within one delimited row must name both endpoints in that
row. A delimited row is one line that tildes, cell bars, or tabs divide into at
least three cells; prose uses a tilde singly ("~5 mg"), and semicolons divide
its clauses more often than cells. HTML table rows are not held to the rule: a
certificate's table leaves its subject to the header, and a cell may list
several values. A row states the facts of the things it names, and the rows
beside it hold near-identical things - another salt of the same substance,
another route or dosage form - so a local surface the model gave can match a
shorter or neighbouring cell. An endpoint is therefore named in the row only
by its own name or an alias: every word of it, a run of letters or of digits,
occurs in the row when both are read case-insensitively without spaces or
punctuation, leaving out words of one or two letters but never a number.
"tri-Zorvane citrate" is named in "TRIZORVANE CITRATE~ORAL"; "Zorvane
phosphate, monohydrate" is not named in "Zorvane phosphate, anhydrous~ORAL". A
relation whose row leaves an endpoint unnamed is rejected as
`row_endpoint_unnamed`, however its evidence was found; only the document's
subject may go unnamed, as above. Folder links and `ontology_cue` evidence are
not grounded this way and are not held to the rule.

With `graph.llm_grounding_fallback`, relations still ungrounded get one more
chance: one call per window shows the cited text as numbered units (the same
sentences, rows, and lines) and the model answers only with unit numbers. Code
confirms both endpoints occur in the chosen units, and the evidence is the exact
source stretch they span, recorded with `evidence_method: llm_located`. When the
chosen units name one endpoint, the stretch may extend within the chunk to the
nearest unit naming the other - a paragraph's topic and a detail several
sentences later - bounded like a quote in pieces (`llm_grounding_extended`).
When the chosen units name neither endpoint nor reach one within those bounds -
typically a table row about a subject the document names once, in its header -
the relation is not dropped: its evidence is the stretch the units span,
recorded as `llm_verified`, and it is kept only if the verifier supports it
(`llm_grounding_to_verifier`). A single delimited row chosen this way still
names every endpoint but the document's subject, or the relation is
`row_endpoint_unnamed`. Relations with `llm_located` or `llm_verified`
evidence are always verified, even with `graph.verify_relations` off.

With `graph.entity_grounding_fallback`, entities string grounding could not
place get the same treatment: the window's chunks are shown as numbered units,
the model points at the lines that name each one, and code requires those lines
to lie in one chunk and share a word stem with the name. The evidence is the
exact stretch; it is `llm_located` when it contains the name and
`llm_confirmed` when it states the thing in other words ("stable for 4 weeks"
for stability). Every evidence row records its `method` - `llm`,
`llm_located`, `llm_confirmed`, `llm_verified`, `ocr_tolerant`, `ontology_cue`,
`type_resolved` for a held relation finalization admitted, or `folder` for a
folder entity and the links to it (see below) - so a consumer can keep only
evidence that names its subject verbatim, or judge admitted relations apart. A relation the model located whose lines name an endpoint only
as OCR printed it is `ocr_tolerant`.

With `graph.relation_relabel`, a statement whose relation does not allow its two
entity types is offered, in one call per window, the relations the ontology
does allow between them in either direction; the model picks one or none. A
relabelled statement passes every check again and keeps the type the model
first gave it as `proposed_relation_type`. One it declines is rejected as
`domain_or_range_violation`.

An ontology may list `relation_rewrites`: a statement of a named relation
between named entity types is kept under the relation the rewrite gives
(`TESTED_BY` from a product to a quality attribute kept as
`HAS_QUALITY_ATTRIBUTE`). A rewrite may only name a relation whose own type rules
admit those types. Failing a rewrite, an ontology may name a
`fallback_relation`, typically `RELATED_TO`, that keeps any statement whose own
relation does not allow its two entity types. Either way the type the model
stated stays on the observation as `proposed_relation_type`, and the console
shows it on the edge. Without either, such a statement is rejected as
`domain_or_range_violation`.

Relations a rewrite would reach are not offered to the model in its table of
what each entity type may start and end: the model names a relation the types
allow, and a rewrite only keeps, afterwards, a statement that broke those rules
anyway. Offering the stated relation as well would invite the statement the
rewrite exists to repair.

A window reads each entity under one type, and that reading can be wrong: a
substance typed as a material here is typed as an ingredient in other
documents. With `graph.relation_type_resolution`, a statement rejected only for
its entity types - after any rewrite, fallback, or relabel was tried - is still
grounded like any other and, if grounding places it, held: it leaves the
window as a held relation with its stated type and full evidence, passes the
verifier in batches of its own, and is never counted among the kept relations.
It is also recorded as a `domain_or_range_violation` rejected record, so
nothing is lost if finalization does not admit it (see Corpus Finalization).

A name that wholly matches one of the ontology's `identifier_patterns` - a
registry or catalogue number - is rejected as `identifier_as_entity`, and kept
as an alias when the model gives it as one of an entity's aliases and the
source contains it. The entity pass is sent the patterns, so the model can give
such a code as an alias in the first place.

Every record validation turns away is listed in the `rejected_records` table:
its document, page, reason, and what it stated - an entity with its type, or a
relation with both ends, their types, and its quote. Only a repeat of a record
the graph kept is left out. The run report summarizes them by reason and names
the relation type rules the model broke most, with an example of each, so an
ontology's author can see which rules cost statements.

A relation call that returns its full record limit is continued with what it
has already found, and an empty answer over a large inventory is retried, up to
twice, with another seed (`relation_continuation_max_passes`,
`relation_empty_retry_min_entities`, `relation_empty_retry_max_attempts`).

An entity call that proposes nothing is asked again, up to twice
(`entity_empty_retry_max_attempts`). A served model can answer a window full of
entities with an empty list, and answer the same request in full the next time;
without the second call the window's entities, and every relation between them,
are lost without an error.

An entity type marked `statement: true` holds what a source states - a finding,
a requirement, a decision - rather than a named thing. Such types are extracted
in a pass of their own, with its own instructions and gleaning: a model asked for
names and statements at once lists the names and leaves out most of what the text
states. A statement's name is a full sentence, up to 320 characters, that says
what its passage leaves to the context, so the name need not occur in the text.
Its quote must, and so must every figure in the name, somewhere in the same
chunk; otherwise the record is rejected.

For relations, a statement whose name completes its passage is found in the text
by that passage, so it can be linked to the things the passage names.

Two more rules guard what a statement claims. A row of a table printed with
spaces alone loses its empty cells, so a row with fewer values than the fullest
row around it does not say which columns its values stand in: a statement that
quotes one is rejected (`table_columns_unknown`). Rows with marked cells - HTML
or cell bars - are read as usual. Then one call per eight statements asks whether
the window states each of them, naming the row and column of every figure first;
those it does not state (`statement_not_stated`) and those a reader could not
place without the document (`statement_unclear`) are rejected. If that call fails,
its statements are kept.

## Verification

Grounding proves that a record's words are in the text; it cannot prove that
the text states the relation, or that a name names one thing. After a relation
window's relations are grounded, one verification call judges both: the
window's relations (`graph.verify_relations`, on by default) and the entities
extracted from the window's own chunks (`graph.verify_entities`, on by
default). Calls carry up to 32 relations and 40 entities, as many calls as the
longer list needs, and the response schema requires exactly one decision per
relation and per entity.

Every call carries the ontology's relation and entity definitions - with their
`guidance` and `counter_examples`, which is where a domain says what does and
does not state each relation - then the document's opening and the window. The
opening is the first 1,500 characters of the document's first chunks, with the
document's subjects where the context pass found them: a certificate or data
sheet names its subject once, at the top, and every row below is about it.
Ontology and opening come first so the provider's prefix cache covers them
across the windows of a document. Locally, openings are read from the chunks;
in a fleet the document-context task reads them once and the entity inventory
carries them to every relation task.

The verifier applies general rules of evidence: a relation needs a predicate
linking both ends in the stated direction; ends that are only adjacent in a
list, table, or layout are not related; a citation names a source, not the
subject of the citing text; a table cell relates to its own row label and
column header; composition wording ("made from", "derived from") is not
containment unless the relation's guidance says so; a signature, author line,
or name under a heading is not responsibility; a claimed relation is supported
when its quote makes the claim (see Reported And Claimed Relations). A relation
it does not support is rejected with the rule it fails - `verification_adjacency`,
`verification_citation`, `verification_table_cell`, `verification_not_stated`,
`verification_wrong_direction`, `verification_wrong_endpoint`, or
`verification_composition` - or with `verification_contradicted` or
`verification_insufficient` when it names none. A supported relation below
`graph.verification_min_confidence` is rejected as
`verification_low_confidence`, one without a verdict - after the verifier was
asked once more for just the relations and entities its reply left out
(`relation_verification_reask`) - as `verification_omitted`,
and one whose call failed as `verification_error`. A call whose reply stops at its
output-token limit is asked again in halves, down to single relations and
entities, before any of it is given up; each split is listed in the trace
(`relation_verification_split`).

An entity is kept when it names one specific thing of its type. One that names
a class or category, a heading, a placeholder, or a value is rejected as
`verification_generic`, `verification_heading`, `verification_placeholder`, or
`verification_value`, and a specific thing none of the ontology's entity types
covers as `verification_out_of_scope`. A specific thing of another type is a
fact to keep: every verdict names a configured type, and a mention judged
`wrong_type` is retyped to the one named, with its evidence unchanged, its
first type kept as `proposed_type` and the change listed in the trace
(`retyped_entity`). The verdict for a
name applies to every mention of it in the window. Document-context mentions
are not judged, and an entity whose verdict is missing is kept.

A relation in any window of the document may use a judged mention, so the
verdicts apply when the document's windows are combined. A mention judged
generic that is an end of a relation the document states keeps its node - the
class the source relates something to ('contains emulsifiers') is that fact's
end - and the trace counts it as `kept_relation_end`. Any other rejected
mention is removed with every relation that used it, each recorded as
`verification_endpoint_rejected`. A relation on a retyped mention is checked
again against its type rules under the new type, as extraction checks it: kept
when its own relation still admits the types, kept under a rewrite or the
fallback relation when one does (the stated type then stays as
`proposed_relation_type`), and otherwise rejected as
`domain_or_range_violation`. Entities of windows with no relation pass - a
catalogue dataset's rows - are not verified.

Every rejection is a row in `rejected_records`, beside the ones grounding makes.

## Values On Relations

A relation type marked `quantities` carries the values its relation states: a
limit, a range, a result. Each is kept with its exact text, a kind, a unit, a
comparator, and bounds parsed from the text, on the relation's observation. A
value whose text the evidence does not contain is dropped. Once an ontology has
such a relation type, an entity whose name is only a value - "≤ 0.10 %",
"154 - 162" - is rejected, except under a type marked `identifier`, whose names
are codes or numbers (a batch or lot number).

## Reported And Claimed Relations

A text can state a relation as a fact, a finding, or an observation, or only
claim, propose, or allow it: a stated use or purpose ("useful for", "may be
used to", "intended for"), a claim, a proposal, or a hypothesis ("could
inhibit"). Both are statements of the text and both are kept. The relation
pass gives every relation an `assertion` - `reported`, or `claimed` for one the
text only claims - and the observation carries it. The verifier sees it and
judges a claimed relation by whether the quote makes that claim for its ends;
a claim is not rejected for being unproven.

An edge is `claimed` only when every observation of it is: one source that
reports the relation makes the edge `reported`. Edge observations keep their
own assertion, so a reader sees which sources claim and which report. The
console marks claimed edges and can hide them in Explore. Where relations reach
a model as context - a community report's relation and evidence lines, the
console's Ask retrieval - a claimed one is marked, and the prompt says it is a
claim, not an established finding, for the report or answer to say so.

## Folders And File Names

Where a file sits says what it belongs to: an image named `IMG_0392.jpg` in
`Formulation Lab/Trial 3/Pictures/` belongs to that trial. With
`files.location_page` (on by default) every document starts with a page 0 that
states its location relative to the source root - its folders and its file
name. Extraction reads that page like any other text: a folder or file name that
names a project, an experiment, a material, or a batch becomes an entity grounded
in it, a folder's thing is part of its parent folder's thing, and the
document-context pass may take a document's subject from its file name. The
document row records the `folder`.

The file itself is the document, which already has its row, so what the page
says about where the document sits is never an entity: a name read off the
location page that is the file name, a folder path (".../Trial 3"), or one of
the page's lines ("File: report.pdf") is rejected as `location_page_name`,
from the entity pass and from a relation's added endpoints alike. A single
folder's name, or part of the file's, that names a thing - "Trial 3", a batch
number - is kept.

### Tying Documents To Their Folder

Sometimes the folder a file is filed in says what the file belongs to: every
document under `Northwind Pricing Study/` is about that study, every document
under `Contract ACME-0042/` about that contract. An ontology's `folder_entity`
says so:

```yaml
name: studies
description: Research studies and the products their documents describe.
mode: hybrid
entity_types:
  - name: STUDY
    description: A research study a folder of documents belongs to.
  - name: PRODUCT
    description: A product a document describes.
relation_types:
  - name: TESTED_IN
    description: A product is tested in a study.
    source_types: [PRODUCT]
    target_types: [STUDY]
folder_entity:
  entity_type: STUDY        # must be an entity type of the ontology
  relation_type: APPEARS_IN # the default
  level: 1                  # folders below the source root; 1 is the top folder
  excluded_file_ids: []
  excluded_paths:
    - Northwind Pricing Study/shared/glossary.pdf
```

Each document then gets one entity of `entity_type` for its folder at `level`,
and every entity found in the document is linked to it by `relation_type`. A
file with no folder at that level - one directly at the source root, for a
level of 1 - is tied to no folder.

The entity is named by the folder's own name at that level, not by the path
to it, and folders of one name at that level are one entity. The level to
choose is therefore the one whose folder names identify the thing: for files
under `Projects/Northwind Pricing Study/` and `Archive/Northwind Pricing Study/`
that is level 2, and both folders are the one study `Northwind Pricing Study`.
When every file sits below one shared folder, as a picked or dropped folder
does, that folder is level 1 and the folders that tell the files apart start
at level 2.

The folder entity is a document-context mention found by code, not by the
model: its name is that folder's name as the location page writes it, and its
evidence is that name on the page's folder line (`method: folder`). Every
document of one folder therefore names one entity, however a model would
phrase it, and the name rule that keys every node merges them. A
mention the text makes of the same thing under the same name and type merges
with it like any other. One small model call per document reads the folder,
the file name and the document's opening, and returns a clean name and one
sentence; the sentence, carrying the clean name, and the folder's whole path
are the entity's description.
A failed, refused, or empty answer leaves the description to the folder alone.
Relation extraction is never offered the folder entity as an endpoint. The
folder name must lie whole in one chunk of the location page, its evidence; a
document whose folder name no chunk holds whole - a name longer than a chunk -
gets no folder entity, and its `folder_entity` trace event says so
(`folder_name_split`).

The links are added when the graph is finalized, the same way by the local and
the Spark finalizer: one per entity and document, grounded on the document's
folder line, never verified, and none from an entity resolved into the folder
entity itself. An entity named in several documents of a folder has one edge
to it, with an observation for each document, so its weight counts them.

If the profile has no relation of that name, it is added: from any entity type
to the folder's type, `structural: true`. A relation the profile defines under
that name must already be structural and admit any source. A structural
relation is never offered to the model, and the edges of one take no part in
community detection, the co-mention projection, the isolate, component and
vocabulary checks, or isolate pruning, where an entity only a structural edge
reaches counts as isolated: a folder linked to everything filed in it would
otherwise make communities of folders instead of topics. The edges stay in
the graph and in every export, so a query can still ask what a study holds.
A structural relation's names and aliases are never a stated relation's: a
statement the model gives one of them is handled as any label outside the
vocabulary - rejected by a closed profile, kept by another under its
`fallback_relation` or else an open `RELATED_TO`, the label it gave kept as
the stated type - so only the folder links carry the structural type. Both
finalizers apply the same rule to stored statements.

The exclusions are read when a graph is finalized. A document listed by file id
or by its path below the source root keeps its entities but is tied to no
folder, and a folder whose every document is excluded is no entity at all.
Extraction reads the profile without them, under a checksum of its own, so
changing them reuses every stored extraction: on the fleet, a revision with new
exclusions and `--rebuild` finalizes a new version from the stored artifacts,
and nothing is extracted again. An excluded document's folder mention is left
out before entity resolution, by every finalizer; a local run caches its
extraction already resolved, so its cache key names the excluded documents it
holds. A revision may change only the exclusions: one that changes the folder
entity's type, relation or level, or turns it on or off, is refused unless it
extracts the document context of every kept document again
(`--reextract all --from context`), since each kept document's folder mention
is stored with its context. A folder entity needs `files.location_page`; a
configuration that turns the page off is refused when it loads.

## Documents, Datasets, And Images

Each source file is a document, a dataset, or an image, by its type. A dataset -
a spreadsheet, delimited table or data file (`.xlsx`, `.xls`, `.ods`, `.csv`,
`.tsv`, SPSS, Stata, SAS, Parquet, Feather/Arrow, JSON records) - is profiled from
its name and opening rows:

| Profile | Entity pass | Relation pass |
| --- | --- | --- |
| `catalogue`: rows name things of the ontology's types | yes | by its column relations |
| `measurements`: rows record values for named things | yes | yes |
| `other`: calculations, templates, schedules, forms | yes | no |

A catalogue's row states relations through its columns: a material list names a
material, its code, its supplier, and its grade; a list of ingredients names
each one, the form it is used in, and the most it may hold. The same profile
call maps the catalogue's columns from its header: one `subject` column names
each row's thing; a `relation` column names another thing that an ontology
relation links to it; a `value` column holds values, optionally the quantities
of one relation column's relation (`of_column`); an `alias` column is the
subject's own code. The mapping is checked against the ontology - entity types,
relation names or aliases, and their type rules, which also decide whether the
subject is the relation's source or its target - and a column the ontology
cannot hold is turned away with its reason (`unknown_relation`,
`relation_type_rules`, `no_subject`, ...). The profile event in the extraction
trace records both the kept `columns` and the `rejected_columns`.

### Data tables

A sheet of records - one row per respondent, sample or sale, one column per
variable - answers questions by counting, averaging and comparing its values,
which no reading of its rows as text can do.

A statistical, columnar or record file is a table by construction and is kept
as one (`adapters/ocr/data_files.py`): SPSS (`.sav`, `.zsav`, `.por`), Stata
(`.dta`) and SAS (`.sas7bdat`, `.xpt`) files bring their own codebook - each
variable's label (a question when it asks one), value labels and measurement
level, which settles whether a numeric column is a category or a quantity -
and Parquet, Feather/Arrow and JSON records (`.jsonl`, `.ndjson`, or a `.json`
list of objects, nested objects flattened into dotted columns) their types and
any field descriptions. A JSON document that is not a list of records reads as
text, as does JSON that does not parse; the fields beside a document's list of
records read as a page of their own; records too sparse to be a table (a log
whose lines each have keys of their own) read as text. A missing value a
statistical file declares (an SPSS user-missing code, a Stata `.a`-`.z`) is a
blank, so no mean counts it, and a column "<name> (missing)" beside it says
which missing value each such row holds. A list column reads as JSON text, a
cell as at most 10,000 characters. Every reader spends a budget before it
unpacks anything - 20 million cells, 50 million characters, 512 MB of decoded
values, 50 MB of text or sheet XML - and a file past it is refused rather than
read in part. Its page reads as its rows, codes by
their labels, or as its description when large, as a sheet's does.

Every worksheet - of an `.xlsx`, legacy `.xls` or OpenDocument `.ods` workbook -
and every CSV or TSV file is tested for the shape of a table, without a model:

- a header row among its first ten rows - the one whose records pass with the
  most named columns, so title rows above it are passed over. A header names
  at least two columns, repeats at most a fifth of its names (repeats are
  numbered), and has no number for a name but a year; a column it leaves
  blank that the body fills is kept as "column N";
- at least 20 records, each column holding one kind of value (numbers, or
  text) in 95% of its filled cells - all columns doing so but one in ten, in a
  table of five or more;
- few cells past the header's columns (2%), and fewer than half its columns
  free text (a comment or quote column beside records is a `text` column);
- no total or subtotal row and no rows of one label in the first column over
  blocks of records, which mark a report whose rows would count twice; a chart
  beside the records does not matter.

Data files reach the built-in parser whichever OCR provider is configured
(`adapters/ocr/data_routing.py`): an OCR service would read their pixels and
lose their tables.

Cells are read as people write them: blanks include "NA", "n/a", "-" and the
like; numbers may carry a currency or percent sign and thousands separators, or
use a decimal comma; a censored measurement ("<0.05") is no value in a numeric
column; a number with a meaningful leading zero or more than 15 digits (a
postcode, an order number) keeps its text; dates - ISO, day first with points,
with slashes either way round once a column settles which, and Excel cells
formatted as dates - become ISO dates in a `date` column. A delimited file's
delimiter is the one that splits its first records into the same number of
fields most often, and quoted fields keep their line breaks. A sheet that
passes is kept as a **data table** (`data_tables`, `data_columns`,
`data_values`; `KG_DATA_TABLE`, `KG_DATA_COLUMN`, `KG_DATA_VALUE`): each column
with its role - `identifier`, `weight`, `flag` (a ticked option), `dimension` (a
category or code), `measure`, or `text` - and its profile (how many rows
answered, its range, its commonest values), and apart from it the column's
values as JSON, in segments of 50,000 rows, so no stored value grows with the
table and a question reads only the columns it uses.

A codebook anywhere in the workbook explains it: a sheet with a column whose
values are mostly the table's column names, an optional column of short
whole-number codes, and text that either changes with the code (a value's
label: 1 = Germany) or stays the same for the variable (its label and
question). It gives each variable a row, or one per code - at most 60, each
code once - and its texts are no dates, so a long table of records
("timestamp, variable, value") is never taken for one.
A column's role comes from its name and values: a survey weight is named as
one ("weight", "final_weight", "wgt") and averages about one, an identifier is
named as one or is a first column of unique values, a column named with a unit
("dose_mg") is a measure, and a whole-number column of few values a code. Columns
answering one question, or sharing a name's shortest common stem, form a group.

A data table with at least 10,000 filled cells, half of them numbers - or with
200,000 cells of any kind - is too large to read row by row: its page reads
as a description of the table (its size, columns, labels, questions and codes)
instead of its cells, and its codebook's page says it is one. Every other data
table keeps its page as it was, so a small table's rows are still read for what
they state, and is kept as data besides.

Each data table has a **semantic model** (`application/data_table_models.py`).
Rules give it what its columns settle: a date column, or a dimension named as a
time or wave, as its time column; its identifiers as its keys; the unit a
column's name carries (`dose_mg`). One structured model call per table
(`graph.data_table_models`, on by default) adds the rest from the columns'
names, labels, questions and profiles - a wide table's columns listed group by
group: a description of what the table records, its grain (what one row is),
short descriptions and units of cryptic columns, a column's role moved between
category and quantity where its values show it, and up to twelve named
measures (a count, share, mean... with its columns, values and filters). Every
name it gives is checked against the table and anything that does not fit is
dropped; it never labels a code, and codebook labels always win. The call is
made where a dataset's profile is - after parsing on a local or Snowflake run,
in the document-context stage on the fleet - and travels as a trace event to
the writer, which folds it into `data_tables` (`description`, `grain`,
`time_column`, `key_columns_json`, `measures_json`, `model_source`) and
`data_columns` (`description`, `unit`) on every engine. A table whose call
fails keeps its rules' model.

On Snowflake each data table is also built as a table of rows
(`KG_DT_<id>`) and a **semantic view** (`KG_SV_<id>`) for Cortex Analyst and BI
tools (`application/snowflake_semantic_views.py`), after the graph's rows are
committed: the table is built inside Snowflake from `KG_DATA_VALUE`, with at
most 400 columns - its keys, weight and time column and the columns its named
measures use first, then categories, quantities and dates, the most answered
first (every column stays in `KG_DATA_VALUE` for Ask). The view's facts are
its number columns, its dimensions its categories (a coded column by its
codebook's labels), dates and texts, and its metrics a weighted row count and
its named measures, computed as Ask computes them - a share over the rows that
answered or, for a ticked option, over every row, weighted by the table's
weight column. A table whose build fails is logged and leaves the graph as
written; a table its file no longer has is dropped with its view, and deleting
a graph drops them all.

A data table is **linked** to the rest of the graph when Ask loads it
(`react/src/server/ask/data-links.ts`). A raw data export and the reports
written from it rarely share a folder, but they share the distinctive words of
their names - a product, a client, a study code. The words of a document's file
name (without its extension) and of its own folder's name are compared with the
table's file's; generic words in several languages, years and short numbers do
not count, and codes of four or more digits do. A document is linked when the
words it shares weigh at least ln 5 - each weighted by the log of how many
folders there are over how many have it: one word at most a fifth of the
folders have, or two more common ones together - and the table's folder
neighbours are linked too; other data files are not. A graph entity is linked
when its name or an alias is one of the table's value labels, text values or
column labels, unless that is an answer any survey has ("Yes", "Other",
"Female") or labels three or more tables. Links name documents by the id the
graph gives them. findDataColumns names a table's linked documents and
entities; the agent's table list only counts them; an asker's document scope
leaves out the documents outside it and every entity. Reading a linked document
- read or cited, not only considered - reminds the agent, for a question about
numbers, that the figures it states can be computed from the table, to be
given beside the report's.

Ask answers from a data table with two
tools (`react/src/server/ask/data-tables.ts`): `findDataColumns` finds the
columns a question is about, and `queryDataTable` evaluates a structured query -
a count, share, mean, median, sum, minimum, maximum or distribution, over rows
that pass filters, per group, weighted by the table's weight column when it has
one; a query may instead `use` a measure the table's model names, adding its
own filters and groups. Both tools show a table's description, grain, time and
key columns and named measures, and a column's unit and inferred description. A third tool, `sqlDataTables`
(`react/src/server/ask/data-sql.ts`), runs one read-only SELECT the model
writes, for what the structured query cannot express - a ratio of columns, a
cross-tabulation of three, a join of two tables. It runs in a process of its
own (`data-sql-worker.mjs`) holding an in-memory DuckDB, created shut off from
files, the network and extensions with its configuration locked, and given none
of the console's environment. DuckDB's parser first checks that the query is
one SELECT over the data tables the question's scope allows, by the SQL names
findDataColumns gives them (a name that is no such name is refused, so no file
is read as a table), and calls no table function; then only the columns it
names are loaded, typed as the structured query reads them - a number column's
values that write no number are blank, a date is a timestamp - and the query
runs under a cap of 200 rows and 40 columns and 15 seconds. The columns are sent
a run of rows at a time, straight into DuckDB, at most 20 million values and
about 400 MB of them. DuckDB's own memory limit does not count every value a
query builds, so the console measures the process and ends it past 1.5 GB
(`FLAKEGRAPH_ASK_SQL_MEMORY_MB`), past its time, or when the question is
stopped; at most two run at once, and a query waits at most 30 seconds for one. A coded column's labels are the column "<name> (label)". The
result shows the SQL that computed it. The structured query reads the values of just the columns it uses - from the graph's
`data_values.parquet`, a row group at a time, or from `KG_DATA_VALUE` - and is
evaluated over them in memory, the same way in every runtime; a loaded graph
keeps the columns it read for the next question. Its answer states its
definition and base (n); nothing a model writes runs as SQL.

A worksheet is read row by row with each cell under its own column, an empty
cell kept as an empty field. A row copied across the sheet - its cells repeated
out to the sheet's last column - is read up to the table's last column (the
last one two rows use) plus one copy of the sequence it repeats past it; a run
past the table that says something new is kept whole.

Every relation window of the catalogue carries the kept columns in its request
(`dataset_columns`), because a window past the first holds rows without their
header; the model states each row's relations by them, quoting the row, and
every relation passes the same grounding, type, and quantity checks as any
other - table markup counts as whitespace, so a row rendered as tab-separated
cells or as a markdown table grounds alike. A catalogue whose profile kept no
relation column gets its entities only, as does every catalogue with
`graph.catalogue_relations` off (on by default). A local run hands the columns
from the profile to the relation windows in process; a fleet run writes them
into each extraction-window artifact, and the relation task passes them on.

An image keeps the picture itself as its asset. One with no text to read - or
whose parse holds only a reference to the picture - is an image document with no
pages, not a failed parse; its location page still places it. Every dataset
and image lists the related files beside it: the same folder's documents that
share an identifier (a batch or order number) in their names, or the whole
folder when it is small. An image in a folder of its own (a `Pictures`
subfolder) is related to the documents one level up.

A PDF whose text layer interleaves two columns line by line is read by the
fallback OCR provider's secondary parser, which reads the page layout
(`ocr.fallback_max_interleaved_column_page_ratio`). So is one whose text layer
has lost the spaces between words on many of its pages
(`ocr.fallback_max_unspaced_page_ratio`): grounding never finds a short name
inside a longer word, so such a page loses its entities and relations. A page
with enough text to measure counts as unspaced when a fifth of its letters sit
in letter runs of 30 or more. Runs end at digits, hyphens, brackets and other
punctuation, so systematic chemical names, URLs, identifiers and encoded data
seldom form runs that long; the compound words and long names that do are a
small share of a page. All-capital runs and runs over a nucleotide-sized
alphabet are not prose and are not counted. When the secondary parser
refuses or fails on a file the primary did read, the primary's text is kept and
the document's OCR provenance records `secondary_error`; only a file neither
parser reads is a failed document.

Extraction deliberately stops at observations. Mentions such as “BERT,” “the
BERT model,” and a longer formal name remain distinct until the complete corpus
is available for resolution. A name ending in a parenthesized abbreviation -
“Sodium lauryl sulphate (SLS)” - is recorded as the name with the abbreviation
as an alias; a mark such as (TM) or a grade such as (PEG 400) stays in the name.
Within one chunk a name names one thing: when a response types the same name
twice there, the first type stands.

## Tables, Charts, Notes, And Pictures

A table or chart keeps its structure as well as its text. The parser puts each
one on a layout block with its rows (`metadata.table`: caption, header rows,
cells) or its plotted data (`metadata.chart`: type, title, axis titles,
categories, series), and writes the same content into the page text in one
rendering for every format: a table as a markdown table under its caption, a
chart as a line naming it and its data as a table of categories against
series. A slide's labels laid over its structures are read into them: text
over a table's empty cell fills it, an arrow beside a value joins the value's
cell, and the narrow empty columns that space a slide table's values are
dropped. Over a chart of bars whose plot the chart places by hand, a short run
of letters, arrows or asterisks laid on a bar (significance letters) is written
beside that category's value, and a short label just above the plot names a
series that has no name of its own. A scatter or bubble chart shows its x values
in their own number format, and when it colours points of one series apart, each
point's colour, and the group a same-coloured legend series names. A chart
without names of its own takes them from the text boxes around it: categories
from a row of labels under the plot, or a column left of lying bars, when each
stands at one category's place; months an axis leaves out for room are filled
in; the points of a scatter over an axis of months are named by month. Series
are named by the legend's squares or dots in their colour, or by as many names
at the ends of the lines. Labels that do not fit name nothing. Chunking, extraction, evidence and search read that text as they read
any other; the blocks are stored with the graph (`blocks`), so a table's rows
stay queryable as data. A chunk boundary never falls inside a row, and a chunk
that starts below a table's header carries the table's caption and column
labels in its section path, which the extraction model reads as context and no
quote can cite.

With `ocr.read_figures`, on by default, the pictures a document holds are read after
parsing by the graph's model (or `ocr.figure_model`), which must read images:
what a chart in a picture plots, the text of a screenshot, what a diagram
shows. Pictures are chosen first. One in a format nothing here turns into one an image model decodes (SVG and
the Windows metafiles EMF and WMF on a worker without LibreOffice, which draws
them), an SVG that refers to anything outside itself, one smaller than `ocr.figure_min_side_px` or
`ocr.figure_min_bytes`, one larger than `ocr.figure_max_bytes`, one on
`ocr.figure_repeat_limit` or more pages of the document (its template: a logo,
a footer band) unless it is at least `ocr.figure_repeat_min_pixels` large, and a repeat of bytes already chosen are skipped, and at most
`ocr.figure_max_per_document` are read. Each is scaled to
`ocr.figure_max_side_px` on its longest side and sent once; a reading is cached
by the picture's bytes, so a logo in every file is read once. A document's pictures are read `ocr.figure_parallelism` at a time, and a call that has not answered within `ocr.figure_timeout_seconds` is given up. Pictures whose call failed are sent once more after the document's others; neither the parallelism nor the timeout changes which workers may claim a run. What a picture
shows is appended to its page: a `Figure (<kind>):` line with its description
and legible text, and any chart or table in it as chart and table blocks
marked `source: vision`. A chart read from a picture says that its values were
estimated from an image. A picture that heads a column or row of a slide's
table - a flag, a logo - is read whatever its size, and what it stands for is
written into its cell; a group of pictures in one cell, such as two flags over
a column that totals both countries, is named there whole, joined by "+". So is
a logo set just above a chart of bars whose one series has no name of its own
(Office's "Series 1"): it names the series. A picture on or beside a scatter or
bubble chart that colours its points apart is read whatever its size too,
since it may be the legend that names the colours. A decoration adds nothing. The document's OCR
metadata records how many pictures were read, cached, failed, and skipped and
why, and so does its `ocr` event in the run's trace. A picture that cannot be read never fails its document. When the fallback parser takes a document's text from its secondary parser, the primary's pictures are kept for reading, as long as both paged the document alike.

With `ocr.read_pages`, on by default, each page of a slide deck or PDF is then also read as
a picture, for what its text does not say: which column a value stands under,
which group a colour is, which row of a plan an activity stands in, which
country a flag says the page is about. A date is kept only where the page
prints it: one told by nothing but a marker's place under a row of months is
read wrong too often. The long form of an abbreviation, too, is kept only where
the document gives it. LibreOffice turns a deck into a PDF, hidden slides
included and films left out, and PDFium draws each page
`ocr.page_max_side_px` long on its longest side when its turn comes. The page
goes to the graph's model (or `ocr.page_model`), which must read images, with
its text and where each line of it stands, the data of its charts, the part of
the document it is in and the headings of the pages before. A reading that
repeats itself or is cut off at `ocr.page_max_output_tokens` is asked for
again, twice at most. At most `ocr.page_max_per_document` pages are read,
`ocr.page_parallelism` at a time; a call is given up after
`ocr.page_timeout_seconds`, and failed pages are sent once more after the
others. As with pictures, neither the parallelism nor the timeout changes which
workers may claim a run, and a reading is cached by the page's picture and all
that was sent with it.

Of a reading only what adds to the page is kept. A line whose words nearly all
stand in one line of the page is left out. One that restates a chart or table
the parser read from the file is left out when the table names its values too,
and gets the file's values under the reading's name when the chart leaves them
unnamed and the reading miscounts them. A line that dates what the parser dated
from a calendar's columns is left out, and a country that a document in
English never mentions is not taken from a flag. What is kept is appended to the page as one
`page_reading` block marked `source: vision`, one sentence per line under "As
the page shows it (read from its picture):", and no chunk boundary cuts a
sentence. What the page is about, when neither its text nor the file's name
says so, becomes the last of the page's sections, which every chunk of the page
carries in its section path. In a document whose file marks no parts,
such as a deck saved as a PDF, the reading also says which pages are dividers:
the pages after one carry its title as a section, up to the next divider or to
where the pages before it go on, seen in a line of their template.

A document's pages are read only when as many were drawn as were parsed.
Otherwise, or when the worker has no LibreOffice for a deck or the model takes
no images, the document stays as parsed, and its OCR metadata and `ocr` event
say why; they also count the pages read, cached, failed and unusable, and the
lines kept, corrected and left out.

A server may not say that its model takes no images. Once it has refused three of
a document's pictures or pages and read none, the rest are not sent.

## Document Cards

Every document gets a catalogue card, written once from its text in the
document-context stage (`graph.document_cards`, on by default): its title,
what kind of document it is, what or whom it is about, the period, places and
organizations it covers, its topics, how its information was produced, and up
to twelve key findings that keep the document's numbers. A document that fits
`graph.document_card_characters` is read whole; a longer one by every page's
opening, so its later sections still reach the card. The card becomes the
document's `summary`, one labelled line per field. Its typed fields - the
document's date and where it comes from (stated in the document, taken from its
file name, or from a wave or period label), each organization with the part it
plays (only an organization the document credits as its maker is its author),
the groups its work sampled with their counts - are kept as a record (`documents.card`,
`KG_DOCUMENT.CARD`), so questions about the documents themselves can be answered
by filtering and counting. A dataset keeps the summary
its profile wrote, and a card that cannot be written leaves the document
without one.

## Corpus Finalization

Finalization turns mergeable observations into a graph:

1. Filter malformed, low-confidence, ungrounded, and ontology-invalid records.
2. Generate bounded identity candidates using aliases, normalized lexical
   forms, and semantic embeddings.
3. Auto-merge only high-confidence candidates and use optional LLM adjudication
   for ambiguous pairs.
4. Compute identity components and choose stable canonical names, types, IDs,
   aliases, and descriptions. A bare short acronym is kept apart from a
   mention that spells it out, so two components can choose one name and type;
   the better-attested takes the plain ID and each other one an ID of its own.
5. Map relation endpoints to canonical node IDs, remove disallowed self-loops,
   aggregate repeated triples, and preserve every supporting evidence record.
   An edge's `assertion` is `claimed` only when every assertion of it is, and an
   edge observation's only when every assertion of the edge in its chunk is.
   With `graph.relation_type_resolution`, held relations are admitted here:
   each endpoint may stay on the node its own mention resolved to or move to a
   node of the same canonical name and another type that mentions from at
   least `graph.relation_type_resolution_min_documents` (default 2) distinct
   documents attest; at least one endpoint must move, and the relation's own
   type rules or an ontology rewrite must keep the resulting pair (the
   fallback relation never does). Among the pairs kept, the fewest moves win,
   then the best-attested nodes. An admitted relation is an ordinary edge
   observation whose evidence `method` is `type_resolved`, so it can be judged
   apart. Its rejected record is taken back - `rejected_records` lists what
   stayed rejected - and the run metrics' `type_resolution` block counts
   `held_relations` and `type_resolved_relations`; the difference stayed
   rejected.
6. Optionally remove isolated entities, then calculate node degree and graph
   structure.
7. Merge source-specific descriptions and generate embeddings for retrieval.
8. Detect communities from canonical relations plus a bounded, linear-size
   co-mention topology, describe each from its members and links, and embed the
   descriptions. `graph.community_reports` (off by default) has a model write a
   grounded report of each community instead.
9. Run evidence, endpoint, ontology, uniqueness, and structural quality checks.
10. Publish a complete graph version atomically, so readers never observe a
    partially finalized graph.

Local execution performs this contract in one process. Kubernetes stores
immutable stage shards in S3-compatible storage and uses Spark for partitioned
finalization. Snowflake execution can select Cortex OCR, LLM, and embedding
adapters and publish through direct or staged Snowflake writers.

Adjudication, description merges and community reports send the model
batches of records - 40 candidate pairs, 16 descriptions or 4 communities to a
request - and embeddings go to their provider in batches too.
`graph.finalization_provider_concurrency` bounds how many of those requests
finalization has in flight. The local engine runs that many at once. Spark
divides it among its execution slots (executor instances times cores, rounded
down, at least one each), and every task keeps its share in flight on its own
threads. Either way results are put back in the order the batches were cut, so
concurrency changes how long a phase takes and never what a batch returns. On
Spark, a batch is cut from the sorted rows of one partition; the partition
count, which follows row count, executor slots and threads per task, therefore
decides which records share a request.

A batch whose reply is refused or stops at the output limit is asked for again
one record at a time, because the same request would stop in the same place. A
description that still gets no answer stays as observed. A community that still
gets no report keeps a structural one, whose rating explanation says why.

## Replaceable Providers

The algorithm depends on ports rather than vendor SDKs. File sources, OCR, LLM,
embedding, cache, and writer adapters are selected independently in YAML. A
local run can therefore use MinerU with vLLM and write local artifacts, while a
different deployment uses Snowflake stages, Cortex, and `KG_*` tables without
forking the processing rules.

The implementation boundaries and provider extension contract are documented
in [Architecture](architecture.md). Fleet scheduling, leases, autoscaling, and
Spark execution are documented in [Kubernetes fleet deployment](kubernetes-fleet.md).
