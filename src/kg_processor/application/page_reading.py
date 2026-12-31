# SPDX-License-Identifier: Apache-2.0
"""Read each page of a deck or PDF as a picture, for what its text does not say.

A parser keeps a page's words and loses what belongs to what: which column a
value stands under, which date a marker on a timeline stands at, which country
a flag says the page is about, which series a colour is. After parsing, each
page is drawn and sent to the graph's model with the page's text, where each
line of it stands, and the data of its charts. The model writes what belongs
together as plain sentences.

What adds to the page (see ``page_lines``) is appended to it as one block, so
that chunking, extraction, evidence and search treat it as text with a source,
marked as read from a picture. What the page is about, where only a flag or an
earlier heading says so, becomes a part the page stands in, which every passage
of the page carries; so does the title of the divider page before it, in a
document whose file does not mark its parts.
"""

from __future__ import annotations

import base64
import json
import logging
import re
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal
from urllib.parse import unquote

from pydantic import BaseModel, Field, ValidationError

from kg_processor.application.ordered_map import ordered_map
from kg_processor.application.page_lines import (
    PAGE_LINES_REVISION,
    KeptReading,
    keep_what_adds,
)
from kg_processor.application.picture_calls import PictureRejections
from kg_processor.application.prompt_registry import get_prompt_template
from kg_processor.domain.documents import LayoutBlock, ParsedDocument, ParsedPage
from kg_processor.domain.ids import sha256_hex, stable_id
from kg_processor.ports.llm import (
    ImageInput,
    StructuredCompletionProvider,
    StructuredCompletionRequest,
    TruncatedChatResponseError,
)
from kg_processor.ports.ocr import PageLine, PagePicture, RenderedPages

logger = logging.getLogger(__name__)

PAGE_READING_TASK = "page_reading"
PAGE_READING_HEADING = "As the page shows it (read from its picture):"

# Bounds on what is sent beside the picture, and on what one reading may hold.
_MAX_TEXT_CHARACTERS = 14_000
_MAX_CHART_CHARACTERS = 5_000
_MAX_HEADINGS = 10
_MAX_HEADING_CHARACTERS = 120
_MAX_LINES = 150
_MAX_LINE_CHARACTERS = 1200
_MAX_SUBJECT_CHARACTERS = 300
# A shorter line is a stray word rather than a sentence.
_MIN_LINE_CHARACTERS = 9

# A reading that runs in circles or past its budget is asked for again, less
# strictly bound to the likeliest next word, which is what led it there.
_TEMPERATURES = (0.0, 0.3, 0.6)
_REPEATING_CHARACTERS = 400
_REPEATING_SHARE = 0.12
# A whole sentence still in the quotation marks of the reply's list. One that opens and
# closes with a quoted word of its own has marks inside and no comma after them.
_QUOTED_ITEM_RE = re.compile(r'^\s*"(?:([^"]*)"|(.*)",)\s*$')
_NO_STATEMENT_RE = re.compile(
    r"[\W_]*(?:subject|shown_by|opens_part|lines)\W*:|not shown\W*$"
    r"|(?:the|this) (?:page|slide)(?:'s)?(?: title| heading)? is (?:about|titled|headed)\b",
    re.I,
)
_NO_LETTER_RE = re.compile(r"[\d\W_]+")
# A line on this many pages, and on this share of them, is the template's.
_REPEATED_PAGES = 3
_REPEATED_SHARE = 0.15
# A shorter line, such as "Key findings", heads pages of any part.
_TEMPLATE_WORDS = 4
# A title that ends so goes on in the line below it.
_OPEN_ENDS = (":", "|", "-", "\N{EN DASH}")
# A page with more words than this has something to say of its own.
_MAX_DIVIDER_WORDS = 25
_LIST_MARK_RE = re.compile(r"^\s*(?:[-*•#]+|\d+[.)])\s+")

Outcome = Literal["read", "cached", "failed", "unusable", "rejected"]


@dataclass(frozen=True)
class PagePolicy:
    """With what model and budget pages are read."""

    model: str
    timeout_seconds: int
    max_output_tokens: int
    max_per_document: int
    max_side_px: int
    seed: int
    parallelism: int = 1

    def fingerprint(self) -> dict[str, object]:
        """What decides a page's reading and what is kept of it, for cache keys."""

        return {
            "model": self.model,
            "prompt": get_prompt_template(PAGE_READING_TASK).checksum,
            "contract": stable_id(
                "page_contract", json.dumps(page_reading_schema(), sort_keys=True), length=16
            ),
            "max_side_px": self.max_side_px,
            "max_output_tokens": self.max_output_tokens,
            "max_per_document": self.max_per_document,
            "lines": PAGE_LINES_REVISION,
        }


class PageReading(BaseModel):
    """What the model read on one page."""

    subject: str = ""
    # What on the page, or before it, shows the subject: asked for so that the
    # model looks for it rather than guesses, and kept with the reading only.
    shown_by: str = ""
    # The title of the part that a divider page opens; empty on any other page.
    opens_part: str = ""
    lines: list[str] = Field(default_factory=list)


ReadingCache = Callable[[str], Mapping[str, Any] | None]
ReadingStore = Callable[[str, Mapping[str, Any]], None]


@dataclass
class PageReport:
    """What a document's page reading did, for its trace."""

    pages: int = 0
    outcomes: Counter[str] = field(default_factory=Counter)
    skipped: Counter[str] = field(default_factory=Counter)
    subjects: int = 0
    parts: int = 0
    lines: int = 0
    corrected: int = 0
    left_out: Counter[str] = field(default_factory=Counter)

    def as_metadata(self) -> dict[str, object]:
        """The report as plain JSON for provider metadata and traces."""

        return {
            "pages": self.pages,
            "read": self.outcomes["read"],
            "cached": self.outcomes["cached"],
            "failed": self.outcomes["failed"],
            "unusable": self.outcomes["unusable"],
            "rejected": self.outcomes["rejected"],
            "skipped": dict(sorted(self.skipped.items())),
            "subjects": self.subjects,
            "parts": self.parts,
            "lines": self.lines,
            "corrected": self.corrected,
            "left_out": dict(sorted(self.left_out.items())),
        }


def read_pages(  # noqa: PLR0913 - one document's reading context.
    document: ParsedDocument,
    *,
    llm: StructuredCompletionProvider,
    policy: PagePolicy,
    rendered: RenderedPages,
    cached_reading: ReadingCache | None = None,
    store_reading: ReadingStore | None = None,
) -> tuple[ParsedDocument, PageReport]:
    """Read a document's pages and write what that adds onto them.

    ``rendered`` has the document's pages one for one. A reading is appended to
    the end of its page, so the offsets of everything the parser wrote stay
    where they were. A page that fails is tried once more after the others, when
    a burst of load may have passed; one that fails again is counted and left as
    parsed. It never fails the document.
    """

    pages = document.pages[: policy.max_per_document]
    report = PageReport(pages=len(document.pages))
    if len(pages) < len(document.pages):
        report.skipped["over_limit"] = len(document.pages) - len(pages)

    rejections = PictureRejections()
    repeated = _repeated_lines(document)

    def read_one(_index: int, position: int) -> tuple[PageReading | None, Outcome]:
        picture = rendered.page(position + 1)
        request = _reading_request(document, position, picture, policy, repeated)
        digest = sha256_hex(f"{sha256_hex(picture.data)}:{request.user}")
        cached = cached_reading(digest) if cached_reading is not None else None
        if cached is not None:
            try:
                return PageReading.model_validate(cached), "cached"
            except ValidationError:
                pass
        if rejections.given_up:
            return None, "rejected"
        with rejections.watch():
            reading = _usable_reading(llm, request)
        if reading is None:
            return None, "unusable"
        if store_reading is not None:
            store_reading(digest, reading.model_dump(mode="json"))
        return reading, "read"

    def contain(_index: int, position: int, exc: Exception) -> tuple[PageReading | None, Outcome]:
        logger.warning(
            "could not read page %d of %s (%s: %s)",
            pages[position].page_number,
            document.source_uri,
            type(exc).__name__,
            str(exc)[:200],
        )
        return None, "failed"

    def read_all(positions: list[int]) -> list[tuple[PageReading | None, Outcome]]:
        return ordered_map(
            positions, read_one, parallelism=max(1, policy.parallelism), contain=contain
        )

    outcomes = read_all(list(range(len(pages))))
    failed = [index for index, (_reading, outcome) in enumerate(outcomes) if outcome == "failed"]
    for index, outcome_again in zip(failed, read_all(failed), strict=True):
        outcomes[index] = outcome_again

    name = _file_name(document)
    document_text = "\n".join(
        [unquote(document.source_uri), *(page.markdown or page.raw_text for page in document.pages)]
    )
    updated = list(document.pages)
    parts = _parts_opened(document, [reading for reading, _outcome in outcomes], repeated)
    report.parts = len({tuple(part) for part in parts.values()})
    for index, part in parts.items():
        updated[index] = updated[index].model_copy(update={"sections": part})
    for index, (reading, outcome) in enumerate(outcomes):
        report.outcomes[outcome] += 1
        if reading is None:
            continue
        kept = keep_what_adds(
            reading.subject,
            _clean_lines(reading.lines),
            updated[index],
            document_text=document_text,
            file_name=name,
        )
        report.subjects += kept.subject is not None
        report.lines += len(kept.lines)
        report.corrected += kept.corrected
        report.left_out.update(kept.left_out)
        updated[index] = _with_reading(updated[index], kept, document.file_id)
    metadata = {**document.provider_metadata, PAGE_READING_TASK: report.as_metadata()}
    return document.model_copy(update={"pages": updated, "provider_metadata": metadata}), report


def _parts_opened(
    document: ParsedDocument, readings: list[PageReading | None], repeated: frozenset[str]
) -> dict[int, list[str]]:
    """The part each page stands in, by its place, as the dividers before it name it.

    Only for a document whose file does not say: a deck saved as a PDF keeps its
    dividers and loses what marks them as such. A divider holds few words, its
    title among them; a page the model takes for one that says more is none.

    A part ends at the next divider, or where the pages before it go on: a deck
    may take in a few pages of another and then return to its own, which shows
    in a line of its template that those pages do not carry. A divider right after
    another opens a part of that one's.
    """

    if any(page.sections for page in document.pages):
        return {}
    template = [
        {bare for line in _lines(page) if (bare := _bare(line)) in repeated}
        for page in document.pages
    ]
    parts: dict[int, list[str]] = {}
    opened: list[str] = []
    since = 0
    for index, reading in enumerate(readings):
        if opened and _resumes(template, since, index):
            opened = []
        page = document.pages[index]
        # The first page is the document's own title, which its name already gives.
        title = _divider_title(page, reading, repeated) if index else ""
        if title:
            opened = [*(opened[-1:] if since == index - 1 else []), title]
            since = index
        elif opened:
            parts[index] = opened
    return parts


def _divider_title(page: ParsedPage, reading: PageReading | None, repeated: frozenset[str]) -> str:
    """The title a page is a divider with, as far as the page bears the reading out."""

    title = " ".join(reading.opens_part.split()).strip(" .") if reading is not None else ""
    own = " ".join(" ".join(_own_lines(page, repeated)).split())
    printed = "".join((page.markdown or page.raw_text).casefold().split())
    if (
        not title
        or len(own.split()) > _MAX_DIVIDER_WORDS
        or "".join(title.casefold().split()) not in printed
    ):
        return ""
    if title.endswith(_OPEN_ENDS):
        # "Site visits:" stands above the name of the site.
        title = f"{title} {own.partition(title)[2].strip()}".strip()
    return title.rstrip("".join((" ", *_OPEN_ENDS)))


def _resumes(template: list[set[str]], since: int, index: int) -> bool:
    """Whether a page takes up a template's line left off where the part ``since`` opened."""

    within = set[str]().union(*template[since:index])
    before = set[str]().union(*template[:since])
    return any(len(line.split()) >= _TEMPLATE_WORDS for line in (template[index] & before) - within)


def _repeated_lines(document: ParsedDocument) -> frozenset[str]:
    """The lines that stand on several pages, numbers aside: a template's, not a page's own."""

    counts = Counter(
        line for page in document.pages for line in {_bare(line) for line in _lines(page)} if line
    )
    least = max(_REPEATED_PAGES, len(document.pages) * _REPEATED_SHARE)
    return frozenset(line for line, count in counts.items() if count >= least)


def _bare(line: str) -> str:
    return " ".join(_NO_LETTER_RE.sub(" ", line).casefold().split())


def _lines(page: ParsedPage) -> list[str]:
    return [line.strip("# \t") for line in (page.markdown or page.raw_text).splitlines()]


def _own_lines(page: ParsedPage, repeated: frozenset[str]) -> list[str]:
    """A page's lines with words of their own, without those its template repeats."""

    return [line for line in _lines(page) if (bare := _bare(line)) and bare not in repeated]


def _usable_reading(
    llm: StructuredCompletionProvider, request: StructuredCompletionRequest
) -> PageReading | None:
    """Ask for a reading until one neither repeats itself nor is cut off."""

    for temperature in _TEMPERATURES:
        try:
            result = llm.complete_structured(
                request.model_copy(update={"temperature": temperature})
            )
        except TruncatedChatResponseError:
            continue
        reading = PageReading.model_validate(result.payload)
        if not _repeats_itself(reading):
            return reading
    return None


def _repeats_itself(reading: PageReading) -> bool:
    text = " ".join(reading.lines)
    words = text.split()
    return len(text) > _REPEATING_CHARACTERS and len(set(words)) < _REPEATING_SHARE * len(words)


def _clean_lines(lines: list[str]) -> list[str]:
    """Each sentence on one line of its own, without a list's marks.

    A piece of the reply's own format, and a line that only says what the page
    is about, which the subject does, are no statements of the page.
    """

    cleaned = (
        " ".join(_LIST_MARK_RE.sub("", _QUOTED_ITEM_RE.sub(r"\1\2", line)).split())
        for line in lines
    )
    return [
        line
        for line in cleaned
        if len(line) >= _MIN_LINE_CHARACTERS and not _NO_STATEMENT_RE.match(line)
    ]


def _with_reading(page: ParsedPage, kept: KeptReading, file_id: str) -> ParsedPage:
    """Append what is kept of a page's reading to it, as one block."""

    if kept.subject is not None:
        page = page.model_copy(update={"sections": [*page.sections, kept.subject]})
    if not kept.lines:
        return page
    text = "\n".join([PAGE_READING_HEADING, *kept.lines])
    # A page without markdown is read by its raw text, which then opens both.
    before = page.markdown or page.raw_text
    separator = "\n\n" if before.strip() else ""
    start = len(before) + len(separator)
    block = LayoutBlock(
        id=stable_id("block", file_id, page.page_number, PAGE_READING_TASK, start),
        page_number=page.page_number,
        kind=PAGE_READING_TASK,
        text=text,
        metadata={"source": "vision", "start_offset": start, "end_offset": start + len(text)},
    )
    raw_separator = "\n\n" if page.raw_text.strip() else ""
    return page.model_copy(
        update={
            "markdown": f"{before}{separator}{text}",
            "raw_text": f"{page.raw_text}{raw_separator}{text}",
            "blocks": [*page.blocks, block],
        }
    )


def _reading_request(
    document: ParsedDocument,
    position: int,
    picture: PagePicture,
    policy: PagePolicy,
    repeated: frozenset[str],
) -> StructuredCompletionRequest:
    template = get_prompt_template(PAGE_READING_TASK)
    return StructuredCompletionRequest(
        task_name=PAGE_READING_TASK,
        model=policy.model,
        system=template.text,
        user=_page_context(document, position, picture.lines, repeated),
        json_schema=page_reading_schema(),
        timeout_seconds=policy.timeout_seconds,
        max_tokens=policy.max_output_tokens,
        seed=policy.seed,
        images=[
            ImageInput(
                media_type=picture.media_type,
                data_base64=base64.b64encode(picture.data).decode("ascii"),
            )
        ],
        prompt_metadata={
            "prompt_name": template.name,
            "prompt_revision": template.revision,
            "prompt_sha256": template.checksum,
        },
    )


def _page_context(
    document: ParsedDocument, position: int, lines: list[PageLine], repeated: frozenset[str]
) -> str:
    """What goes with a page's picture: its text by place, its charts, and what came before."""

    page = document.pages[position]
    placed = "\n".join(
        f"[{line.left}-{line.right}, {line.top}-{line.bottom}] {line.text}" for line in lines
    )
    # A scan has no text of its own to place; what the parser read of it goes along.
    text = placed or page.markdown or page.raw_text
    parts = [
        f"Document: {_file_name(document)}, page {page.page_number}",
        f"Text with places:\n{text[:_MAX_TEXT_CHARACTERS]}",
    ]
    charts = "\n\n".join(
        block.text
        for block in page.blocks
        if block.kind == "chart" and block.metadata.get("source") != "vision"
    )
    if charts:
        parts.append(f"Chart data:\n{charts[:_MAX_CHART_CHARACTERS]}")
    if page.sections:
        parts.append(f"Part of the document: {' > '.join(page.sections)}")
    headings = [
        f"page {earlier.page_number}: {heading}"
        for earlier in document.pages[max(0, position - _MAX_HEADINGS) : position]
        if (heading := _heading(earlier, repeated))
    ]
    if headings:
        parts.append("Headings of the pages before:\n" + "\n".join(headings))
    return "\n\n".join(parts)


def _heading(page: ParsedPage, repeated: frozenset[str]) -> str:
    """The first line of a page, which heads it on most slides.

    Where that line is on many pages it may be the template's, so the page's
    first line of its own goes before it; a page of few words gives them all.
    """

    first = next((line for line in _lines(page) if line), "")
    own = _own_lines(page, repeated)
    if own and _bare(first) in repeated:
        text = " ".join(own)
        first = f"{text if len(text.split()) <= _MAX_DIVIDER_WORDS else own[0]} ({first})"
    return first[:_MAX_HEADING_CHARACTERS]


def _file_name(document: ParsedDocument) -> str:
    return unquote(document.source_uri).rsplit("/", 1)[-1]


def page_reading_schema() -> dict[str, Any]:
    """The strict response contract of one page's reading."""

    return {
        "type": "object",
        "properties": {
            "subject": {"type": "string", "maxLength": _MAX_SUBJECT_CHARACTERS},
            "shown_by": {"type": "string", "maxLength": _MAX_SUBJECT_CHARACTERS},
            "opens_part": {"type": "string", "maxLength": _MAX_SUBJECT_CHARACTERS},
            "lines": {
                "type": "array",
                "maxItems": _MAX_LINES,
                "items": {"type": "string", "maxLength": _MAX_LINE_CHARACTERS},
            },
        },
        "required": ["subject", "shown_by", "opens_part", "lines"],
        "additionalProperties": False,
    }
