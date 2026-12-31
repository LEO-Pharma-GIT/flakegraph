import { describe, expect, it } from "vitest";
import type { GraphDataset } from "../protocol/schema";
import {
  absenceCheck,
  absenceClaimed,
  absencesIn,
  evidenceSeen,
  followUpNote,
  MAX_FOLLOW_UP_DOCUMENTS,
  premiseRejected,
  questionFacets,
  unreadMatches,
  wavesAndPeriods,
  type StepToolResult,
} from "./absence-check";
import { EMPTY_FILTER, type QuestionScope } from "./question-scope";

const card = (title: string, date: string, places: string, period = "") =>
  [`Title: ${title}`, "Type: Survey report (slide deck)", `Date: ${date}`, period ? `Period: ${period}` : "", `Places: ${places}`].filter(Boolean).join("\n");

const documents = [
  { id: "doc_post", filename: "Product Alpha tracker_Region North_post-launch W1.pptx", folder: "Study 7 - Product Alpha post-launch Region North", summary: card("Product Alpha 1st post-launch wave - Region North", "2031-03", "Region North", "Pre-launch: Apr-May 2030; post-launch 1: Dec 2030-Jan 2031") },
  { id: "doc_pre", filename: "Product Alpha pre-launch tracker_Region North.pptx", folder: "Study 7 - Product Alpha pre-launch Region North", summary: card("Product Alpha country report - Region North", "2030-08", "Region North") },
  { id: "doc_pre_south", filename: "Product Alpha pre-launch tracker_Region South.pptx", folder: "Study 7 - Product Alpha pre-launch Region South", summary: card("Product Alpha country report - Region South", "2030-07", "Region South") },
  { id: "doc_table", filename: "Product Alpha raw data.xlsx", folder: "Study 7 - raw data", summary: "Respondent-level data of the Product Alpha survey." },
  { id: "recall_2031", filename: "Product Beta Claims Tracker_North_report March 2031.pptx", folder: "Study 9 - Claims Tracker North", summary: card("Product Beta Claims Tracker - Region North", "2031-03", "Region North", "Fieldwork Dec 2030 to Feb 2031") },
  { id: "recall_2033", filename: "Product Beta Claims 2033_North_report.pptx", folder: "Study 9 - Claims Tracker North wave 2", summary: card("Product Beta Claims Tracker wave 2 - Region North", "2033-09", "Region North", "Fieldwork Jun to Aug 2033") },
  { id: "recall_south_2031", filename: "Product Beta Claims Tracker_South_report March 2031.pptx", folder: "Study 9 - Claims Tracker South", summary: card("Product Beta Claims Tracker - Region South", "2031-03", "Region South", "Fieldwork Dec 2030 to Feb 2031") },
  { id: "deck_east", filename: "Product Alpha post-launch tracker_Region East.pptx", folder: "Study 7 - Product Alpha post-launch Region East", summary: card("Product Alpha post-launch wave - Region East", "2031-04", "Region East") },
];
const dataset = { graphId: "g", nodes: [], edges: [], communities: [], documents, chunks: [], evidence: [] } as unknown as GraphDataset;

const scope = (places: string[] = []): QuestionScope => ({
  scope: "one_document",
  assumptions: [],
  counts: false,
  entities: [],
  aspects: [],
  phrasings: [],
  filter: { ...EMPTY_FILTER, places },
});

const searched = (documentIds: string[], input: object = { query: "claims" }): StepToolResult => ({
  toolName: "searchPassages",
  input,
  output: { passages: documentIds.map((documentId) => ({ documentId, text: "..." })) },
});
const readOneByOne = (documentIds: string[]): StepToolResult => ({
  toolName: "readEachDocument",
  input: { question: "q", documentIds },
  output: { text: "Read", documentIds, readDocumentIds: documentIds, studies: [] },
});
const columnsFound = (linkedDocumentIds: string[]): StepToolResult => ({
  toolName: "findDataColumns",
  input: { query: "claims", documentIds: ["doc_table"] },
  output: { text: "## Data table", documentIds: ["doc_table"], linkedDocumentIds },
});

const WAVES_QUESTION = "For Product Alpha in Region North, what changed in spontaneous awareness from its pre-launch survey to its post-launch wave 1?";
const PERIOD_QUESTION = "In the Region North Product Beta claims tracker run from December 2030 to February 2031, which claims did buyers remember?";

describe("the waves and periods a text names", () => {
  it("reads them alike however a question and a document's name write them", () => {
    expect(wavesAndPeriods("from its pre-launch survey to the second post-launch wave")).toEqual(
      new Set(["wave:pre-launch", "wave:post-launch", "wave:2"]),
    );
    expect(wavesAndPeriods("Product Alpha tracker_Region North_post-launch W1.pptx")).toEqual(new Set(["wave:post-launch", "wave:1"]));
    expect(wavesAndPeriods("Prelaunch wave 3, baseline")).toEqual(new Set(["wave:pre-launch", "wave:3", "wave:baseline"]));
    expect(wavesAndPeriods("run from December 2030 to February 2031, reported Q4 2031")).toEqual(
      new Set(["period:2030", "period:2031", "period:dec", "period:feb", "period:q4"]),
    );
    // A month without a year is not a period: "may" is a verb as often.
    expect(wavesAndPeriods("Respondents may say so")).toEqual(new Set());
  });
});

describe("what the steps listed, read and searched", () => {
  it("counts as read what was read one by one or searched by id, and as listed what any tool named", () => {
    const seen = evidenceSeen([
      searched(["recall_2031", "recall_2033"]),
      readOneByOne(["recall_2033"]),
      columnsFound(["doc_pre"]),
      { toolName: "readDocumentEvidence", input: { documentId: "deck_east" }, output: { citations: [] } },
      { toolName: "listDocuments", input: {}, output: { documents: [{ id: "doc_pre_south" }] } },
    ]);
    expect([...seen.read].sort()).toEqual(["deck_east", "doc_table", "recall_2033"]);
    expect([...seen.listed].sort()).toEqual(["doc_pre", "doc_pre_south", "doc_table", "recall_2031", "recall_2033"]);
    expect(seen.searchedCollection).toBe(true);
  });

  it("counts a reading that chose its own documents, and only that, as a search of the collection", () => {
    expect(evidenceSeen([searched(["doc_table"], { query: "claims", documentIds: ["doc_table"] }), readOneByOne(["doc_table"])]).searchedCollection).toBe(false);
    const chosen = { ...readOneByOne(["doc_post"]), output: { ...(readOneByOne(["doc_post"]).output as object), selection: { total: 8 } } };
    expect(evidenceSeen([chosen]).searchedCollection).toBe(true);
  });
});

describe("the listed documents nobody read that match what the question names", () => {
  it("finds the other wave's deck of the question's place among the documents of a table's study", () => {
    const seen = evidenceSeen([columnsFound(["doc_post", "doc_pre", "doc_pre_south"]), readOneByOne(["doc_post"])]);
    const matches = unreadMatches(dataset, questionFacets(WAVES_QUESTION, scope(["Region North"])), seen);
    // The read deck names the earlier wave only as the period it compares with.
    expect(matches.map((match) => match.documentId)).toEqual(["doc_pre"]);
    expect([...matches[0]!.adds]).toEqual(["wave:pre-launch"]);
  });

  it("finds the deck of the period the question pins when another wave was read", () => {
    const seen = evidenceSeen([
      { toolName: "findDocuments", input: {}, output: { text: "cards", documentIds: ["recall_2031", "recall_2033", "recall_south_2031", "doc_post"] } },
      readOneByOne(["recall_2033"]),
    ]);
    const matches = unreadMatches(dataset, questionFacets(PERIOD_QUESTION, scope(["Region North"])), seen);
    expect(matches.map((match) => match.documentId)).toEqual(["recall_2031"]);
  });

  it("finds nothing when the question names no wave, period or place, or what was read covers it", () => {
    const seen = evidenceSeen([searched(["doc_pre", "doc_post"]), readOneByOne(["doc_post"])]);
    expect(unreadMatches(dataset, questionFacets("What did growers say about Product Alpha?", scope()), seen)).toEqual([]);
    const both = evidenceSeen([searched(["doc_pre", "doc_post"]), readOneByOne(["doc_post", "doc_pre"])]);
    expect(unreadMatches(dataset, questionFacets(WAVES_QUESTION, scope(["Region North"])), both)).toEqual([]);
  });

  it("sends an answer to a few documents at most", () => {
    const many = Array.from({ length: 9 }, (_, index) => ({
      id: `wave_${index}`,
      filename: `Product Alpha pre-launch copy ${"abcdefghi"[index]}.pptx`,
      folder: "Study 7",
      summary: card("Product Alpha pre-launch", "2030-08", "Region North"),
    }));
    const copies = { ...dataset, documents: [...documents, ...many] } as unknown as GraphDataset;
    const seen = evidenceSeen([searched(many.map((row) => row.id)), readOneByOne(["doc_post"])]);
    expect(unreadMatches(copies, questionFacets(WAVES_QUESTION, scope(["Region North"])), seen)).toHaveLength(MAX_FOLLOW_UP_DOCUMENTS);
  });
});

describe("an answer that gives up", () => {
  const facets = questionFacets(WAVES_QUESTION, scope(["Region North"]));
  const about = { facets: new Set(["wave:pre-launch"]), question: facets, names: ["Product Alpha pre-launch tracker_Region North.pptx"] };

  it("is one that says what an unread document would add is not stated or available", () => {
    expect(absenceClaimed("Post-launch recall was 73%. The deck gives no pre-launch figure, so no change can be given.", about)).toBe(
      "The deck gives no pre-launch figure, so no change can be given.",
    );
    // The facet may be in the sentence before.
    expect(absenceClaimed("The pre-launch wave had 30 respondents. Its recall is not stated.", about)).toBe("Its recall is not stated.");
    // Or the answer names the unread document itself.
    expect(absenceClaimed("The study you mean is Product Alpha pre-launch tracker_Region North.pptx.\n\nIts findings are not among the passages retrieved.", about)).toBe(
      "Its findings are not among the passages retrieved.",
    );
  });

  it("is not one that answers, or that finds one detail missing that no unread document would add", () => {
    expect(absenceClaimed("Recall rose from 37% before launch to 73% after it.", about)).toBeNull();
    expect(absenceClaimed("Post-launch recall was 73%. The deck gives no significance tests.", about)).toBeNull();
  });

  it("rejects the premise when it says so, or says a place the question names is absent", () => {
    const north = questionFacets("How far had Product Alpha been adopted in Region North?", scope(["Region North"]));
    expect(premiseRejected("The premise does not hold: the survey has no Region North respondents.", north)).toBe(
      "The premise does not hold: the survey has no Region North respondents.",
    );
    expect(premiseRejected("The table has no Region North rows.", north)).toBe("The table has no Region North rows.");
    expect(premiseRejected("Adoption in Region North was 47%. The deck gives no significance tests.", north)).toBeNull();
  });
});

describe("the check an answer is held back by", () => {
  it("sends an answer that gives up on a wave to read the listed deck of that wave, once", () => {
    const results = [columnsFound(["doc_post", "doc_pre"]), readOneByOne(["doc_post"])];
    const check = absenceCheck({ dataset, question: WAVES_QUESTION, scope: scope(["Region North"]), results, made: { read: false, search: false } });
    const call = check?.check("Post-launch recall was 73%. The deck does not state the pre-launch recall figure.");
    expect(call).toEqual({
      toolName: "readEachDocument",
      input: { question: WAVES_QUESTION, documentIds: ["doc_pre"] },
      said: "The deck does not state the pre-launch recall figure.",
    });
    expect(check?.check("Recall rose from 37% to 73%.")).toBeNull();
    expect(followUpNote(call!)).toContain("The deck does not state the pre-launch recall figure.");
    // Made once: an answer written after it that still gives up on the wave is sent to search the collection, which was never searched.
    const again = absenceCheck({ dataset, question: WAVES_QUESTION, scope: scope(["Region North"]), results, made: { read: true, search: false } });
    expect(again?.check("The deck does not state the pre-launch recall figure.")?.toolName).toBe("searchPassages");
    expect(absenceCheck({ dataset, question: WAVES_QUESTION, scope: scope(["Region North"]), results, made: { read: true, search: true } })).toBeNull();
  });

  it("sends a premise rejected from documents searched by name to search the collection, once", () => {
    const question = "How far had Product Alpha been taken up in Region North by post-launch wave 1?";
    const results = [searched(["doc_table"], { query: "adoption", documentIds: ["doc_table"] }), readOneByOne(["doc_table"])];
    const check = absenceCheck({ dataset, question, scope: scope(["Region North"]), results, made: { read: false, search: false } });
    expect(check?.check("The premise does not hold: the survey has no Region North respondents.")).toEqual({
      toolName: "searchPassages",
      input: { query: question },
      said: "The premise does not hold: the survey has no Region North respondents.",
    });
    expect(absenceCheck({ dataset, question, scope: scope(["Region North"]), results, made: { read: false, search: true } })).toBeNull();
    // Once the collection was searched, the rejection stands as written.
    const wide = [...results, searched(["doc_post"])];
    expect(absenceCheck({ dataset, question, scope: scope(["Region North"]), results: wide, made: { read: false, search: false } })?.check("The premise does not hold.") ?? null).toBeNull();
  });
});

describe("what an answer says is missing, as words to search for", () => {
  it("keeps what each sentence is about and drops the words that deny", () => {
    const answer = [
      "**Short answer:** No document states an exact approval date for Product Alpha in Region North. The first launch was in Region South.",
      "- The total by the end of July is not given in the documents read.",
      "- No data.",
    ].join("\n");
    const found = absencesIn(answer);
    expect(found.map((one) => one.said)).toEqual([
      "Short answer: No document states an exact approval date for Product Alpha in Region North.",
      "The total by the end of July is not given in the documents read.",
    ]);
    expect(found[0]!.query).toContain("exact approval date for Product Alpha in Region North");
    expect(found[0]!.query).not.toMatch(/no document/i);
    expect(found[1]!.query).not.toMatch(/not given/i);
  });

  it("keeps the denial of a long sentence, however late it comes", () => {
    const long = `The tracker lists ${"Region North and Region South, ".repeat(14)}while the approval date for Product Alpha is not stated in it.`;
    const [found] = absencesIn(long);
    expect(found!.said).toContain("the approval date for Product Alpha is not stated in it.");
    expect(found!.said.length).toBeLessThanOrEqual(303);
  });

  it("finds none in an answer that states what it was asked", () => {
    expect(absencesIn("Product Alpha was approved on 4 May 2031. Awareness rose from 12% to 18%.")).toEqual([]);
  });
});
