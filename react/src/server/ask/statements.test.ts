import { describe, expect, it } from "vitest";
import { statementsOf, withChanges } from "./statements";

const ANSWER = `**Product Alpha grew by 12% in Region North.** The gain came from new prescribers vs. Product Beta, e.g. in clinics.

## Other regions

The other regions were:

- Region South fell by 3% over the same period (p. 4).
- Region East was not measured in this survey.

## Figures

| Region | Growth |
| --- | --- |
| Region North, all clinics | 12% |
| Region South, all clinics | -3% |`;
const texts = statementsOf(ANSWER).map((statement) => statement.text);
const at = (part: string) => texts.findIndex((text) => text.includes(part));

describe("statementsOf", () => {
  it("takes sentences, list items and table rows apart, not at an abbreviation", () => {
    expect(texts).toEqual([
      "**Product Alpha grew by 12% in Region North.**",
      "The gain came from new prescribers vs. Product Beta, e.g. in clinics.",
      "Region South fell by 3% over the same period (p. 4).",
      "Region East was not measured in this survey.",
      "| Region North, all clinics | 12% |",
      "| Region South, all clinics | -3% |",
    ]);
  });

  it("knows the heading and the statement before each", () => {
    const statement = statementsOf(ANSWER)[at("Region East")]!;
    expect(statement.heading).toBe("Other regions");
    expect(statement.before).toContain("Region South fell");
  });

  it("keeps an emphasis or a bracket whole", () => {
    expect(statementsOf("**Two findings stand out here. Both are from Region North.** (See the plan. It names both of them.)")).toHaveLength(2);
  });
});

describe("withChanges", () => {
  it("changes nothing without changes", () => {
    expect(withChanges(ANSWER, statementsOf(ANSWER), new Map())).toBe(ANSWER);
  });

  it("corrects one statement and leaves every other word", () => {
    const changed = withChanges(ANSWER, statementsOf(ANSWER), new Map([[at("Region South fell"), "Region South fell by 5% over the same period (p. 4)."]]));
    expect(changed).toBe(ANSWER.replace("fell by 3%", "fell by 5%"));
  });

  it("takes a sentence out of its paragraph", () => {
    const changed = withChanges(ANSWER, statementsOf(ANSWER), new Map([[at("The gain came"), null]]));
    expect(changed.split("\n")[0]).toBe("**Product Alpha grew by 12% in Region North.**");
  });

  it("takes a heading and the line that leads into a list with the last of the list", () => {
    const changed = withChanges(ANSWER, statementsOf(ANSWER), new Map([[at("Region South fell"), null], [at("Region East"), null]]));
    expect(changed).not.toContain("Other regions");
    expect(changed).not.toContain("The other regions were:");
    expect(changed).toContain("## Figures\n\n| Region | Growth |");
  });

  it("keeps the heading and the lead of a list that keeps an item", () => {
    const changed = withChanges(ANSWER, statementsOf(ANSWER), new Map([[at("Region East"), null]]));
    expect(changed).toContain("The other regions were:\n\n- Region South fell");
  });

  it("takes a table's header with its last row", () => {
    const changed = withChanges(ANSWER, statementsOf(ANSWER), new Map([[at("Region North, all"), null], [at("Region South, all"), null]]));
    expect(changed).not.toContain("|");
    expect(changed).not.toContain("Figures");
  });
});
