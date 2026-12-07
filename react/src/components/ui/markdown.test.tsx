import { renderToStaticMarkup } from "react-dom/server";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { describe, expect, it } from "vitest";
import { Markdown, splitMarkdownBlocks } from "./markdown";

const answer = [
  "## Founding",
  "The **Riverside Dojo** opened in 1901; see [the notes](https://example.org/notes).",
  "",
  "It taught:",
  "",
  "- throws",
  "",
  "- pins",
  "  with a second paragraph",
  "",
  "1. first",
  "",
  "2. second",
  "",
  "| year | members |",
  "|---|---|",
  "| 1901 | 12 |",
  "",
  "| 1902 | 30 |",
  "",
  "```text",
  "a code block",
  "",
  "with a blank line inside",
  "```",
  "",
  "> a quote",
  "",
  "> that carries on",
  "",
  "    indented code",
  "",
  "Last paragraph.",
].join("\n");

/**
 * The text as one ReactMarkdown would render it, which the blocks must match.
 * The line breaks it puts between top-level elements are not content.
 */
function whole(text: string): string {
  return renderToStaticMarkup(<ReactMarkdown remarkPlugins={[remarkGfm]} skipHtml>{text}</ReactMarkdown>)
    .replace(/>\n+</g, "><")
    .trim();
}

function pieces(text: string): string {
  return splitMarkdownBlocks(text)
    .map((block) => whole(block))
    .join("");
}

describe("markdown blocks", () => {
  it("cut the text without losing any of it", () => {
    expect(splitMarkdownBlocks(answer).join("\n")).toBe(answer);
    expect(splitMarkdownBlocks(answer).length).toBeGreaterThanOrEqual(4);
  });

  it("render exactly as the whole text does, tables, lists and fences included", () => {
    expect(pieces(answer)).toBe(whole(answer));
  });

  it("render the same at every point of a stream", () => {
    for (let end = 1; end <= answer.length; end += 7) {
      const partial = answer.slice(0, end);
      expect(pieces(partial)).toBe(whole(partial));
    }
  });

  it("keep text with a reference definition whole", () => {
    const text = "See [the notes][n].\n\nMore.\n\n[n]: https://example.org/notes";
    expect(splitMarkdownBlocks(text)).toEqual([text]);
    expect(pieces(text)).toBe(whole(text));
  });

  it("render styled elements inside one wrapper", () => {
    const html = renderToStaticMarkup(<Markdown>{"# Title\n\nBody with `code`."}</Markdown>);
    expect(html).toContain('data-slot="markdown"');
    expect(html).toContain('<h3 class="text-base font-semibold">Title</h3>');
    expect(html).toContain('<code class="rounded bg-muted px-1 py-0.5 font-mono text-xs">code</code>');
  });
});
