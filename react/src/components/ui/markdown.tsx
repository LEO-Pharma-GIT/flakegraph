import { memo, useMemo } from "react";
import ReactMarkdown, { type Components } from "react-markdown";
import remarkGfm from "remark-gfm";
import { cn } from "@/lib/utils";

const REMARK_PLUGINS = [remarkGfm];

const COMPONENTS: Components = {
  h1: ({ children }) => <h3 className="text-base font-semibold">{children}</h3>,
  h2: ({ children }) => <h3 className="text-base font-semibold">{children}</h3>,
  h3: ({ children }) => <h4 className="font-semibold">{children}</h4>,
  p: ({ children }) => <p>{children}</p>,
  ul: ({ children }) => <ul className="list-disc space-y-1 pl-5">{children}</ul>,
  ol: ({ children }) => <ol className="list-decimal space-y-1 pl-5">{children}</ol>,
  blockquote: ({ children }) => (
    <blockquote className="border-l-2 border-border pl-3 text-muted-foreground">{children}</blockquote>
  ),
  code: ({ children, className }) =>
    className ? (
      <code className="block overflow-x-auto rounded-md bg-muted p-3 font-mono text-xs">{children}</code>
    ) : (
      <code className="rounded bg-muted px-1 py-0.5 font-mono text-xs">{children}</code>
    ),
  pre: ({ children }) => <pre className="my-2">{children}</pre>,
  table: ({ children }) => (
    <div className="overflow-x-auto">
      <table className="w-full border-collapse text-sm">{children}</table>
    </div>
  ),
  th: ({ children }) => <th className="border-b border-border px-2 py-1 text-left font-medium">{children}</th>,
  td: ({ children }) => <td className="border-b border-border px-2 py-1 align-top">{children}</td>,
  a: ({ children, href }) => (
    <a href={href} target="_blank" rel="noreferrer">
      {children}
    </a>
  ),
};

/** A fence opens or closes a code block; blank lines inside one are code. */
const FENCE = /^ {0,3}(`{3,}|~{3,})/;
/**
 * A line that carries on the block above it across a blank line: an
 * indented continuation, a list item (a loose list stays one list), a
 * table row or a quote.
 */
const CONTINUES = /^(\s|[-*+|>]|\d+[.)]\s)/;
/** A link reference or footnote definition serves the whole text, so it is parsed whole. */
const DEFINITION = /^ {0,3}\[[^\]]+\]:/m;

/**
 * The text cut at the blank lines between top-level blocks, each piece
 * markdown that renders alone exactly as it would inside the whole. While an
 * answer streams only its last piece changes, so only that one is parsed again.
 */
export function splitMarkdownBlocks(text: string): string[] {
  if (DEFINITION.test(text)) {
    return [text];
  }
  const blocks: string[] = [];
  let current: string[] = [];
  let fence: string | null = null;
  let blank = false;
  for (const line of text.split("\n")) {
    const marker = FENCE.exec(line)?.[1];
    if (fence === null && blank && current.length > 0 && line.trim() !== "" && !CONTINUES.test(line)) {
      blocks.push(current.join("\n"));
      current = [];
    }
    current.push(line);
    if (marker && (fence === null || (marker[0] === fence[0] && marker.length >= fence.length))) {
      fence = fence === null ? marker : null;
    }
    blank = fence === null && line.trim() === "";
  }
  blocks.push(current.join("\n"));
  return blocks;
}

const MarkdownBlock = memo(function MarkdownBlock({ text }: { text: string }) {
  return (
    <ReactMarkdown remarkPlugins={REMARK_PLUGINS} skipHtml components={COMPONENTS}>
      {text}
    </ReactMarkdown>
  );
});

/**
 * Model-written prose, rendered rather than shown with its markers.
 *
 * The elements are styled here instead of through a typography plugin so the
 * answer keeps the console's own type scale, and raw HTML in the source is
 * never rendered.
 */
export const Markdown = memo(function Markdown({ children, className }: { children: string; className?: string }) {
  const blocks = useMemo(() => splitMarkdownBlocks(children), [children]);
  return (
    <div className={cn("space-y-2 text-sm leading-relaxed [&_a]:underline", className)} data-slot="markdown">
      {blocks.map((block, index) => (
        <MarkdownBlock key={index} text={block} />
      ))}
    </div>
  );
});
