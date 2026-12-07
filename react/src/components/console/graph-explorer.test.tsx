// @vitest-environment jsdom
import { act, type ComponentProps } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { GraphDataset } from "@/server/protocol/schema";
import type { GraphHover } from "@/lib/graph-geometry";

type CanvasProps = ComponentProps<typeof import("@/components/console/graph-canvas").GraphCanvas>;
const canvas = vi.hoisted(() => ({ renders: 0, props: null as CanvasProps | null }));

vi.mock("@/components/console/graph-canvas", () => ({
  GraphCanvas: (props: CanvasProps) => {
    canvas.renders += 1;
    canvas.props = props;
    return null;
  },
}));
vi.mock("@/components/providers", () => {
  const mutation = { useMutation: () => ({ mutate: () => undefined, isPending: false }) };
  const workspaceCache = { prepareUpdate: () => undefined, apply: () => undefined };
  return {
    trpc: {
      useUtils: () => ({ workspace: { get: { invalidate: async () => undefined } } }),
      workspace: { perspective: mutation, promotePerspective: mutation },
    },
    useWorkspaceCache: () => workspaceCache,
  };
});

const { GraphExplorer } = await import("@/components/console/graph-explorer");

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const dataset = {
  graphId: "g1",
  nodes: [
    { id: "a", name: "Alder Clinic", primary_type: "SITE", description: "A clinic by the river" },
    { id: "b", name: "Birch Trial", primary_type: "STUDY" },
    { id: "c", name: "Cedar Compound", primary_type: "PRODUCT" },
  ],
  edges: [
    { id: "e1", source_node_id: "a", target_node_id: "b", relation_type: "HOSTS", confidence: 0.9 },
    { id: "e2", source_node_id: "b", target_node_id: "c", relation_type: "TESTS", confidence: 0.4 },
  ],
  communities: [],
  evidence: [],
  documents: [],
} as unknown as GraphDataset;

let root: Root;
let container: HTMLDivElement;
let focus: Array<{ nodes: readonly unknown[] }> = [];

beforeEach(async () => {
  vi.useFakeTimers();
  canvas.renders = 0;
  focus = [];
  container = document.createElement("div");
  document.body.appendChild(container);
  root = createRoot(container);
  await act(async () => root.render(<GraphExplorer dataset={dataset} onFocusChange={(next) => focus.push(next)} />));
});

afterEach(() => {
  act(() => root.unmount());
  container.remove();
  vi.useRealTimers();
});

function typeSearch(value: string) {
  const input = container.querySelector<HTMLInputElement>('input[aria-label="Search entities"]')!;
  const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")!.set!;
  act(() => {
    setter.call(input, value);
    input.dispatchEvent(new Event("input", { bubbles: true }));
  });
  return input;
}

describe("the graph explorer", () => {
  it("lays out the canvas once typing settles, but narrows the focus at once", () => {
    expect(canvas.props!.nodes).toHaveLength(3);
    const input = typeSearch("Bi");
    typeSearch("Birch");
    expect(input.value).toBe("Birch");
    expect(canvas.props!.nodes).toHaveLength(3);
    // The Data tables and Export read the focus, so they follow every keystroke.
    expect(focus.at(-1)!.nodes).toHaveLength(1);
    act(() => vi.advanceTimersByTime(250));
    expect(canvas.props!.nodes.map((node) => node.id)).toEqual(["b"]);
  });

  it("shows the hovered entity without rendering the canvas again", () => {
    const before = canvas.renders;
    const hover: GraphHover = { kind: "node", id: "a", x: 10, y: 20 };
    act(() => canvas.props!.onHover!(hover));
    const tooltip = container.querySelector('[role="tooltip"]');
    expect(tooltip?.textContent).toContain("Alder Clinic");
    expect(tooltip?.textContent).toContain("A clinic by the river");
    act(() => canvas.props!.onHover!({ kind: "edge", id: "e2", x: 10, y: 20 }));
    expect(container.querySelector('[role="tooltip"]')?.textContent).toContain("TESTS");
    act(() => canvas.props!.onHover!(null));
    expect(container.querySelector('[role="tooltip"]')).toBeNull();
    expect(canvas.renders).toBe(before);
  });

  it("drops the tooltip when the graph is redrawn under it", () => {
    act(() => canvas.props!.onHover!({ kind: "node", id: "a", x: 10, y: 20 }));
    expect(container.querySelector('[role="tooltip"]')).not.toBeNull();
    typeSearch("Birch");
    act(() => vi.advanceTimersByTime(250));
    expect(container.querySelector('[role="tooltip"]')).toBeNull();
  });

  it("selects through the canvas and names the selection from the dataset", () => {
    act(() => canvas.props!.onSelect("e1"));
    expect(container.querySelector('[data-testid="explore-selection"]')?.textContent).toContain("HOSTS");
    expect(container.querySelector('[data-testid="explore-selection"]')?.textContent).toContain("a →");
  });
});
