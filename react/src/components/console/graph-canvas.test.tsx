// @vitest-environment jsdom
import { act, Profiler } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { EDGE_LANE_SPACING, edgeLanes, GraphCanvas, labelPoint, laneEnds, placeLabel, shorten, chooseNodeNames, type LabelBox, type NodeName } from "@/components/console/graph-canvas";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const nodes = [
  { id: "a", name: "Alder" },
  { id: "b", name: "Birch" },
];
const edges = [{ id: "e1", source_node_id: "a", target_node_id: "b", relation_type: "NEAR" }];
const onSelect = () => undefined;

let root: Root;
let container: HTMLDivElement;
let renders = 0;

beforeEach(async () => {
  vi.useFakeTimers();
  vi.stubGlobal(
    "ResizeObserver",
    class {
      observe() {}
      disconnect() {}
    },
  );
  // jsdom draws nothing; the camera still reaches the canvas's data-zoom.
  vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue(null);
  renders = 0;
  container = document.createElement("div");
  document.body.appendChild(container);
  root = createRoot(container);
  await act(async () =>
    root.render(
      <Profiler id="canvas" onRender={() => (renders += 1)}>
        <GraphCanvas nodes={nodes} edges={edges} selectedId={null} onSelect={onSelect} />
      </Profiler>,
    ),
  );
});

afterEach(() => {
  act(() => root.unmount());
  container.remove();
  vi.unstubAllGlobals();
  vi.useRealTimers();
});

describe("the graph canvas", () => {
  it("zooms on the next frame without rendering React", () => {
    const element = container.querySelector<HTMLCanvasElement>('[data-testid="graph-canvas"]')!;
    const before = element.dataset.zoom;
    const rendersBefore = renders;
    act(() => {
      for (let step = 0; step < 5; step += 1) {
        element.dispatchEvent(new WheelEvent("wheel", { deltaY: -100, clientX: 10, clientY: 10, cancelable: true }));
      }
    });
    expect(element.dataset.zoom).toBe(before);
    act(() => vi.advanceTimersToNextFrame());
    expect(Number(element.dataset.zoom)).toBeGreaterThan(Number(before));
    expect(renders).toBe(rendersBefore);
  });
});

describe("edge lanes", () => {
  const edge = (id: string, source: string, target: string) => ({
    id,
    source,
    target,
    relationType: id.toUpperCase(),
    weight: 1,
    description: "",
    confidence: 1,
    claimed: false,
  });
  const from = { x: 100, y: 100 };
  const to = { x: 300, y: 100 };

  it("draws a lone relation on its straight line", () => {
    const lone = [edge("near", "a", "b")];
    const lanes = edgeLanes(lone);
    expect(laneEnds(lone[0]!, lanes, from, to)).toEqual([from, to]);
  });

  it("puts relations that join the same two entities, either way round, on lanes apart", () => {
    const pair = [edge("guides", "a", "b"), edge("follows", "b", "a"), edge("elsewhere", "a", "c")];
    const lanes = edgeLanes(pair);
    expect(edgeLanes(pair)).toBe(lanes);
    const forward = laneEnds(pair[0]!, lanes, from, to);
    // The opposite relation is drawn from b to a.
    const backward = laneEnds(pair[1]!, lanes, to, from);
    expect(Math.abs(forward[0].y - backward[1].y)).toBeCloseTo(EDGE_LANE_SPACING);
    const first = labelPoint(pair[0]!, lanes, ...forward);
    const second = labelPoint(pair[1]!, lanes, ...backward);
    expect(Math.hypot(first.x - second.x, first.y - second.y)).toBeGreaterThanOrEqual(EDGE_LANE_SPACING - 0.01);
    expect(laneEnds(pair[2]!, lanes, from, to)).toEqual([from, to]);
  });
});

describe("edge label placement", () => {
  it("keeps a label where it is when nothing is there", () => {
    expect(placeLabel([], 50, 40, 30, 12)).toBe(40);
  });

  it("moves a label that would cover another one off it, below first and then above", () => {
    const placed: LabelBox[] = [];
    const first = placeLabel(placed, 100, 100, 40, 12);
    const second = placeLabel(placed, 104, 102, 80, 12);
    const third = placeLabel(placed, 100, 100, 40, 12);
    expect(first).toBe(100);
    expect(second).toBe(114);
    expect(third).toBe(88);
    const boxes = placed.map((box) => [box.top, box.bottom]);
    for (let a = 0; a < boxes.length; a += 1) {
      for (let b = a + 1; b < boxes.length; b += 1) {
        expect(boxes[a]![1] <= boxes[b]![0] || boxes[b]![1] <= boxes[a]![0]).toBe(true);
      }
    }
  });

  it("leaves labels that are apart sideways on their own line", () => {
    const placed: LabelBox[] = [];
    placeLabel(placed, 0, 100, 40, 12);
    expect(placeLabel(placed, 200, 100, 40, 12)).toBe(100);
  });
});

describe("entity names", () => {
  const name = (text: string, x: number, y: number, size = 4, wanted = false): NodeName => ({
    text,
    x,
    y,
    radius: size,
    size,
    dimmed: false,
    selected: false,
    wanted,
  });
  const measure = (text: string) => text.length * 6;

  it("gives the larger entity the room, and drops a name only when both sides are taken", () => {
    const pair = [name("Small one", 100, 100, 3), name("Large one", 102, 102, 9)];
    expect(chooseNodeNames(pair, 10, 800, measure).map((chosen) => [chosen.text, chosen.right])).toEqual([
      ["Large one", true],
      ["Small one", false],
    ]);
    const boxed = [...pair, name("Wide", 30, 100, 5)];
    expect(chooseNodeNames(boxed, 10, 800, measure).map((chosen) => chosen.text)).toEqual(["Large one", "Wide"]);
    boxed[0]!.wanted = true;
    expect(chooseNodeNames(boxed, 10, 800, measure)[0]).toMatchObject({ text: "Small one", right: true });
  });

  it("moves a name to the left of its dot when the right is taken or off the canvas", () => {
    const [left] = chooseNodeNames([name("Edge", 790, 300)], 10, 800, measure);
    expect(left).toMatchObject({ right: false, at: 790 - 4 - 5 });
    const chosen = chooseNodeNames([name("Big", 100, 100, 9), name("Neighbour", 90, 101, 3)], 10, 800, measure);
    expect(chosen.map((entry) => [entry.text, entry.right])).toEqual([
      ["Big", true],
      ["Neighbour", false],
    ]);
  });

  it("stops at the budget, wanted names aside", () => {
    const names = [name("A", 10, 300), name("B", 10, 400), name("C", 10, 500, 4, true)];
    expect(chooseNodeNames(names, 1, 800, measure).map((chosen) => chosen.text)).toEqual(["C", "A"]);
  });
});

describe("entity names at the canvas edge", () => {
  it("puts a name on the side where all of it fits", () => {
    const near = { text: "Long entity name", x: 12, y: 250, radius: 4, size: 4, dimmed: false, selected: false, wanted: false };
    expect(chooseNodeNames([near], 5, 400, (text) => text.length * 6)[0]).toMatchObject({ right: true });
    const far = { ...near, x: 390 };
    expect(chooseNodeNames([far], 5, 400, (text) => text.length * 6)[0]).toMatchObject({ right: false });
  });
});

describe("shortened names", () => {
  it("marks a cut name with an ellipsis and leaves a short one alone", () => {
    expect(shorten("Northern Lantern Makers Guild of the Coast", 32)).toBe("Northern Lantern Makers Guild o…");
    expect(shorten("Kelp", 32)).toBe("Kelp");
  });
});

describe("entity names by the zoom controls", () => {
  it("keeps a name out from under the controls in the top right corner", () => {
    const corner = { text: "Harbour", x: 340, y: 40, radius: 4, size: 4, dimmed: false, selected: false, wanted: false };
    expect(chooseNodeNames([corner], 5, 400, (text) => text.length * 6)[0]).toMatchObject({ right: false });
  });
});

describe("entity names at the top edge", () => {
  it("leaves out a name that would be cut by the top edge, unless it is wanted", () => {
    const top = { text: "Gull", x: 100, y: 3, radius: 4, size: 4, dimmed: false, selected: false, wanted: false };
    expect(chooseNodeNames([top], 5, 400, (text) => text.length * 6)).toEqual([]);
    expect(chooseNodeNames([{ ...top, wanted: true }], 5, 400, (text) => text.length * 6)).toHaveLength(1);
  });
});
