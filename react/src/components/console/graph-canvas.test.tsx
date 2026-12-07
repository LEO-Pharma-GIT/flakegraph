// @vitest-environment jsdom
import { act, Profiler } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { GraphCanvas } from "@/components/console/graph-canvas";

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
