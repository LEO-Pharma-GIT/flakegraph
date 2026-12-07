// @vitest-environment jsdom
import { act } from "react";
import { createRoot } from "react-dom/client";
import { describe, expect, it, vi } from "vitest";

// The palette's body arrives only when the test lets it, as a slow chunk would.
const chunk = vi.hoisted(() => {
  let release: () => void = () => {};
  const arrived = new Promise<void>((resolve) => {
    release = resolve;
  });
  return { arrived, release: () => release() };
});
vi.mock("@/components/console/command-palette", async () => {
  await chunk.arrived;
  return {
    CommandPalette: ({ open }: { open: boolean }) => <p data-testid="palette">{open ? "open" : "closed"}</p>,
  };
});

const { CommandPaletteLauncher, isPaletteShortcut } = await import("./command-palette-launcher");

const noop = () => undefined;

describe("the command palette launcher", () => {
  it("knows the shortcut", () => {
    expect(isPaletteShortcut({ metaKey: true, ctrlKey: false, key: "k" })).toBe(true);
    expect(isPaletteShortcut({ metaKey: false, ctrlKey: true, key: "K" })).toBe(true);
    expect(isPaletteShortcut({ metaKey: false, ctrlKey: false, key: "k" })).toBe(false);
  });

  it("keeps a Cmd-K pressed before the palette has loaded, and opens it when it arrives", async () => {
    (globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
    const container = document.createElement("div");
    const root = createRoot(container);
    await act(async () =>
      root.render(
        <CommandPaletteLauncher onSelectRun={noop} onNewGraph={noop} onFleet={noop} onStaff={noop} onKeys={noop} />,
      ),
    );
    expect(container.textContent).toBe("");

    await act(async () => {
      window.dispatchEvent(new KeyboardEvent("keydown", { key: "k", metaKey: true }));
    });
    expect(container.textContent).toBe("");

    await act(async () => {
      chunk.release();
      await chunk.arrived;
      await new Promise((resolve) => setTimeout(resolve, 0));
    });
    expect(container.querySelector('[data-testid="palette"]')?.textContent).toBe("open");
    await act(async () => root.unmount());
  });
});
