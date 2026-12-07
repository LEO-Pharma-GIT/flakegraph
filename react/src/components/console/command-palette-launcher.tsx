"use client";

import { useEffect, useState, type ComponentProps } from "react";
import dynamic from "next/dynamic";

// The palette's body (its lists and queries) loads on its own, fetched once
// the browser is idle; the shortcut, the jump event and whether it is open
// stay here, in the first load, so a Cmd-K pressed before the body arrives
// still opens it the moment it does.
const loadPalette = () => import("@/components/console/command-palette");
const CommandPalette = dynamic(() => loadPalette().then((m) => m.CommandPalette), { ssr: false });

type PaletteProps = Omit<ComponentProps<typeof CommandPalette>, "open" | "onOpenChange">;

export function isPaletteShortcut(event: Pick<KeyboardEvent, "metaKey" | "ctrlKey" | "key">): boolean {
  return (event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "k";
}

export function CommandPaletteLauncher(props: PaletteProps) {
  const [open, setOpen] = useState(false);
  // Mounted from the first open on, so closing keeps the dialog's exit.
  const [opened, setOpened] = useState(false);
  if (open && !opened) {
    setOpened(true);
  }

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (isPaletteShortcut(event)) {
        event.preventDefault();
        setOpen((current) => !current);
      }
    };
    const onJump = () => setOpen(true);
    window.addEventListener("keydown", onKey);
    window.addEventListener("flakegraph:jump", onJump);
    const preload = () => void loadPalette();
    const idle = typeof window.requestIdleCallback === "function"
      ? window.requestIdleCallback(preload, { timeout: 5000 })
      : null;
    const timer = idle === null ? setTimeout(preload, 1500) : null;
    return () => {
      window.removeEventListener("keydown", onKey);
      window.removeEventListener("flakegraph:jump", onJump);
      if (idle !== null) window.cancelIdleCallback(idle);
      if (timer !== null) clearTimeout(timer);
    };
  }, []);

  return opened ? <CommandPalette {...props} open={open} onOpenChange={setOpen} /> : null;
}
