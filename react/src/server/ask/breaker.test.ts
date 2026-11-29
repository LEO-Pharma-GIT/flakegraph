import { describe, expect, it, vi } from "vitest";
import { Breaker } from "./breaker";

describe("breaker", () => {
  it("skips a failed service for its cool-down, then tries again", () => {
    let now = 0;
    const breaker = new Breaker("test service", 60_000, () => now);
    const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
    breaker.failed("down");
    breaker.failed("down");
    expect(breaker.allows()).toBe(false);
    // Said once when it opens, not for every call in flight that fails with it.
    expect(warn).toHaveBeenCalledTimes(1);
    now = 60_000;
    expect(breaker.allows()).toBe(true);
    breaker.failed("down again");
    breaker.succeeded();
    expect(breaker.allows()).toBe(true);
  });
});
