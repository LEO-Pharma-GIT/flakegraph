/**
 * A service that just failed is not called again for a while.
 *
 * Ask waits minutes for an embedding or a rerank, because a busy server is
 * worth waiting for. A server that is down is not: every passage search would
 * wait out the same timeout, and a question runs hundreds of them. After a
 * failure the breaker is open for its cool-down, and callers take their
 * fallback at once; after it the service is called again. A call aborted by
 * its own caller - the question was stopped - is not the service's failure
 * and leaves it closed.
 */
export class Breaker {
  private openUntil = 0;

  constructor(
    readonly name: string,
    readonly coolDownMs: number,
    private readonly now: () => number = Date.now,
  ) {}

  /** Whether a call may be made now. */
  allows(): boolean {
    return this.now() >= this.openUntil;
  }

  succeeded(): void {
    this.openUntil = 0;
  }

  /** Open the breaker after a failure; said once each time it opens, not for every call in flight that fails with it. */
  failed(reason: string): void {
    if (this.allows()) {
      console.warn(`Ask: ${this.name} failed (${reason}); not called for ${Math.round(this.coolDownMs / 1000)} s.`);
    }
    this.openUntil = this.now() + this.coolDownMs;
  }
}

/** How long a failed service is left alone. */
export const BREAKER_COOL_DOWN_MS = 60_000;

const breakers = new Map<string, Breaker>();

/** The one breaker for a service, shared by every question the process answers. */
export function breakerFor(name: string): Breaker {
  let breaker = breakers.get(name);
  if (!breaker) {
    breaker = new Breaker(name, BREAKER_COOL_DOWN_MS);
    breakers.set(name, breaker);
  }
  return breaker;
}

export function resetBreakers(): void {
  breakers.clear();
}
