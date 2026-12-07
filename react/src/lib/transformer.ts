import superjson from "superjson";

/**
 * The tRPC transformer both ends use: superjson, without its walk over
 * answers that are plain JSON already. A graph is megabytes of rows that are
 * strings, numbers and nested plain objects; walking it with superjson costs
 * tens of times what encoding it does, on the server and again in the browser.
 *
 * The wire format stays superjson's: a plain answer is `{ json }` with no
 * `meta`, which is what superjson itself writes for one, so programs reading
 * the API see no difference. The server sends a value that way only when it
 * was marked plain and holds nothing JSON would change (undefined, NaN,
 * Infinity, -0, a Date or another class); the browser reads an envelope
 * without `meta` as the value itself, which is what superjson would return.
 */
const plainValues = new WeakSet<object>();

/** Say that a value is plain JSON, so it may skip superjson's walk on the way out. */
export function markPlain<T extends object>(value: T): T {
  plainValues.add(value);
  return value;
}

/** Whether JSON carries the value unchanged: what superjson would add nothing to. */
export function isPlainJson(value: unknown): boolean {
  if (value === null || typeof value === "string" || typeof value === "boolean") {
    return true;
  }
  if (typeof value === "number") {
    return Number.isFinite(value) && !Object.is(value, -0);
  }
  if (typeof value !== "object") {
    return false;
  }
  if (Array.isArray(value)) {
    for (let index = 0; index < value.length; index += 1) {
      if (!(index in value) || !isPlainJson(value[index])) {
        return false;
      }
    }
    return true;
  }
  const prototype = Object.getPrototypeOf(value);
  if (prototype !== Object.prototype && prototype !== null) {
    return false;
  }
  for (const key of Object.keys(value)) {
    if (key === "__proto__" || !isPlainJson((value as Record<string, unknown>)[key])) {
      return false;
    }
  }
  return true;
}

type Envelope = Parameters<typeof superjson.deserialize>[0];

const answers = {
  serialize(value: unknown): Envelope {
    if (value && typeof value === "object" && plainValues.has(value) && isPlainJson(value)) {
      return { json: value as Envelope["json"] };
    }
    return superjson.serialize(value);
  },
  deserialize(payload: Envelope): unknown {
    // Without meta there is nothing to restore; the parsed JSON is the value.
    return payload.meta ? superjson.deserialize(payload) : payload.json;
  },
};

/** Requests stay superjson; answers skip its walk when they are plain. */
export const transformer = { input: superjson, output: answers };
