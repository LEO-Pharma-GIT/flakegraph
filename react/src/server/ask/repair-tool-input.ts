import { InvalidToolInputError, type ToolCallRepairFunction, type ToolSet } from "ai";

/**
 * Mends a tool call whose input its schema refuses for a slip of form a model
 * makes, not of substance, so the call runs instead of costing a step:
 *
 * - a list, object, number or flag sent as the JSON text of one
 *   (`"groupBy": "[\"Wave\"]"`), parsed back;
 * - a field named with or without an `Id` suffix the schema does not use
 *   (`tableId` for `table`), as one tool names a table and another its id,
 *   renamed when the input does not also give the schema's own name;
 * - the one field the schema does not know, when it lacks just one field it
 *   requires (`query` for `sql`, as the search tools call their text),
 *   renamed to that field.
 *
 * The mended input is validated again; a call it does not mend fails as before,
 * with the schema's message for the model.
 */
export const repairToolInput: ToolCallRepairFunction<ToolSet> = async ({ toolCall, inputSchema, error }) => {
  if (!InvalidToolInputError.isInstance(error)) {
    return null;
  }
  let input: unknown;
  try {
    input = JSON.parse(toolCall.input);
  } catch {
    return null;
  }
  if (!isRecord(input)) {
    return null;
  }
  const schema = (await inputSchema({ toolName: toolCall.toolName })) as Schema;
  const mended = mendObject(input, schema);
  return mended ? { ...toolCall, input: JSON.stringify(mended) } : null;
};

interface Schema {
  type?: string | string[];
  properties?: Record<string, Schema>;
  required?: string[];
  items?: Schema | Schema[];
  anyOf?: Schema[];
  oneOf?: Schema[];
}

type Kind = "array" | "object" | "number" | "boolean" | "string" | "null";

function mendObject(input: Record<string, unknown>, schema: Schema): Record<string, unknown> | null {
  const properties = schema.properties ?? {};
  const unknown = Object.keys(input).filter((key) => !(key in properties));
  const missing = (schema.required ?? []).filter((key) => !(key in input));
  let changed = false;
  const mended: Record<string, unknown> = {};
  for (const [key, value] of Object.entries(input)) {
    const name =
      key in properties
        ? key
        : (renamed(key, properties, input) ?? (unknown.length === 1 && missing.length === 1 ? missing[0]! : key));
    const fixed = mendValue(value, properties[name]);
    changed ||= name !== key || fixed !== value;
    mended[name] = fixed;
  }
  return changed ? mended : null;
}

/** The schema's name for a field the input names with or without an `Id` suffix. */
function renamed(key: string, properties: Record<string, Schema>, input: Record<string, unknown>): string | undefined {
  const other = key.endsWith("Id") ? key.slice(0, -2) : `${key}Id`;
  return other && other in properties && !(other in input) ? other : undefined;
}

/** A value its schema expects as a list, object, number or flag, parsed from the JSON text sent for it. */
function mendValue(value: unknown, schema: Schema | undefined): unknown {
  if (!schema) {
    return value;
  }
  const kinds = kindsOf(schema);
  if (typeof value === "string" && kinds.size > 0 && !kinds.has("string")) {
    try {
      const parsed: unknown = JSON.parse(value);
      return kinds.has(kindOf(parsed)) ? mendValue(parsed, schema) : value;
    } catch {
      return value;
    }
  }
  if (Array.isArray(value) && schema.items && !Array.isArray(schema.items)) {
    const items = schema.items;
    const mended = value.map((item) => mendValue(item, items));
    return mended.some((item, index) => item !== value[index]) ? mended : value;
  }
  return value;
}

function kindsOf(schema: Schema): Set<Kind> {
  const kinds = new Set<Kind>();
  const types = schema.type === undefined ? [] : Array.isArray(schema.type) ? schema.type : [schema.type];
  for (const type of types) {
    kinds.add(type === "integer" ? "number" : (type as Kind));
  }
  for (const option of [...(schema.anyOf ?? []), ...(schema.oneOf ?? [])]) {
    for (const kind of kindsOf(option)) kinds.add(kind);
  }
  return kinds;
}

function kindOf(value: unknown): Kind {
  return value === null ? "null" : Array.isArray(value) ? "array" : (typeof value as Kind);
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}
