/** Shared answers and query checks for the built-in API. */
import type { FieldProblem } from "./predict.ts";
import type { YearRange } from "./analytics.ts";

/** Historical data changes only with a new deployment, so browsers may keep it briefly. */
export const cached = (body: unknown) =>
  Response.json(body, { headers: { "Cache-Control": "public, max-age=300" } });

export const problem = (status: number, detail: string | FieldProblem[]) =>
  Response.json({ detail }, { status });

export class QueryError extends Error {
  field: string;
  constructor(field: string, message: string) {
    super(message);
    this.field = field;
  }
}

export function integer(
  params: URLSearchParams,
  name: string,
  min: number,
  max: number,
): number | undefined {
  const text = params.get(name);
  if (text === null || text === "") return undefined;
  const value = Number(text);
  if (!Number.isInteger(value) || value < min || value > max) {
    throw new QueryError(name, `Use a whole number from ${min} to ${max}`);
  }
  return value;
}

export const years = (params: URLSearchParams): YearRange => ({
  first: integer(params, "first_year", 2000, 2100),
  last: integer(params, "last_year", 2000, 2100),
});

/** Turns a bad query into a 422 answer and hides unexpected errors from visitors. */
export async function answer(work: () => Response | Promise<Response>): Promise<Response> {
  try {
    return await work();
  } catch (error) {
    if (error instanceof QueryError) {
      return problem(422, [{ field: error.field, message: error.message }]);
    }
    console.error("unexpected API error", error instanceof Error ? error.name : "unknown");
    return problem(500, "Something went wrong on the server.");
  }
}
