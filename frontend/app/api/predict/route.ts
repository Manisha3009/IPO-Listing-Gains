import { answer, problem } from "@/lib/server/http";
import { checkRequest, predict } from "@/lib/server/predict";

const MAX_BODY = 10_000;

export function POST(request: Request) {
  return answer(async () => {
    const text = await request.text();
    if (text.length > MAX_BODY) return problem(413, "The request is too large.");
    let body: unknown;
    try {
      body = JSON.parse(text);
    } catch {
      return problem(422, [{ field: "request", message: "This is not valid JSON" }]);
    }
    const checked = checkRequest(body);
    if (Array.isArray(checked)) return problem(422, checked);
    return Response.json(predict(checked), { headers: { "Cache-Control": "no-store" } });
  });
}
