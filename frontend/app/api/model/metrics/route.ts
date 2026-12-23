import type { NextRequest } from "next/server";
import metrics from "@/lib/server/data/metrics.json";
import { QueryError, answer, cached } from "@/lib/server/http";

export function GET(request: NextRequest) {
  return answer(() => {
    const scenario = request.nextUrl.searchParams.get("scenario") ?? "post_subscription";
    if (scenario !== "post_subscription" && scenario !== "pre_subscription") {
      throw new QueryError("scenario", "Choose a listed value");
    }
    return cached(metrics[scenario]);
  });
}
