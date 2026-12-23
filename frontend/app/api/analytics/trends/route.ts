import type { NextRequest } from "next/server";
import { trends } from "@/lib/server/analytics";
import { answer, cached, years } from "@/lib/server/http";

export function GET(request: NextRequest) {
  return answer(() => cached(trends(years(request.nextUrl.searchParams))));
}
