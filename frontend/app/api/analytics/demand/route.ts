import type { NextRequest } from "next/server";
import { demand } from "@/lib/server/analytics";
import { answer, cached, years } from "@/lib/server/http";

export function GET(request: NextRequest) {
  return answer(() => cached(demand(years(request.nextUrl.searchParams))));
}
