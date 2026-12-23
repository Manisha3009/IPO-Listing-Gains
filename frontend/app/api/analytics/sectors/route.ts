import type { NextRequest } from "next/server";
import { sectors } from "@/lib/server/analytics";
import { answer, cached, years } from "@/lib/server/http";

export function GET(request: NextRequest) {
  return answer(() => cached(sectors(years(request.nextUrl.searchParams))));
}
