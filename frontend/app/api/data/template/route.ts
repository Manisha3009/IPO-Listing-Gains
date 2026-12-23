import type { NextRequest } from "next/server";

export function GET(request: NextRequest) {
  return Response.redirect(new URL("/ipo_sample_synthetic.csv", request.nextUrl), 307);
}
