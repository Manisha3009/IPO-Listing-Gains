import { findIpo } from "@/lib/server/analytics";
import { cached, problem } from "@/lib/server/http";

export async function GET(_request: Request, { params }: RouteContext<"/api/ipos/[id]">) {
  const ipo = findIpo(Number((await params).id));
  return ipo ? cached(ipo) : problem(404, "IPO not found.");
}
