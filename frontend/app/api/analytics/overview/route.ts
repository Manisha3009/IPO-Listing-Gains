import { overview } from "@/lib/server/analytics";
import { cached } from "@/lib/server/http";

export const dynamic = "force-static";

export function GET() {
  return cached(overview());
}
