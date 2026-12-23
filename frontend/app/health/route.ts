import { MODEL } from "@/lib/server/engine";

export const dynamic = "force-static";

export function GET() {
  return Response.json({
    status: "ok",
    model_loaded: true,
    model_version: MODEL.version,
    runtime: "vercel",
  });
}
