import { UploadError, processUpload } from "@/lib/server/dataset";
import { answer, problem } from "@/lib/server/http";

/** Vercel accepts request bodies up to 4.5 MB, so the limit stays a little below. */
const MAX_BYTES = 4 * 1024 * 1024;

export function POST(request: Request) {
  return answer(async () => {
    let file: FormDataEntryValue | null;
    try {
      file = (await request.formData()).get("file");
    } catch {
      return problem(400, "Send the file as a form upload.");
    }
    if (!(file instanceof File)) return problem(400, "Choose a file first.");
    if (file.size > MAX_BYTES) return problem(413, "The file is larger than 4 MB.");
    try {
      return Response.json(
        await processUpload(file.name, Buffer.from(await file.arrayBuffer())),
        { headers: { "Cache-Control": "no-store" } },
      );
    } catch (error) {
      if (error instanceof UploadError) return problem(400, error.message);
      throw error;
    }
  });
}
