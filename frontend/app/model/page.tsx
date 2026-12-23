import type { Metadata } from "next";
import { ModelPage } from "@/components/ModelPage";

export const metadata: Metadata = { title: "Model results" };

export default function Page() {
  return <ModelPage />;
}
