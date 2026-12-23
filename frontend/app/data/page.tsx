import type { Metadata } from "next";
import { DataPage } from "@/components/DataPage";

export const metadata: Metadata = { title: "Check a dataset" };

export default function Page() {
  return <DataPage />;
}
