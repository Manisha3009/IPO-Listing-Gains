import type { Metadata } from "next";
import { AnalyticsPage } from "@/components/AnalyticsPage";

export const metadata: Metadata = { title: "Past listings" };

export default function Page() {
  return <AnalyticsPage />;
}
