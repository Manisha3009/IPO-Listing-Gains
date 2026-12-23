import type { Metadata } from "next";
import { PredictPage } from "@/components/PredictPage";

export const metadata: Metadata = { title: "Forecast an IPO" };

export default function Page() {
  return <PredictPage />;
}
