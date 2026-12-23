import type { Metadata } from "next";
import { AboutPage } from "@/components/AboutPage";

export const metadata: Metadata = { title: "How it works" };

export default function Page() {
  return <AboutPage />;
}
