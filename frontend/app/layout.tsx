import type { Metadata, Viewport } from "next";
import "@fontsource-variable/anek-latin/standard.css";
import "@fontsource/hind/400.css";
import "@fontsource/hind/500.css";
import "@fontsource/hind/600.css";
import "./globals.css";
import { Nav } from "@/components/Nav";

export const metadata: Metadata = {
  title: { default: "Listing Day: IPO gain forecasts for India", template: "%s | Listing Day" },
  description:
    "Forecasts the listing gain of Indian IPOs with a PyTorch model, with honest error ranges.",
};

export const viewport: Viewport = { themeColor: "#EFE9DC" };

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="en-IN">
      <body>
        <a className="skip" href="#content">
          Skip to content
        </a>
        <div className="frame">
          <Nav />
          <main id="content">{children}</main>
        </div>
      </body>
    </html>
  );
}
