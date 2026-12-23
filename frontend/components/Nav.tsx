"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";

const PAGES = [
  { href: "/", label: "Overview" },
  { href: "/predict", label: "Forecast an IPO" },
  { href: "/analytics", label: "Past listings" },
  { href: "/compare", label: "Compare IPOs" },
  { href: "/model", label: "Model results" },
  { href: "/data", label: "Check a dataset" },
  { href: "/about", label: "How it works" },
];

export function Nav() {
  const pathname = usePathname();
  return (
    <div className="rail-column">
    <aside className="rail">
      <Link href="/" className="brand">
        Listing Day
        <span>IPO gain forecasts for India</span>
      </Link>
      <nav aria-label="Main">
        <ul>
          {PAGES.map((page) => (
            <li key={page.href}>
              <Link href={page.href} aria-current={pathname === page.href ? "page" : undefined}>
                {page.label}
              </Link>
            </li>
          ))}
        </ul>
      </nav>
      <p className="rail-note">An educational project. Nothing here is investment advice.</p>
    </aside>
    </div>
  );
}
