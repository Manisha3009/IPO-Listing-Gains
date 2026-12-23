"use client";

import { useMemo, useState } from "react";
import { CATEGORY_COLORS } from "@/lib/format";
import type { Category, DemandPoint } from "@/lib/types";

const STEP = 5;
const FIRST = -35;
const LAST = 100;

interface Bin {
  from: number;
  count: number;
  category: Category;
}

const categoryOf = (from: number): Category =>
  from < 0 ? "Potential Loss" : from < 10 ? "Low Gain" : from < 25 ? "Moderate Gain" : "Strong Gain";

const rangeText = (bin: Bin) =>
  bin.from >= LAST ? `${LAST}% or more` : `${bin.from}% to under ${bin.from + STEP}%`;

/** Every historical IPO, grouped by where it opened against its issue price. */
export function ListingHistogram({ points }: { points: DemandPoint[] }) {
  const [active, setActive] = useState<Bin | null>(null);
  const bins = useMemo(() => {
    const result: Bin[] = [];
    for (let from = FIRST; from <= LAST; from += STEP) {
      result.push({ from, count: 0, category: categoryOf(from) });
    }
    for (const point of points) {
      const index = Math.floor((point.actual_listing_gain_pct - FIRST) / STEP);
      result[Math.min(Math.max(index, 0), result.length - 1)].count += 1;
    }
    return result;
  }, [points]);
  const highest = Math.max(...bins.map((bin) => bin.count), 1);

  return (
    <div className="histogram">
      <div className="histogram-bars" onMouseLeave={() => setActive(null)}>
        {bins.map((bin) => (
          <button
            key={bin.from}
            type="button"
            className="histogram-hit"
            aria-label={`${bin.count} IPOs opened at ${rangeText(bin)}`}
            onMouseEnter={() => setActive(bin)}
            onFocus={() => setActive(bin)}
            onBlur={() => setActive(null)}
          >
            <span
              style={{
                height: `${(bin.count / highest) * 100}%`,
                background: CATEGORY_COLORS[bin.category],
              }}
              className={active && active !== bin ? "is-dimmed" : undefined}
            />
          </button>
        ))}
        <span
          className="histogram-issue"
          style={{ left: `${(-FIRST / STEP / bins.length) * 100}%` }}
          aria-hidden="true"
        >
          Issue price
        </span>
      </div>
      <div className="histogram-axis" aria-hidden="true">
        {[-25, 25, 50, 75, 100].map((tick) => (
          <span key={tick} style={{ left: `${((tick - FIRST) / STEP / bins.length) * 100}%` }}>
            {tick > 0 ? `+${tick}%` : `\u2212${-tick}%`}
          </span>
        ))}
      </div>
      <p className="histogram-readout" aria-live="polite">
        {active
          ? `${active.count} IPOs opened at ${rangeText(active)} against the issue price.`
          : "Point at a bar to see how many IPOs opened there."}
      </p>
    </div>
  );
}
