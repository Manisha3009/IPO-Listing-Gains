"use client";

import Link from "next/link";
import { useDeferredValue, useEffect, useMemo, useState } from "react";
import type { Data } from "plotly.js";
import { useApi } from "@/lib/api";
import { COLORS, day, plain, rupees, signed } from "@/lib/format";
import { clearSaved, readSaved } from "@/lib/saved";
import type { Ipo, IpoPage, Prediction } from "@/lib/types";
import { Figure } from "./Figure";
import { PageHead } from "./PageHead";
import { Plot } from "./Plot";
import { Loading, Problem } from "./States";

const LIMIT = 5;

export function ComparePage() {
  const [search, setSearch] = useState("");
  const [chosen, setChosen] = useState<Ipo[]>([]);
  const [saved, setSaved] = useState<Prediction[]>([]);
  const deferred = useDeferredValue(search.trim());
  const start = useApi<IpoPage>("/api/ipos?page_size=3&sort=issue_size");
  const found = useApi<IpoPage>(
    deferred.length >= 2 ? `/api/ipos?page_size=8&search=${encodeURIComponent(deferred)}` : null,
  );
  const [touched, setTouched] = useState(false);
  const shown = touched ? chosen : (start.data?.items ?? []);

  useEffect(() => {
    // Browser storage exists only after the page has loaded.
    const timer = setTimeout(() => setSaved(readSaved()), 0);
    return () => clearTimeout(timer);
  }, []);

  const update = (next: Ipo[]) => {
    setTouched(true);
    setChosen(next);
  };

  return (
    <>
      <PageHead title="Compare IPOs">
        Put up to {LIMIT} past IPOs side by side, together with the forecasts you saved.
      </PageHead>
      <div className="split">
        <section style={{ display: "grid", gap: "0.75rem", alignContent: "start" }}>
          <div className="field">
            <label htmlFor="add">Add a past IPO</label>
            <input
              id="add"
              type="search"
              placeholder="For example Swiggy"
              value={search}
              onChange={(event) => setSearch(event.target.value)}
            />
          </div>
          {found.error && <Problem error={found.error} retry={found.retry} />}
          {deferred.length >= 2 && found.data && (
            <ul className="results-list">
              {found.data.items.map((ipo) => {
                const present = shown.some((item) => item.id === ipo.id);
                return (
                  <li key={ipo.id}>
                    <button
                      type="button"
                      disabled={present || shown.length >= LIMIT}
                      onClick={() => {
                        update([...shown, ipo]);
                        setSearch("");
                      }}
                    >
                      <span>{ipo.company_name}</span>
                      <span className="small">
                        {present ? "Added" : ipo.listing_date.slice(0, 4)}
                      </span>
                    </button>
                  </li>
                );
              })}
              {found.data.items.length === 0 && <li className="small">No company with that name.</li>}
            </ul>
          )}
          {shown.length >= LIMIT && (
            <p className="small">Remove one IPO before adding another. The limit is {LIMIT}.</p>
          )}
        </section>
        <Chart ipos={shown} saved={saved} />
      </div>
      {start.loading && !start.data && <Loading what="IPOs" />}
      {start.error && <Problem error={start.error} retry={start.retry} />}
      {shown.length > 0 && (
        <section className="section">
          <h2>Side by side</h2>
          <ComparisonTable
            ipos={shown}
            onRemove={(id) => update(shown.filter((ipo) => ipo.id !== id))}
          />
        </section>
      )}
      <section className="section">
        <h2>Your saved forecasts</h2>
        {saved.length === 0 ? (
          <p>
            Nothing saved yet. <Link href="/predict">Forecast an IPO</Link> and choose “Save for
            comparison”.
          </p>
        ) : (
          <SavedTable
            saved={saved}
            onClear={() => {
              clearSaved();
              setSaved([]);
            }}
          />
        )}
      </section>
    </>
  );
}

function Chart({ ipos, saved }: { ipos: Ipo[]; saved: Prediction[] }) {
  const data = useMemo<Data[]>(() => {
    const traces: Data[] = [
      {
        type: "bar",
        orientation: "h",
        name: "Actual gain",
        y: ipos.map((ipo) => ipo.company_name),
        x: ipos.map((ipo) => ipo.actual_listing_gain_pct),
        marker: { color: COLORS.gain },
        hovertemplate: "%{y}<br>Opened %{x:.1f}%<extra></extra>",
      },
    ];
    if (saved.length) {
      traces.push({
        type: "bar",
        orientation: "h",
        name: "Saved forecast with likely range",
        y: saved.map((item) => `${item.company_name} (forecast)`),
        x: saved.map((item) => item.predicted_gain_pct),
        marker: { color: COLORS.loss },
        error_x: {
          type: "data",
          symmetric: false,
          array: saved.map((item) => item.interval.high_pct - item.predicted_gain_pct),
          arrayminus: saved.map((item) => item.predicted_gain_pct - item.interval.low_pct),
          color: COLORS.ink,
          thickness: 1.5,
          width: 5,
        },
        hovertemplate: "%{y}<br>%{x:.1f}%<extra></extra>",
      });
    }
    return traces;
  }, [ipos, saved]);
  const count = ipos.length + saved.length;
  if (count === 0) return <p>Search for a company to start a comparison.</p>;
  return (
    <Figure title="Listing gain">
      <Plot
        label="Bar chart comparing listing gains"
        data={data}
        layout={saved.length ? LAYOUT_LEGEND : LAYOUT}
        height={90 + count * 46}
      />
    </Figure>
  );
}

const LAYOUT = {
  xaxis: { ticksuffix: "%" },
  yaxis: { showgrid: false, autorange: "reversed" as const },
};
const LAYOUT_LEGEND = { ...LAYOUT, showlegend: true, margin: { l: 8, r: 12, t: 36, b: 8 } };

function ComparisonTable({ ipos, onRemove }: { ipos: Ipo[]; onRemove: (id: number) => void }) {
  const rows: [string, (ipo: Ipo) => string][] = [
    ["Sector", (ipo) => ipo.sector ?? "Not recorded"],
    ["Listed on", (ipo) => day(ipo.listing_date)],
    ["Issue price", (ipo) => rupees(ipo.issue_price)],
    ["Opened at", (ipo) => (ipo.actual_listing_price ? rupees(ipo.actual_listing_price) : "Not recorded")],
    ["Listing gain", (ipo) => (ipo.actual_listing_gain_pct === null ? "Not recorded" : signed(ipo.actual_listing_gain_pct))],
    ["Closed the first day at", (ipo) => (ipo.listing_close_price ? rupees(ipo.listing_close_price) : "Not recorded")],
    ["Issue size", (ipo) => `₹${plain(ipo.issue_size_cr, 0)} crore`],
    ["GMP", (ipo) => (ipo.gmp === null ? "Not recorded" : rupees(ipo.gmp))],
    ["QIB, anchors included", (ipo) => plain(ipo.qib_subscription, 2, "×")],
    ["NII", (ipo) => plain(ipo.nii_subscription, 2, "×")],
    ["Retail", (ipo) => plain(ipo.retail_subscription, 2, "×")],
    ["Total subscription", (ipo) => plain(ipo.total_subscription, 2, "×")],
    ["Nifty 50, 30 days before", (ipo) => (ipo.market_index_performance === null ? "Not recorded" : signed(ipo.market_index_performance))],
  ];
  return (
    <div className="table-scroll">
      <table>
        <thead>
          <tr>
            <td />
            {ipos.map((ipo) => (
              <th key={ipo.id} scope="col" style={{ whiteSpace: "normal", color: "var(--ink)" }}>
                {ipo.company_name}
                <br />
                <button type="button" className="sort-button small" onClick={() => onRemove(ipo.id)}>
                  Remove<span className="skip"> {ipo.company_name}</span>
                </button>
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map(([label, value]) => (
            <tr key={label}>
              <th scope="row">{label}</th>
              {ipos.map((ipo) => (
                <td key={ipo.id}>{value(ipo)}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function SavedTable({ saved, onClear }: { saved: Prediction[]; onClear: () => void }) {
  return (
    <>
      <div className="table-scroll">
        <table>
          <thead>
            <tr>
              <th scope="col">Company</th>
              <th scope="col">Forecast made</th>
              <th scope="col" className="num">
                Issue price
              </th>
              <th scope="col" className="num">
                Forecast price
              </th>
              <th scope="col" className="num">
                Gain
              </th>
              <th scope="col" className="num">
                Likely range
              </th>
            </tr>
          </thead>
          <tbody>
            {saved.map((item) => (
              <tr key={item.prediction_id}>
                <th scope="row">{item.company_name}</th>
                <td>
                  {item.scenario === "post_subscription"
                    ? "After subscription"
                    : "Before subscription"}
                </td>
                <td className="num">{rupees(item.issue_price)}</td>
                <td className="num">{rupees(item.estimated_listing_price)}</td>
                <td className="num">{signed(item.predicted_gain_pct)}</td>
                <td className="num">
                  {signed(item.interval.low_pct)} to {signed(item.interval.high_pct)}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="actions">
        <button type="button" className="button-quiet" onClick={onClear}>
          Delete saved forecasts
        </button>
      </div>
    </>
  );
}
