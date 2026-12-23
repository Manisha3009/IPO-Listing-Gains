"use client";

import { useDeferredValue, useMemo, useState } from "react";
import type { Data } from "plotly.js";
import { useApi } from "@/lib/api";
import { COLORS, SECTORS, day, plain, rupees, share, signed } from "@/lib/format";
import type {
  DemandPoint,
  GroupSummary,
  IpoPage,
  Overview,
  SectorSummary,
  Trends,
} from "@/lib/types";
import { Figure, type TableData } from "./Figure";
import { PageHead } from "./PageHead";
import { Plot } from "./Plot";
import { Loading, Problem, SyntheticNotice } from "./States";

const signColors = (values: number[]) => values.map((v) => (v < 0 ? COLORS.loss : COLORS.gain));

const groupHover = (rows: GroupSummary[]) =>
  rows.map(
    (row) =>
      `Median ${signed(row.median_gain)}<br>Average ${signed(row.average_gain)}<br>` +
      `${share(row.positive_share)} opened higher<br>${row.ipos} IPOs`,
  );

const groupTable = (first: string, rows: GroupSummary[], names: (string | number)[]): TableData => ({
  head: [first, "IPOs", "Median gain", "Average gain", "Opened higher"],
  rows: rows.map((row, index) => [
    names[index],
    row.ipos,
    signed(row.median_gain),
    signed(row.average_gain),
    share(row.positive_share),
  ]),
});

export function AnalyticsPage() {
  const overview = useApi<Overview>("/api/analytics/overview");
  const [first, setFirst] = useState<string>("");
  const [last, setLast] = useState<string>("");
  const firstYear = overview.data ? Number(overview.data.first_listing?.slice(0, 4)) : null;
  const lastYear = overview.data ? Number(overview.data.last_listing?.slice(0, 4)) : null;
  const years = useMemo(
    () =>
      firstYear && lastYear
        ? Array.from({ length: lastYear - firstYear + 1 }, (_, i) => firstYear + i)
        : [],
    [firstYear, lastYear],
  );
  const query = new URLSearchParams();
  if (first) query.set("first_year", first);
  if (last) query.set("last_year", last);
  const suffix = query.size ? `?${query}` : "";
  const trends = useApi<Trends>(`/api/analytics/trends${suffix}`);
  const sectors = useApi<SectorSummary[]>(`/api/analytics/sectors${suffix}`);
  const demand = useApi<DemandPoint[]>(`/api/analytics/demand${suffix}`);
  const busy = trends.loading || sectors.loading || demand.loading;
  const failed = [trends, sectors, demand].find((request) => request.error);

  return (
    <>
      <PageHead title="Past listings">
        Gains are measured from the issue price to the opening price on listing day. Medians are
        shown because a few huge gains distort the average.
      </PageHead>
      <SyntheticNotice label={overview.data?.data_label} />
      <div className="controls" style={{ marginBottom: "2.5rem" }}>
        <div className="field">
          <label htmlFor="first-year">From year</label>
          <select
            id="first-year"
            value={first}
            onChange={(event) => {
              setFirst(event.target.value);
              if (last && Number(event.target.value) > Number(last)) setLast("");
            }}
          >
            <option value="">First</option>
            {years.map((year) => (
              <option key={year}>{year}</option>
            ))}
          </select>
        </div>
        <div className="field">
          <label htmlFor="last-year">To year</label>
          <select id="last-year" value={last} onChange={(event) => setLast(event.target.value)}>
            <option value="">Latest</option>
            {years
              .filter((year) => !first || year >= Number(first))
              .map((year) => (
                <option key={year}>{year}</option>
              ))}
          </select>
        </div>
      </div>
      {failed?.error && <Problem error={failed.error} retry={failed.retry} />}
      {!trends.data && trends.loading && <Loading what="charts" />}
      <div className={busy ? "figures is-stale" : "figures"}>
        {trends.data && <TrendFigures trends={trends.data} />}
        {sectors.data && <SectorFigure sectors={sectors.data} />}
        {demand.data && <DemandFigures points={demand.data} />}
      </div>
      <CompanyTable years={years} />
    </>
  );
}

function TrendFigures({ trends }: { trends: Trends }) {
  const yearly = useMemo<Data[]>(
    () => [
      {
        type: "bar",
        x: trends.yearly.map((row) => row.year),
        y: trends.yearly.map((row) => row.median_gain),
        marker: { color: signColors(trends.yearly.map((row) => row.median_gain)) },
        customdata: groupHover(trends.yearly),
        hovertemplate: "<b>%{x}</b><br>%{customdata}<extra></extra>",
      },
    ],
    [trends],
  );
  const monthly = useMemo<Data[]>(
    () => [
      {
        type: "scatter",
        mode: "markers",
        x: trends.monthly.map((row) => `${row.month}-01`),
        y: trends.monthly.map((row) => row.median_gain),
        marker: {
          size: trends.monthly.map((row) => 6 + Math.sqrt(row.ipos) * 3.2),
          color: signColors(trends.monthly.map((row) => row.median_gain)),
          opacity: 0.75,
          line: { color: "#FFFFFF", width: 1 },
        },
        customdata: groupHover(trends.monthly),
        hovertemplate: "<b>%{x|%B %Y}</b><br>%{customdata}<extra></extra>",
      },
    ],
    [trends],
  );
  const sizes = useMemo<Data[]>(
    () => [
      {
        type: "bar",
        x: trends.issue_size.map((row) => row.size.replace(" (", "<br>(")),
        y: trends.issue_size.map((row) => row.median_gain),
        marker: { color: signColors(trends.issue_size.map((row) => row.median_gain)) },
        text: trends.issue_size.map((row) => signed(row.median_gain)),
        textposition: "outside",
        cliponaxis: false,
        customdata: groupHover(trends.issue_size),
        hovertemplate: "%{customdata}<extra></extra>",
      },
    ],
    [trends],
  );
  return (
    <>
      <Figure
        wide
        title="Median gain by year"
        note="Good and bad IPO years come in waves, which is why a model trained on one period can fail in the next."
        table={groupTable("Year", trends.yearly, trends.yearly.map((row) => row.year))}
      >
        <Plot label="Bar chart of the median listing gain per year" data={yearly} layout={YEAR_LAYOUT} />
      </Figure>
      <Figure
        wide
        title="Median gain by month"
        note="Larger dots are months with more listings."
        table={groupTable("Month", trends.monthly, trends.monthly.map((row) => row.month))}
      >
        <Plot label="Dot chart of the median listing gain per month" data={monthly} layout={MONTH_LAYOUT} />
      </Figure>
      <Figure
        title="Median gain by issue size"
        table={groupTable("Issue size", trends.issue_size, trends.issue_size.map((r) => r.size))}
      >
        <Plot label="Bar chart of the median gain per issue size group" data={sizes} layout={SIZE_LAYOUT} />
      </Figure>
    </>
  );
}

const PERCENT = { ticksuffix: "%" };
const YEAR_LAYOUT = { yaxis: { ...PERCENT }, xaxis: { dtick: 2, showgrid: false } };
const MONTH_LAYOUT = { yaxis: { ...PERCENT }, xaxis: { showgrid: false } };
const SIZE_LAYOUT = { yaxis: { ...PERCENT }, xaxis: { showgrid: false }, margin: { l: 8, r: 12, t: 28, b: 8 } };
const SECTOR_LAYOUT = { xaxis: { ...PERCENT }, yaxis: { showgrid: false, autorange: "reversed" as const } };

function SectorFigure({ sectors }: { sectors: SectorSummary[] }) {
  const data = useMemo<Data[]>(
    () => [
      {
        type: "bar",
        orientation: "h",
        y: sectors.map((row) => row.sector),
        x: sectors.map((row) => row.median_gain),
        marker: { color: signColors(sectors.map((row) => row.median_gain)) },
        customdata: groupHover(sectors),
        hovertemplate: "<b>%{y}</b><br>%{customdata}<extra></extra>",
      },
    ],
    [sectors],
  );
  return (
    <Figure
      title="Median gain by sector"
      note="Sector names were assigned by hand from the company business."
      table={groupTable("Sector", sectors, sectors.map((row) => row.sector))}
    >
      <Plot
        label="Bar chart of the median listing gain per sector"
        data={data}
        layout={SECTOR_LAYOUT}
        height={Math.max(260, sectors.length * 32)}
      />
    </Figure>
  );
}

function DemandFigures({ points }: { points: DemandPoint[] }) {
  const [demand, gmp] = useMemo(() => {
    const scatter = (
      rows: DemandPoint[],
      x: (row: DemandPoint) => number,
      text: (row: DemandPoint) => string,
    ): Data[] => [
      {
        type: "scatter",
        mode: "markers",
        x: rows.map(x),
        y: rows.map((row) => row.actual_listing_gain_pct),
        marker: {
          size: 8,
          opacity: 0.6,
          color: signColors(rows.map((row) => row.actual_listing_gain_pct)),
          line: { color: "#FFFFFF", width: 1 },
        },
        customdata: rows.map(
          (row) =>
            `<b>${row.company_name}</b><br>${text(row)}<br>Opened ${signed(row.actual_listing_gain_pct)}`,
        ),
        hovertemplate: "%{customdata}<extra></extra>",
      },
    ];
    return [
      scatter(
        points.filter((row) => (row.total_subscription ?? 0) > 0),
        (row) => row.total_subscription as number,
        (row) => `Subscribed ${plain(row.total_subscription)} times`,
      ),
      scatter(
        points.filter((row) => row.gmp_pct !== null),
        (row) => row.gmp_pct as number,
        (row) => `GMP ${signed(row.gmp_pct as number)}`,
      ),
    ];
  }, [points]);
  const gmpCount = points.filter((row) => row.gmp_pct !== null).length;
  return (
    <>
      <Figure
        title="Subscription and listing gain"
        note="Heavily subscribed issues usually open higher, but the spread is wide."
        table={{
          head: ["Company", "Subscribed (times)", "Gain"],
          rows: points
            .filter((row) => row.total_subscription !== null)
            .map((row) => [
              row.company_name,
              plain(row.total_subscription),
              signed(row.actual_listing_gain_pct),
            ]),
        }}
      >
        <Plot
          label="Scatter chart of total subscription against listing gain"
          data={demand}
          layout={DEMAND_LAYOUT}
          height={380}
        />
      </Figure>
      {gmpCount > 0 && (
        <Figure
          title="Grey market premium and listing gain"
          note={`GMP could be verified for ${gmpCount} IPOs, all listed since 2023.`}
          table={{
            head: ["Company", "GMP", "Gain"],
            rows: points
              .filter((row) => row.gmp_pct !== null)
              .map((row) => [
                row.company_name,
                signed(row.gmp_pct as number),
                signed(row.actual_listing_gain_pct),
              ]),
          }}
        >
          <Plot
            label="Scatter chart of grey market premium against listing gain"
            data={gmp}
            layout={GMP_LAYOUT}
            height={380}
          />
        </Figure>
      )}
    </>
  );
}

const DEMAND_LAYOUT = {
  hovermode: "closest" as const,
  xaxis: {
    type: "log" as const,
    title: { text: "Total subscription (times, log scale)" },
    tickvals: [1, 3, 10, 30, 100, 300],
  },
  yaxis: { ...PERCENT },
};
const GMP_LAYOUT = {
  hovermode: "closest" as const,
  xaxis: { ...PERCENT, title: { text: "Last GMP before listing, as % of issue price" } },
  yaxis: { ...PERCENT },
};

type Sort = "listing_date" | "gain" | "issue_size" | "subscription" | "company";

function CompanyTable({ years }: { years: number[] }) {
  const [search, setSearch] = useState("");
  const [sector, setSector] = useState("");
  const [year, setYear] = useState("");
  const [sort, setSort] = useState<Sort>("listing_date");
  const [descending, setDescending] = useState(true);
  const [page, setPage] = useState(1);
  const deferred = useDeferredValue(search);
  const query = new URLSearchParams({
    sort,
    order: descending ? "desc" : "asc",
    page: String(page),
    page_size: "15",
  });
  if (deferred.trim()) query.set("search", deferred.trim());
  if (sector) query.set("sector", sector);
  if (year) query.set("year", year);
  const list = useApi<IpoPage>(`/api/ipos?${query}`);
  const pages = list.data ? Math.max(1, Math.ceil(list.data.total / list.data.page_size)) : 1;

  const header = (key: Sort, label: string, numeric = false) => (
    <th
      scope="col"
      className={numeric ? "num" : undefined}
      aria-sort={sort === key ? (descending ? "descending" : "ascending") : undefined}
    >
      <button
        type="button"
        className="sort-button"
        onClick={() => {
          setDescending(sort === key ? !descending : key !== "company");
          setSort(key);
          setPage(1);
        }}
      >
        {label}
        {sort === key && (descending ? " ↓" : " ↑")}
      </button>
    </th>
  );

  return (
    <section className="section">
      <h2>Search by company</h2>
      <div className="controls">
        <div className="field" style={{ flex: "1 1 16rem" }}>
          <label htmlFor="company-search">Company</label>
          <input
            id="company-search"
            type="search"
            maxLength={80}
            value={search}
            onChange={(event) => {
              setSearch(event.target.value);
              setPage(1);
            }}
          />
        </div>
        <div className="field" style={{ flex: "1 1 14rem" }}>
          <label htmlFor="company-sector">Sector</label>
          <select
            id="company-sector"
            value={sector}
            onChange={(event) => {
              setSector(event.target.value);
              setPage(1);
            }}
          >
            <option value="">All sectors</option>
            {SECTORS.map((name) => (
              <option key={name}>{name}</option>
            ))}
          </select>
        </div>
        <div className="field">
          <label htmlFor="company-year">Year</label>
          <select
            id="company-year"
            value={year}
            onChange={(event) => {
              setYear(event.target.value);
              setPage(1);
            }}
          >
            <option value="">All years</option>
            {[...years].reverse().map((value) => (
              <option key={value}>{value}</option>
            ))}
          </select>
        </div>
      </div>
      {list.error && <Problem error={list.error} retry={list.retry} />}
      {!list.data && list.loading && <Loading what="companies" />}
      {list.data && list.data.total === 0 && (
        <p>No IPO matches these filters. Try a shorter name or another year.</p>
      )}
      {list.data && list.data.total > 0 && (
        <>
          <div className={list.loading ? "table-scroll is-stale" : "table-scroll"}>
            <table>
              <thead>
                <tr>
                  {header("company", "Company")}
                  <th scope="col">Sector</th>
                  {header("listing_date", "Listed on")}
                  {header("issue_size", "Size (₹ cr)", true)}
                  {header("subscription", "Subscribed", true)}
                  <th scope="col" className="num">
                    Issue price
                  </th>
                  {header("gain", "Gain", true)}
                </tr>
              </thead>
              <tbody>
                {list.data.items.map((ipo) => (
                  <tr key={ipo.id}>
                    <th scope="row">{ipo.company_name}</th>
                    <td>{ipo.sector ?? "Not recorded"}</td>
                    <td style={{ whiteSpace: "nowrap" }}>{day(ipo.listing_date)}</td>
                    <td className="num">{plain(ipo.issue_size_cr, 0)}</td>
                    <td className="num">{plain(ipo.total_subscription, 1, "×")}</td>
                    <td className="num">{rupees(ipo.issue_price)}</td>
                    <td className={`num ${(ipo.actual_listing_gain_pct ?? 0) < 0 ? "gain-down" : "gain-up"}`}>
                      {ipo.actual_listing_gain_pct === null
                        ? "Not recorded"
                        : signed(ipo.actual_listing_gain_pct)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="controls" style={{ alignItems: "center" }}>
            <button
              type="button"
              className="button-quiet"
              disabled={page <= 1}
              onClick={() => setPage(page - 1)}
            >
              Previous
            </button>
            <span>
              Page {page} of {pages}, {list.data.total} IPOs
            </span>
            <button
              type="button"
              className="button-quiet"
              disabled={page >= pages}
              onClick={() => setPage(page + 1)}
            >
              Next
            </button>
          </div>
        </>
      )}
    </section>
  );
}
