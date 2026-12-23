"use client";

import Link from "next/link";
import { useApi } from "@/lib/api";
import { day, monthYear, rupees, share, signed } from "@/lib/format";
import type { DemandPoint, ModelMetrics, Overview as OverviewData } from "@/lib/types";
import { CategoryTag } from "./Figure";
import { ListingHistogram } from "./ListingHistogram";
import { PageHead } from "./PageHead";
import { Loading, Problem, SyntheticNotice } from "./States";

export function Overview() {
  const overview = useApi<OverviewData>("/api/analytics/overview");
  const points = useApi<DemandPoint[]>("/api/analytics/demand");
  const data = overview.data;
  return (
    <>
      <PageHead title="How Indian IPOs open on listing day">
        {data && data.total_ipos > 0
          ? `${data.total_ipos} IPOs listed between ${monthYear(data.first_listing)} and ${monthYear(
              data.last_listing,
            )}. ${share(data.positive_share)} opened above their issue price. The middle IPO gained ${data.median_gain.toFixed(1)}%.`
          : "Past listings, and how well a neural network can forecast the next one."}
      </PageHead>
      <SyntheticNotice label={data?.data_label} />
      {points.data && <ListingHistogram points={points.data} />}
      {!points.data && points.loading && <Loading what="past listings" />}
      {points.error && <Problem error={points.error} retry={points.retry} />}
      {data && data.total_ipos > 0 && <Facts data={data} />}
      <ForecastQuality />
      {data && data.total_ipos > 0 && <Recent data={data} />}
      {!data && overview.loading && points.data && <Loading what="headline numbers" />}
      {overview.error && <Problem error={overview.error} retry={overview.retry} />}
    </>
  );
}

function Facts({ data }: { data: OverviewData }) {
  return (
    <section className="section" aria-label="Key numbers">
      <dl className="facts">
        <div>
          <dt>IPOs in the dataset</dt>
          <dd>{data.total_ipos}</dd>
        </div>
        <div>
          <dt>Opened above issue price</dt>
          <dd>{share(data.positive_share)}</dd>
        </div>
        <div>
          <dt>Average listing gain</dt>
          <dd>
            {signed(data.average_gain)}
            <small>Pulled up by a few very large gains</small>
          </dd>
        </div>
        <div>
          <dt>Highest listing gain</dt>
          <dd>
            {signed(data.highest.gain_pct)}
            <small>
              {data.highest.company_name}, {data.highest.listing_date.slice(0, 4)}
            </small>
          </dd>
        </div>
        <div>
          <dt>Lowest listing gain</dt>
          <dd>
            {signed(data.lowest.gain_pct)}
            <small>
              {data.lowest.company_name}, {data.lowest.listing_date.slice(0, 4)}
            </small>
          </dd>
        </div>
      </dl>
    </section>
  );
}

function ForecastQuality() {
  const after = useApi<ModelMetrics>("/api/model/metrics?scenario=post_subscription");
  const before = useApi<ModelMetrics>("/api/model/metrics?scenario=pre_subscription");
  if (after.error) return <Problem error={after.error} retry={after.retry} />;
  if (!after.data || !before.data) return null;
  const anchor = after.data.baselines.regression["GMP anchor alone"];
  const median = after.data.baselines.regression["Training median"];
  const rows = [
    { name: "After subscription closes", metrics: after.data },
    { name: "Before subscription opens", metrics: before.data },
  ];
  return (
    <section className="section">
      <h2>How good are the forecasts?</h2>
      <p className="lead">
        The model was tested on {after.data.test.rows} later IPOs it had never seen. Forecasts made
        after subscription closed missed by {after.data.test.regression.mae.toFixed(1)} percentage
        points on average.
        {anchor &&
          ` Using the grey market premium directly missed by ${anchor.mae.toFixed(1)}, so most of the skill comes from that number.`}{" "}
        Always guessing the past median missed by {median.mae.toFixed(1)}.
      </p>
      <div className="table-scroll">
        <table>
          <thead>
            <tr>
              <th scope="col">Forecast made</th>
              <th scope="col" className="num">
                Average miss (MAE)
              </th>
              <th scope="col" className="num">
                RMSE
              </th>
              <th scope="col" className="num">
                R-squared
              </th>
              <th scope="col" className="num">
                Right category
              </th>
            </tr>
          </thead>
          <tbody>
            {rows.map(({ name, metrics }) => (
              <tr key={name}>
                <th scope="row">{name}</th>
                <td className="num">{metrics.test.regression.mae.toFixed(1)} points</td>
                <td className="num">{metrics.test.regression.rmse.toFixed(1)}</td>
                <td className="num">{metrics.test.regression.r2.toFixed(2)}</td>
                <td className="num">{share(metrics.test.classification.accuracy)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p>
        <Link href="/model">See every model result</Link>
      </p>
    </section>
  );
}

function Recent({ data }: { data: OverviewData }) {
  return (
    <section className="section">
      <h2>Latest listings</h2>
      <div className="table-scroll">
        <table>
          <thead>
            <tr>
              <th scope="col">Company</th>
              <th scope="col">Listed on</th>
              <th scope="col" className="num">
                Issue price
              </th>
              <th scope="col" className="num">
                Opened at
              </th>
              <th scope="col" className="num">
                Gain
              </th>
              <th scope="col">Category</th>
            </tr>
          </thead>
          <tbody>
            {data.recent.map((ipo) => (
              <tr key={ipo.id}>
                <th scope="row">{ipo.company_name}</th>
                <td>{day(ipo.listing_date)}</td>
                <td className="num">{rupees(ipo.issue_price)}</td>
                <td className="num">{rupees(ipo.actual_listing_price)}</td>
                <td className={`num ${ipo.actual_listing_gain_pct < 0 ? "gain-down" : "gain-up"}`}>
                  {signed(ipo.actual_listing_gain_pct)}
                </td>
                <td>
                  <CategoryTag category={ipo.category} />
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p>
        <Link href="/analytics">Search all past listings</Link>
      </p>
    </section>
  );
}
