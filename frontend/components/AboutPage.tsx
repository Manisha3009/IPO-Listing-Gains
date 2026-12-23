"use client";

import { useApi } from "@/lib/api";
import { day } from "@/lib/format";
import type { ModelInfo, ModelMetrics } from "@/lib/types";
import { PageHead } from "./PageHead";
import { Loading, Problem, SyntheticNotice } from "./States";

export function AboutPage() {
  const info = useApi<ModelInfo>("/api/model/info");
  const metrics = useApi<ModelMetrics>("/api/model/metrics?scenario=post_subscription");
  return (
    <>
      <PageHead title="How it works">
        A small PyTorch network starts from the grey market premium and learns when and how far to
        correct it.
      </PageHead>
      {info.loading && !info.data && <Loading what="model details" />}
      {info.error && <Problem error={info.error} retry={info.retry} />}
      {info.data && <Details info={info.data} metrics={metrics.data} />}
    </>
  );
}

function Details({ info, metrics }: { info: ModelInfo; metrics?: ModelMetrics }) {
  const { config, scenarios, summary } = info;
  const after = scenarios.post_subscription;
  const layers = config.hidden_sizes.join(" and ");
  return (
    <>
      <SyntheticNotice label={info.data_label} />
      <ol className="steps">
        <li>
          <strong>Inputs</strong>
          Issue terms, demand, GMP, market and sector history
        </li>
        <li>
          <strong>Preparation</strong>
          Missing values filled, extremes capped, values scaled to {after.network_inputs} numbers
        </li>
        <li>
          <strong>Starting estimate</strong>
          The GMP, or the level that demand implies
        </li>
        <li>
          <strong>Network</strong>
          Hidden layers of {layers} units shared by both answers
        </li>
        <li>
          <strong>Answers</strong>
          Gain in percent, category and a likely range
        </li>
      </ol>

      <section className="section prose">
        <h2>The network</h2>
        <p>
          Each hidden layer runs a linear step, batch normalisation, ReLU and{" "}
          {Math.round(config.dropout * 100)}% dropout. One head predicts a correction to the
          starting estimate. A second head learns how uncertain that forecast is and turns both into
          the four categories, so the category always agrees with the number. The forecast is the
          average of {config.ensemble_size} networks trained from different random starts, each with{" "}
          {summary.post_subscription.parameters_per_network.toLocaleString("en-IN")} parameters.
        </p>
      </section>

      <section className="section prose">
        <h2>The data</h2>
        {info.data_label === "real" ? (
          <p>
            {info.dataset_rows} mainboard IPOs with real issue terms, subscription figures and
            opening prices. The 2026 records come from NSE allotment notices and price files.
            Follow-on offers, REITs and InvITs were removed. P/E and debt figures are left out,
            because the only source found contained clear errors, and no growth figures were
            available.
          </p>
        ) : (
          <p>{info.dataset_rows} synthetic records. Results on them say nothing about real IPOs.</p>
        )}
        {metrics && (
          <div className="table-scroll">
            <table>
              <thead>
                <tr>
                  <th scope="col">Period</th>
                  <th scope="col">Issues opened</th>
                  <th scope="col" className="num">
                    IPOs
                  </th>
                  <th scope="col" className="num">
                    With GMP
                  </th>
                  <th scope="col" className="num">
                    Median gain
                  </th>
                </tr>
              </thead>
              <tbody>
                {(
                  [
                    ["Training", metrics.split.train],
                    ["Validation", metrics.split.validation],
                    ["Test", metrics.split.test],
                  ] as const
                ).map(([name, part]) => (
                  <tr key={name}>
                    <th scope="row">{name}</th>
                    <td>
                      {day(part.first_open_date)} to {day(part.last_open_date)}
                    </td>
                    <td className="num">{part.rows}</td>
                    <td className="num">{part.rows_with_gmp}</td>
                    <td className="num">{part.median_gain.toFixed(1)}%</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      <section className="section prose">
        <h2>Training</h2>
        <ul>
          <li>
            Loss: Huber loss for the gain plus {config.classification_weight} times cross-entropy
            for the category.
          </li>
          <li>
            Optimiser: AdamW with a learning rate of {config.learning_rate} that halves when
            validation stops improving. Training stops after {config.patience} epochs without
            progress and keeps the best epoch.
          </li>
          <li>
            Recent IPOs count more. An IPO that is {config.recency_half_life_years} years older has
            half the weight.
          </li>
          <li>
            Splits follow the calendar. Settings were chosen on periods ending in 2025, and 2026 was
            kept for the final test.
          </li>
          <li>
            The likely range is calibrated on the validation year with split conformal prediction.
          </li>
        </ul>
      </section>

      <section className="section">
        <h2>Features</h2>
        <p className="lead">
          Every feature uses only facts that were public at the time of the forecast. The listing
          price is never an input.
        </p>
        <div className="table-scroll">
          <table>
            <thead>
              <tr>
                <th scope="col">Feature</th>
                <th scope="col">Formula</th>
                <th scope="col">Meaning</th>
                <th scope="col">Used</th>
              </tr>
            </thead>
            <tbody>
              {after.features.map((feature) => {
                const early = scenarios.pre_subscription.features.some(
                  (item) => item.name === feature.name,
                );
                const dropped = feature.name in after.dropped_features;
                return (
                  <tr key={feature.name}>
                    <th scope="row">{feature.name.replaceAll("_", " ")}</th>
                    <td>{feature.formula}</td>
                    <td>{feature.description}</td>
                    <td style={{ whiteSpace: "nowrap" }}>
                      {dropped ? "No, data missing" : early ? "Before and after" : "After closing"}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      <section className="section">
        <h2>Categories</h2>
        <div className="table-scroll" style={{ maxWidth: "34rem" }}>
          <table>
            <thead>
              <tr>
                <th scope="col">Category</th>
                <th scope="col">Opening price against issue price</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(info.category_ranges).map(([name, range]) => (
                <tr key={name}>
                  <th scope="row">{name}</th>
                  <td>{range}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p>
          The limits are round numbers chosen for readability. A gain of 9.9% and one of 10.1% are
          practically the same, although they fall into different categories.
        </p>
      </section>

      <section className="section prose">
        <h2>Limits you should know</h2>
        <ul>
          <li>
            The dataset is small for deep learning. Simple methods come close, and reading the GMP
            alone is about as accurate.
          </li>
          <li>
            GMP is an unofficial price from an unregulated market. Trackers disagree, and it can be
            manipulated or change overnight.
          </li>
          <li>
            Markets change. Years with booms or crashes produce much larger errors than calm ones.
          </li>
          <li>SME issues, FPOs, REITs and InvITs are not covered.</li>
          <li>
            A forecast gain is not a profit you can expect. Popular issues are allotted by lottery,
            so most applicants receive few shares or none.
          </li>
        </ul>
        <p className="small">
          Model {info.version}, trained on {day(info.created_at)} with PyTorch{" "}
          {info.torch_version.split("+")[0]}. Data fingerprint {info.dataset_fingerprint}.
        </p>
      </section>
    </>
  );
}
