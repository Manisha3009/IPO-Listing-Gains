"use client";

import { useMemo, useState } from "react";
import type { Data } from "plotly.js";
import { useApi } from "@/lib/api";
import { COLORS, day, share, signed } from "@/lib/format";
import type { ModelMetrics, Scenario } from "@/lib/types";
import { Figure } from "./Figure";
import { PageHead } from "./PageHead";
import { Plot } from "./Plot";
import { Loading, Problem, SyntheticNotice } from "./States";

export function ModelPage() {
  const [scenario, setScenario] = useState<Scenario>("post_subscription");
  const { data, error, loading, retry } = useApi<ModelMetrics>(
    `/api/model/metrics?scenario=${scenario}`,
  );
  return (
    <>
      <PageHead title="Model results">
        Every number here comes from IPOs that opened after the training and validation periods
        ended.
      </PageHead>
      <div className="controls">
        <div className="field">
          <label htmlFor="scenario">Forecast made</label>
          <select
            id="scenario"
            value={scenario}
            onChange={(event) => setScenario(event.target.value as Scenario)}
          >
            <option value="post_subscription">After subscription closes</option>
            <option value="pre_subscription">Before subscription opens</option>
          </select>
        </div>
      </div>
      {error && <Problem error={error} retry={retry} />}
      {!data && loading && <Loading what="model results" />}
      {data && (
        <div className={loading ? "is-stale" : undefined}>
          <SyntheticNotice label={data.data_label} />
          <Results metrics={data} />
        </div>
      )}
    </>
  );
}

function Results({ metrics }: { metrics: ModelMetrics }) {
  const { test, split } = metrics;
  const after = metrics.scenario === "post_subscription";
  return (
    <>
      <section className="section">
        <h2>Test scores</h2>
        <p className="lead">
          {test.rows} IPOs that opened between {day(split.test.first_open_date)} and{" "}
          {day(split.test.last_open_date)}.
          {!after &&
            " Without demand figures the model is no better than guessing the historical median, so treat these forecasts as a base rate only."}
        </p>
        <dl className="facts">
          <div>
            <dt>Mean absolute error</dt>
            <dd>
              {test.regression.mae.toFixed(1)}
              <small>percentage points</small>
            </dd>
          </div>
          <div>
            <dt>RMSE</dt>
            <dd>
              {test.regression.rmse.toFixed(1)}
              <small>MSE {test.regression.mse.toFixed(0)}</small>
            </dd>
          </div>
          <div>
            <dt>R-squared</dt>
            <dd>
              {test.regression.r2.toFixed(2)}
              <small>1 is perfect, 0 equals the average</small>
            </dd>
          </div>
          <div>
            <dt>Right category</dt>
            <dd>
              {share(test.classification.accuracy)}
              <small>{share(test.classification.within_one_category)} within one category</small>
            </dd>
          </div>
          <div>
            <dt>Range held</dt>
            <dd>
              {share(test.interval.coverage)}
              <small>target {share(test.interval.target_coverage)}</small>
            </dd>
          </div>
        </dl>
        {test.regression_with_gmp && test.regression_without_gmp && (
          <p>
            With a known GMP the average miss was {test.regression_with_gmp.mae.toFixed(1)} points (
            {test.regression_with_gmp.rows} IPOs). Without one it was{" "}
            {test.regression_without_gmp.mae.toFixed(1)} points ({test.regression_without_gmp.rows}{" "}
            IPOs).
          </p>
        )}
      </section>
      <Baselines metrics={metrics} />
      <section className="section">
        <h2>Forecasts and outcomes</h2>
        <div className="figures">
          <ActualVsPredicted metrics={metrics} />
          <Importance metrics={metrics} />
        </div>
      </section>
      <Categories metrics={metrics} />
      <section className="section">
        <h2>Training and stability</h2>
        <div className="figures">
          <TrainingCurves metrics={metrics} />
          {metrics.walk_forward.length > 0 && <WalkForward metrics={metrics} />}
        </div>
      </section>
    </>
  );
}

function Baselines({ metrics }: { metrics: ModelMetrics }) {
  const rows = [
    { name: "Neural network", own: true, scores: metrics.test.regression },
    ...Object.entries(metrics.baselines.regression).map(([name, scores]) => ({
      name,
      own: false,
      scores,
    })),
  ].sort((a, b) => a.scores.mae - b.scores.mae);
  const anchor = metrics.baselines.regression["GMP anchor alone"];
  const best = rows[0];
  return (
    <section className="section">
      <h2>Compared with simpler methods</h2>
      <p className="lead">
        {anchor
          ? best.own
            ? "The network has the smallest average miss."
            : `On average miss, the network beats ridge regression and the random forest, but not the grey market premium itself (${metrics.test.regression.mae.toFixed(1)} against ${anchor.mae.toFixed(1)}). The GMP already carries most of the information.`
          : "No method finds much signal before subscription opens."}
      </p>
      <div className="table-scroll">
        <table>
          <thead>
            <tr>
              <th scope="col">Method</th>
              <th scope="col" className="num">
                MAE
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
              <th scope="col" className="num">
                Macro F1
              </th>
            </tr>
          </thead>
          <tbody>
            {rows.map(({ name, own, scores }) => {
              const category = own
                ? metrics.test.classification
                : metrics.baselines.classification[name];
              return (
                <tr key={name} className={own ? "row-strong" : undefined}>
                  <th scope="row">{name}</th>
                  <td className="num">{scores.mae.toFixed(2)}</td>
                  <td className="num">{scores.rmse.toFixed(2)}</td>
                  <td className="num">{scores.r2.toFixed(2).replace("-", "\u2212")}</td>
                  <td className="num">{category ? share(category.accuracy) : "n/a"}</td>
                  <td className="num">
                    {category ? category.f1_macro.toFixed(2) : "n/a"}
                  </td>
                </tr>
              );
            })}
            {Object.entries(metrics.baselines.classification)
              .filter(([name]) => !(name in metrics.baselines.regression))
              .map(([name, scores]) => (
                <tr key={name}>
                  <th scope="row">{name}</th>
                  <td className="num">n/a</td>
                  <td className="num">n/a</td>
                  <td className="num">n/a</td>
                  <td className="num">{share(scores.accuracy)}</td>
                  <td className="num">{scores.f1_macro.toFixed(2)}</td>
                </tr>
              ))}
          </tbody>
        </table>
      </div>
      {anchor && (
        <p className="small">
          “GMP anchor alone” uses the GMP as the forecast. If no GMP is known, it uses the level
          that subscription demand normally goes with.
        </p>
      )}
    </section>
  );
}

const PERCENT = { ticksuffix: "%" };

function ActualVsPredicted({ metrics }: { metrics: ModelMetrics }) {
  const rows = metrics.test_predictions;
  const { data, layout } = useMemo(() => {
    const all = rows.flatMap((row) => [row.actual, row.predicted]);
    const range = [Math.min(...all) - 5, Math.max(...all) + 5];
    const traces: Data[] = [
      {
        type: "scatter",
        mode: "lines",
        x: range,
        y: range,
        line: { color: COLORS.neutral, width: 1.5 },
        hoverinfo: "skip",
      },
      {
        type: "scatter",
        mode: "markers",
        x: rows.map((row) => row.predicted),
        y: rows.map((row) => row.actual),
        marker: { size: 9, color: COLORS.gain, opacity: 0.7, line: { color: "#FFFFFF", width: 1 } },
        customdata: rows.map(
          (row) =>
            `<b>${row.company_name}</b><br>Forecast ${signed(row.predicted)}<br>` +
            `Opened ${signed(row.actual)}<br>Range ${signed(row.low)} to ${signed(row.high)}`,
        ),
        hovertemplate: "%{customdata}<extra></extra>",
      },
    ];
    return {
      data: traces,
      layout: {
        hovermode: "closest" as const,
        xaxis: { ...PERCENT, title: { text: "Forecast gain" } },
        yaxis: { ...PERCENT, title: { text: "Actual gain" } },
      },
    };
  }, [rows]);
  return (
    <Figure
      title="Forecast against actual gain"
      note="Points on the line are perfect forecasts. Points above it opened higher than forecast."
      table={{
        head: ["Company", "Forecast", "Actual", "Low", "High"],
        rows: rows.map((row) => [
          row.company_name,
          signed(row.predicted),
          signed(row.actual),
          signed(row.low),
          signed(row.high),
        ]),
      }}
    >
      <Plot label="Scatter chart of forecast against actual gain" data={data} layout={layout} height={400} />
    </Figure>
  );
}

function Importance({ metrics }: { metrics: ModelMetrics }) {
  const rows = metrics.permutation_importance;
  const data = useMemo<Data[]>(
    () => [
      {
        type: "bar",
        orientation: "h",
        y: rows.map((row) => row.input),
        x: rows.map((row) => row.mae_increase),
        marker: { color: COLORS.gain },
        error_x: {
          type: "data",
          array: rows.map((row) => row.std),
          color: COLORS.soft,
          thickness: 1,
          width: 3,
        },
        hovertemplate: "<b>%{y}</b><br>%{x:.2f} points worse when shuffled<extra></extra>",
      },
    ],
    [rows],
  );
  return (
    <Figure
      title="What the model relies on"
      note="How much the average miss grows when one input is shuffled between IPOs. Issue price is shuffled together with the GMP."
      table={{
        head: ["Input", "Added miss (points)", "Spread"],
        rows: rows.map((row) => [row.input, row.mae_increase.toFixed(2), row.std.toFixed(2)]),
      }}
    >
      <Plot label="Bar chart of permutation importance" data={data} layout={IMPORTANCE_LAYOUT} height={400} />
    </Figure>
  );
}

const IMPORTANCE_LAYOUT = {
  xaxis: { title: { text: "Added miss in percentage points" } },
  yaxis: { showgrid: false, autorange: "reversed" as const },
};

function Categories({ metrics }: { metrics: ModelMetrics }) {
  const { labels, confusion_matrix: matrix, per_class: classes } = metrics.test.classification;
  const highest = Math.max(...matrix.flat(), 1);
  return (
    <section className="section">
      <h2>Performance categories</h2>
      <div className="figures">
        <figure className="figure">
          <figcaption>
            <h3>Confusion matrix</h3>
            <p>Rows are what happened, columns are what was forecast.</p>
          </figcaption>
          <div className="table-scroll">
            <table className="confusion">
              <thead>
                <tr>
                  <th scope="col">Actual</th>
                  {labels.map((label) => (
                    <th key={label} scope="col">
                      {label}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {matrix.map((row, rowIndex) => (
                  <tr key={labels[rowIndex]}>
                    <th scope="row">{labels[rowIndex]}</th>
                    {row.map((count, index) => {
                      const strength = count / highest;
                      return (
                        <td
                          key={index}
                          style={{
                            background: `rgb(46 125 82 / ${0.06 + strength * 0.94})`,
                            color: strength > 0.75 ? "#FFFFFF" : COLORS.ink,
                            fontWeight: rowIndex === index ? 600 : 400,
                          }}
                        >
                          {count}
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </figure>
        <figure className="figure">
          <figcaption>
            <h3>Precision, recall and F1</h3>
            <p>
              Macro averages: precision {metrics.test.classification.precision_macro.toFixed(2)},
              recall {metrics.test.classification.recall_macro.toFixed(2)}, F1{" "}
              {metrics.test.classification.f1_macro.toFixed(2)}.
            </p>
          </figcaption>
          <div className="table-scroll">
            <table>
              <thead>
                <tr>
                  <th scope="col">Category</th>
                  <th scope="col" className="num">
                    Precision
                  </th>
                  <th scope="col" className="num">
                    Recall
                  </th>
                  <th scope="col" className="num">
                    F1
                  </th>
                  <th scope="col" className="num">
                    IPOs
                  </th>
                </tr>
              </thead>
              <tbody>
                {classes.map((row) => (
                  <tr key={row.category}>
                    <th scope="row">{row.category}</th>
                    <td className="num">{row.precision.toFixed(2)}</td>
                    <td className="num">{row.recall.toFixed(2)}</td>
                    <td className="num">{row.f1.toFixed(2)}</td>
                    <td className="num">{row.support}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </figure>
      </div>
    </section>
  );
}

function TrainingCurves({ metrics }: { metrics: ModelMetrics }) {
  const [member, setMember] = useState(0);
  const curve = metrics.training_curves[Math.min(member, metrics.training_curves.length - 1)];
  const { data, layout } = useMemo(() => {
    const epochs = curve.epochs.map((row) => row.epoch);
    const traces: Data[] = [
      {
        type: "scatter",
        mode: "lines",
        name: "Training loss",
        x: epochs,
        y: curve.epochs.map((row) => row.train_loss),
        line: { color: COLORS.gain, width: 2 },
      },
      {
        type: "scatter",
        mode: "lines",
        name: "Validation loss",
        x: epochs,
        y: curve.epochs.map((row) => row.val_loss),
        line: { color: COLORS.loss, width: 2 },
      },
    ];
    return {
      data: traces,
      layout: {
        showlegend: true,
        hovermode: "x unified" as const,
        margin: { l: 8, r: 12, t: 36, b: 8 },
        xaxis: { title: { text: "Epoch" }, showgrid: false },
        yaxis: { title: { text: "Loss" } },
        shapes: [
          {
            type: "line" as const,
            x0: curve.best_epoch,
            x1: curve.best_epoch,
            y0: 0,
            y1: 1,
            yref: "paper" as const,
            line: { color: COLORS.neutral, width: 1 },
          },
        ],
        annotations: [
          {
            x: curve.best_epoch,
            y: 1,
            yref: "paper" as const,
            text: "best epoch",
            showarrow: false,
            xanchor: "left" as const,
            xshift: 5,
            yanchor: "top" as const,
            font: { color: COLORS.soft, size: 12 },
          },
        ],
      },
    };
  }, [curve]);
  return (
    <Figure
      title="Training and validation loss"
      note="Training loss is measured with dropout switched on, so it can sit above validation loss."
      table={{
        head: ["Epoch", "Training loss", "Validation loss"],
        rows: curve.epochs.map((row) => [row.epoch, row.train_loss, row.val_loss]),
      }}
    >
      <div className="field" style={{ maxWidth: "14rem" }}>
        <label htmlFor="member">Network</label>
        <select id="member" value={member} onChange={(e) => setMember(Number(e.target.value))}>
          {metrics.training_curves.map((item, index) => (
            <option key={item.member} value={index}>
              {item.member} of {metrics.training_curves.length}
            </option>
          ))}
        </select>
      </div>
      <Plot label="Line chart of training and validation loss" data={data} layout={layout} />
    </Figure>
  );
}

function WalkForward({ metrics }: { metrics: ModelMetrics }) {
  const rows = metrics.walk_forward;
  const data = useMemo<Data[]>(
    () => [
      {
        type: "bar",
        name: "Neural network",
        x: rows.map((row) => row.year),
        y: rows.map((row) => row.mae),
        marker: { color: COLORS.gain },
        hovertemplate: "%{y:.1f} points",
      },
      {
        type: "bar",
        name: "Past median",
        x: rows.map((row) => row.year),
        y: rows.map((row) => row.median_baseline_mae),
        marker: { color: "#C9CCC4" },
        hovertemplate: "%{y:.1f} points",
      },
    ],
    [rows],
  );
  return (
    <Figure
      title="Average miss, year by year"
      note="For each year the model is trained again on earlier years only. Booming years such as 2020 are the hardest."
      table={{
        head: ["Year", "IPOs", "Network MAE", "Median MAE", "R-squared"],
        rows: rows.map((row) => [
          row.year,
          row.ipos,
          row.mae.toFixed(1),
          row.median_baseline_mae.toFixed(1),
          row.r2.toFixed(2),
        ]),
      }}
    >
      <Plot label="Bar chart of the yearly error" data={data} layout={WALK_LAYOUT} height={400} />
    </Figure>
  );
}

const WALK_LAYOUT = {
  showlegend: true,
  barmode: "group" as const,
  bargroupgap: 0.08,
  hovermode: "x unified" as const,
  margin: { l: 8, r: 12, t: 36, b: 8 },
  xaxis: { dtick: 1, showgrid: false },
  yaxis: { title: { text: "Percentage points" } },
};
