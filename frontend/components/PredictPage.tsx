"use client";

import Link from "next/link";
import { useState } from "react";
import type { FormEvent, ReactNode } from "react";
import { ApiError, postJson } from "@/lib/api";
import { SECTORS, day, rupees, share, signed } from "@/lib/format";
import { savePrediction } from "@/lib/saved";
import type { Prediction, Scenario } from "@/lib/types";
import { CategoryTag } from "./Figure";
import { GainRuler } from "./GainRuler";
import { PageHead } from "./PageHead";
import { Problem, SyntheticNotice } from "./States";

type Values = Record<string, string>;

const EMPTY: Values = {
  company_name: "",
  sector: "",
  ipo_type: "Mainboard",
  issue_price: "",
  issue_size_cr: "",
  gmp: "",
  qib_subscription: "",
  nii_subscription: "",
  retail_subscription: "",
  market_sentiment: "Neutral",
  market_index_performance: "0",
  pe_ratio: "",
  revenue_growth: "",
  profit_growth: "",
  debt_to_equity: "",
};

const EXAMPLE: Values = {
  ...EMPTY,
  company_name: "Example Industries",
  sector: "Industrials & Capital Goods",
  issue_price: "250",
  issue_size_cr: "900",
  gmp: "45",
  qib_subscription: "62.5",
  nii_subscription: "38.2",
  retail_subscription: "9.4",
  market_index_performance: "1.2",
};

const NUMBERS = [
  "issue_price", "issue_size_cr", "gmp", "qib_subscription", "nii_subscription",
  "retail_subscription", "market_index_performance", "pe_ratio", "revenue_growth",
  "profit_growth", "debt_to_equity",
];
const AFTER_ONLY = ["gmp", "qib_subscription", "nii_subscription", "retail_subscription"];

const FIELD_NAMES: Record<string, string> = {
  pe_ratio: "P/E ratio",
  revenue_growth: "Revenue growth",
  profit_growth: "Profit growth",
  debt_to_equity: "Debt-to-equity",
  gmp: "GMP",
  qib_subscription: "QIB subscription",
  nii_subscription: "NII subscription",
  retail_subscription: "Retail subscription",
};

export function PredictPage() {
  const [scenario, setScenario] = useState<Scenario>("post_subscription");
  const [values, setValues] = useState<Values>(EMPTY);
  const [excludesAnchor, setExcludesAnchor] = useState(true);
  const [errors, setErrors] = useState<Record<string, string>>({});
  const [problem, setProblem] = useState<ApiError | null>(null);
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<Prediction | null>(null);
  const [saved, setSaved] = useState(false);
  const after = scenario === "post_subscription";

  const change = (name: string, value: string) => {
    setValues((current) => ({ ...current, [name]: value }));
    setErrors((current) => {
      const next = { ...current };
      delete next[name];
      return next;
    });
  };

  async function submit(event: FormEvent) {
    event.preventDefault();
    setBusy(true);
    setProblem(null);
    setErrors({});
    const body: Record<string, unknown> = {
      scenario,
      company_name: values.company_name,
      sector: values.sector,
      ipo_type: values.ipo_type,
      market_sentiment: values.market_sentiment,
      qib_excludes_anchor: excludesAnchor,
    };
    for (const name of NUMBERS) {
      if (!after && AFTER_ONLY.includes(name)) continue;
      if (values[name].trim() !== "") body[name] = Number(values[name]);
    }
    try {
      setResult(await postJson<Prediction>("/api/predict", body));
      setSaved(false);
    } catch (error) {
      if (error instanceof ApiError) {
        setErrors(Object.fromEntries(error.fields.map((item) => [item.field, item.message])));
        const general = error.fields.find((item) => !(item.field in EMPTY));
        setProblem(general ? new ApiError(general.message, error.status) : error);
      }
    } finally {
      setBusy(false);
    }
  }

  const number = (
    name: string,
    label: ReactNode,
    options: { hint?: string; required?: boolean; min?: number } = {},
  ) => (
    <Field name={name} label={label} hint={options.hint} error={errors[name]}>
      {(aria) => (
        <input
          {...aria}
          type="number"
          inputMode="decimal"
          step="any"
          min={options.min}
          required={options.required}
          value={values[name]}
          onChange={(event) => change(name, event.target.value)}
        />
      )}
    </Field>
  );

  return (
    <>
      <PageHead title="Forecast an IPO">
        Enter what is known about the issue today. You get a likely opening price and an honest
        range around it.
      </PageHead>
      <div className="predict">
        <form className="form" onSubmit={submit}>
          <fieldset>
            <legend>When are you asking?</legend>
            <div className="choice">
              <label>
                <input
                  type="radio"
                  name="scenario"
                  checked={after}
                  onChange={() => setScenario("post_subscription")}
                />
                <span>
                  <strong>After subscription closed</strong>
                  <span className="hint">Uses subscription figures and the GMP</span>
                </span>
              </label>
              <label>
                <input
                  type="radio"
                  name="scenario"
                  checked={!after}
                  onChange={() => setScenario("pre_subscription")}
                />
                <span>
                  <strong>Before subscription opens</strong>
                  <span className="hint">Only a rough base rate, see the test results</span>
                </span>
              </label>
            </div>
          </fieldset>

          <fieldset>
            <legend>The issue</legend>
            <Field name="company_name" label="Company name" error={errors.company_name}>
              {(aria) => (
                <input
                  {...aria}
                  required
                  minLength={2}
                  maxLength={120}
                  autoComplete="off"
                  value={values.company_name}
                  onChange={(event) => change("company_name", event.target.value)}
                />
              )}
            </Field>
            <Field name="sector" label="Sector" error={errors.sector}>
              {(aria) => (
                <select
                  {...aria}
                  required
                  value={values.sector}
                  onChange={(event) => change("sector", event.target.value)}
                >
                  <option value="">Choose a sector</option>
                  {SECTORS.map((sector) => (
                    <option key={sector}>{sector}</option>
                  ))}
                </select>
              )}
            </Field>
            <Field name="ipo_type" label="IPO type" error={errors.ipo_type}>
              {(aria) => (
                <select
                  {...aria}
                  value={values.ipo_type}
                  onChange={(event) => change("ipo_type", event.target.value)}
                >
                  <option>Mainboard</option>
                  <option>SME</option>
                </select>
              )}
            </Field>
            <div className="pair">
              {number("issue_price", "Issue price (₹)", { required: true, min: 1 })}
              {number("issue_size_cr", "Issue size (₹ crore)", { required: true, min: 1 })}
            </div>
          </fieldset>

          {after && (
            <fieldset>
              <legend>Demand</legend>
              {number("gmp", "Grey market premium (₹)", {
                hint: "The latest GMP per share. Leave it empty if you do not know it.",
              })}
              <div className="pair">
                {number("qib_subscription", "QIB (times)", { required: true, min: 0 })}
                {number("nii_subscription", "NII (times)", { required: true, min: 0 })}
              </div>
              {number("retail_subscription", "Retail (times)", { required: true, min: 0 })}
              <label className="check">
                <input
                  type="checkbox"
                  checked={excludesAnchor}
                  onChange={(event) => setExcludesAnchor(event.target.checked)}
                />
                <span>
                  The QIB figure leaves out anchor investors
                  <span className="hint"> (true for most IPO websites)</span>
                </span>
              </label>
            </fieldset>
          )}

          <fieldset>
            <legend>The market</legend>
            {number("market_index_performance", "Nifty 50 over the last 30 days (%)", {
              required: true,
            })}
            <Field
              name="market_sentiment"
              label="Market sentiment"
              hint="Bullish: up more than 2% and above its 50-day average. Bearish: the opposite."
              error={errors.market_sentiment}
            >
              {(aria) => (
                <select
                  {...aria}
                  value={values.market_sentiment}
                  onChange={(event) => change("market_sentiment", event.target.value)}
                >
                  <option>Bullish</option>
                  <option>Neutral</option>
                  <option>Bearish</option>
                </select>
              )}
            </Field>
          </fieldset>

          <details className="values">
            <summary>Company financials (stored, not used yet)</summary>
            <p className="small" style={{ margin: "0.6rem 0 1rem" }}>
              No reliable history was available for these four values, so the current model ignores
              them. They become active when it is retrained with data that contains them.
            </p>
            <fieldset>
              <div className="pair">
                {number("pe_ratio", "P/E ratio")}
                {number("debt_to_equity", "Debt-to-equity", { min: 0 })}
              </div>
              <div className="pair">
                {number("revenue_growth", "Revenue growth (%)")}
                {number("profit_growth", "Profit growth (%)")}
              </div>
            </fieldset>
          </details>

          {problem && <Problem error={problem} />}
          <div className="actions">
            <button type="submit" className="button" disabled={busy}>
              {busy ? "Forecasting" : "Forecast listing price"}
            </button>
            <button
              type="button"
              className="button-quiet"
              onClick={() => {
                setValues(EXAMPLE);
                setErrors({});
              }}
            >
              Fill in example values
            </button>
          </div>
        </form>

        <div aria-live="polite" aria-busy={busy}>
          {result ? (
            <Result
              result={result}
              stale={busy}
              saved={saved}
              onSave={() => setSaved(savePrediction(result))}
            />
          ) : (
            <div className="result-empty">
              <h2>Your forecast appears here</h2>
              <p>
                It shows the likely opening price, the range that held about 8 of 10 test IPOs, and
                anything in your entries that makes the forecast less reliable.
              </p>
            </div>
          )}
        </div>
      </div>
    </>
  );
}

interface AriaProps {
  id: string;
  name: string;
  "aria-invalid"?: true;
  "aria-describedby"?: string;
}

function Field({
  name,
  label,
  hint,
  error,
  children,
}: {
  name: string;
  label: ReactNode;
  hint?: string;
  error?: string;
  children: (aria: AriaProps) => ReactNode;
}) {
  const described = [hint && `${name}-hint`, error && `${name}-error`].filter(Boolean).join(" ");
  return (
    <div className="field">
      <label htmlFor={name}>{label}</label>
      {children({
        id: name,
        name,
        "aria-invalid": error ? true : undefined,
        "aria-describedby": described || undefined,
      })}
      {hint && (
        <span className="hint" id={`${name}-hint`}>
          {hint}
        </span>
      )}
      {error && (
        <span className="field-error" id={`${name}-error`}>
          {error}
        </span>
      )}
    </div>
  );
}

function Result({
  result,
  stale,
  saved,
  onSave,
}: {
  result: Prediction;
  stale: boolean;
  saved: boolean;
  onSave: () => void;
}) {
  const { validation, interval } = result;
  const after = result.scenario === "post_subscription";
  return (
    <section className={stale ? "result is-stale" : "result"} aria-label="Forecast">
      <h2>{result.company_name}</h2>
      <SyntheticNotice label={result.training_data} />
      <div>
        <p className="result-number">{rupees(result.estimated_listing_price)}</p>
        <p className="result-line" style={{ marginTop: "0.75rem" }}>
          Estimated listing price, {signed(result.predicted_gain_pct)} against the issue price of{" "}
          {rupees(result.issue_price)}. <CategoryTag category={result.category} />
        </p>
      </div>
      <GainRuler
        gain={result.predicted_gain_pct}
        low={interval.low_pct}
        high={interval.high_pct}
        issuePrice={result.issue_price}
        reference={after ? result.starting_estimate_pct : undefined}
        referenceLabel="Level implied by GMP or demand"
      />
      <p>
        Similar test forecasts missed by {result.typical_error_pct.toFixed(1)} percentage points on
        average. The range is set so that about {share(interval.level)} of listings fall inside it.
      </p>
      {validation.warnings.length > 0 && (
        <ul className="warnings">
          {validation.warnings.map((warning) => (
            <li key={warning}>{warning}</li>
          ))}
        </ul>
      )}
      {validation.ignored_inputs.length > 0 && (
        <p className="small">
          Not used by the model:{" "}
          {validation.ignored_inputs
            .map((item) => FIELD_NAMES[item.field] ?? item.field)
            .join(", ")}
          .
        </p>
      )}
      <div className="actions">
        <button type="button" className="button-quiet" onClick={onSave} disabled={saved}>
          {saved ? "Saved in this browser" : "Save for comparison"}
        </button>
        {saved && (
          <Link className="button-quiet" href="/compare">
            Compare IPOs
          </Link>
        )}
      </div>
      <p className="small">
        Input check: {validation.status === "valid" ? "passed" : "passed with notes"}. Model{" "}
        {result.model_version}, with listing history up to {day(result.context_as_of)}.{" "}
        {result.disclaimer}
      </p>
    </section>
  );
}
