/** Input checks and the response of POST /api/predict, as in the FastAPI backend. */
import metricsJson from "./data/metrics.json" with { type: "json" };
import rules from "./data/rules.json" with { type: "json" };
import { MODEL, expand, forecast } from "./engine.ts";
import type { ModelInputs } from "./engine.ts";
import type { ModelMetrics, Prediction, Scenario } from "../types.ts";

export interface FieldProblem {
  field: string;
  message: string;
}

const METRICS = metricsJson as unknown as Record<Scenario, ModelMetrics>;

/** Allowed ranges. Keep them equal to backend/schemas/ipo_schema.py. */
const NUMBERS: Record<string, { min: number; max: number; required?: boolean }> = {
  issue_price: { min: 1, max: 50_000, required: true },
  issue_size_cr: { min: 1, max: 100_000, required: true },
  gmp: { min: -5_000, max: 50_000 },
  qib_subscription: { min: 0, max: 2_000 },
  nii_subscription: { min: 0, max: 5_000 },
  retail_subscription: { min: 0, max: 5_000 },
  pe_ratio: { min: -1_000, max: 2_000 },
  revenue_growth: { min: -100, max: 5_000 },
  profit_growth: { min: -10_000, max: 10_000 },
  debt_to_equity: { min: 0, max: 250 },
  market_index_performance: { min: -60, max: 60 },
};
const CHOICES: Record<string, { allowed: string[]; fallback?: string }> = {
  scenario: { allowed: ["post_subscription", "pre_subscription"], fallback: "post_subscription" },
  sector: { allowed: rules.sectors },
  ipo_type: { allowed: rules.ipo_types, fallback: "Mainboard" },
  market_sentiment: { allowed: rules.sentiments, fallback: "Neutral" },
};
const KNOWN = new Set([
  ...Object.keys(NUMBERS), ...Object.keys(CHOICES), "company_name", "qib_excludes_anchor",
]);
const DEMAND = ["qib_subscription", "nii_subscription", "retail_subscription"];

export interface CheckedRequest {
  scenario: Scenario;
  company_name: string;
  ipo_type: string;
  qib_excludes_anchor: boolean;
  numbers: Record<string, number | null>;
  inputs: ModelInputs;
}

export function checkRequest(body: unknown): CheckedRequest | FieldProblem[] {
  if (typeof body !== "object" || body === null || Array.isArray(body)) {
    return [{ field: "request", message: "Send the values as a JSON object" }];
  }
  const values = body as Record<string, unknown>;
  const problems: FieldProblem[] = [];
  const add = (field: string, message: string) => problems.push({ field, message });

  for (const key of Object.keys(values)) {
    if (!KNOWN.has(key)) add(key.slice(0, 60), "This field is not known");
  }
  const name =
    typeof values.company_name === "string"
      ? values.company_name.trim().replace(/\s+/g, " ")
      : "";
  if (name.length < 2 || name.length > 120 || /\p{C}/u.test(name)) {
    add("company_name", "Enter a readable company name with 2 to 120 characters");
  }
  const choices: Record<string, string> = {};
  for (const [field, { allowed, fallback }] of Object.entries(CHOICES)) {
    const value = values[field] ?? fallback;
    if (typeof value === "string" && allowed.includes(value)) choices[field] = value;
    else add(field, value === undefined ? "This value is required" : "Choose a listed value");
  }
  const numbers: Record<string, number | null> = {};
  for (const [field, { min, max, required }] of Object.entries(NUMBERS)) {
    const value = values[field] ?? null;
    if (value === null) {
      if (required) add(field, "This value is required");
      numbers[field] = field === "market_index_performance" ? 0 : null;
    } else if (typeof value !== "number" || !Number.isFinite(value)) {
      add(field, "Enter a number");
    } else if (value < min || value > max) {
      add(field, `Enter a number from ${readable(min)} to ${readable(max)}`);
    } else {
      numbers[field] = value;
    }
  }
  const anchor = values.qib_excludes_anchor ?? true;
  if (typeof anchor !== "boolean") add("qib_excludes_anchor", "Use true or false");

  if (problems.length === 0 && choices.scenario === "post_subscription") {
    const missing = DEMAND.filter((field) => numbers[field] === null);
    for (const field of missing) add(field, "Needed for a forecast after subscription");
    if (numbers.gmp !== null && numbers.gmp <= -(numbers.issue_price as number)) {
      add("gmp", "GMP cannot be lower than minus the issue price");
    }
  }
  if (problems.length > 0) return problems;
  return {
    scenario: choices.scenario as Scenario,
    company_name: name,
    ipo_type: choices.ipo_type,
    qib_excludes_anchor: anchor as boolean,
    numbers,
    inputs: {
      sector: choices.sector,
      issue_price: numbers.issue_price as number,
      issue_size_cr: numbers.issue_size_cr as number,
      gmp: numbers.gmp,
      qib_subscription: numbers.qib_subscription,
      nii_subscription: numbers.nii_subscription,
      retail_subscription: numbers.retail_subscription,
      market_sentiment: choices.market_sentiment,
      market_index_performance: numbers.market_index_performance as number,
    },
  };
}

/** 60,000 instead of 6e+04. */
export function readable(value: number): string {
  const digits = Math.abs(value) >= 100 || Number.isInteger(value) ? 0 : 2;
  return value.toLocaleString("en-US", {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });
}

function review(request: CheckedRequest): Prediction["validation"] {
  const { scenario, numbers, inputs } = request;
  const model = MODEL.scenarios[scenario];
  const warnings: string[] = [];
  const ignored: { field: string; reason: string }[] = [];

  if (scenario === "pre_subscription") {
    for (const field of MODEL.post_only) {
      if (numbers[field] !== null) {
        ignored.push({ field, reason: "not known before subscription opens" });
      }
    }
    warnings.push(
      "Before subscription opens, this model did no better on 2026 IPOs than always " +
        "guessing the historical median. Treat the result as a rough base rate.",
    );
  } else if (numbers.gmp === null) {
    warnings.push(
      "No GMP was given, so its level was estimated from subscription demand. " +
        "Forecasts without a GMP have been clearly less accurate.",
    );
  }
  for (const [field, reason] of Object.entries(model.unused_inputs)) {
    if (!MODEL.post_only.includes(field) && (numbers[field] ?? null) !== null) {
      ignored.push({ field, reason: `no reliable training data (${reason})` });
    }
  }
  if (request.ipo_type === "SME") {
    warnings.push("The model was trained on mainboard IPOs only. SME results are untested.");
  }

  const { numeric, lower, upper } = model.preprocessor;
  const outside = (
    feature: string,
    label: string,
    value: number,
    inverse: (limit: number) => number,
  ) => {
    const index = numeric.indexOf(feature);
    if (index < 0) return;
    const [low, high] = [inverse(lower[index]), inverse(upper[index])];
    if (value < low || value > high) {
      warnings.push(
        `${label} of ${readable(value)} is outside the usual training range ` +
          `(${readable(low)} to ${readable(high)}), so the forecast is less reliable.`,
      );
    }
  };
  outside("log_issue_price", "Issue price", inputs.issue_price, Math.exp);
  outside("log_issue_size", "Issue size", inputs.issue_size_cr, Math.exp);
  if (scenario === "post_subscription" && numbers.gmp !== null) {
    const ratio = (100 * numbers.gmp) / inputs.issue_price;
    outside("gmp_score", "GMP as % of issue price", ratio, expand);
  }
  const status = warnings.length || ignored.length ? "valid_with_warnings" : "valid";
  return { status, warnings, ignored_inputs: ignored };
}

const round = (value: number) => Math.round(value * 100) / 100;

export function predict(request: CheckedRequest): Prediction {
  const { scenario, inputs, numbers } = request;
  const model = MODEL.scenarios[scenario];
  const result = forecast(inputs, scenario, request.qib_excludes_anchor);
  const test = METRICS[scenario].test;
  const similar =
    scenario === "post_subscription"
      ? numbers.gmp === null
        ? test.regression_without_gmp
        : test.regression_with_gmp
      : undefined;
  const price = inputs.issue_price;
  const gain = round(result.gain);
  return {
    prediction_id: crypto.randomUUID(),
    company_name: request.company_name,
    scenario,
    predicted_gain_pct: gain,
    issue_price: price,
    estimated_listing_price: round(price * (1 + gain / 100)),
    category: result.category,
    category_ranges: MODEL.category_ranges,
    interval: {
      level: model.interval_level,
      low_pct: round(result.low),
      high_pct: round(result.high),
      low_price: round(price * (1 + result.low / 100)),
      high_price: round(price * (1 + result.high / 100)),
      method: "Split conformal interval calibrated on the validation year",
    },
    starting_estimate_pct: round(result.startingEstimate),
    typical_error_pct: round((similar ?? test.regression).mae),
    model_version: MODEL.version,
    training_data: MODEL.data_label,
    context_as_of: model.context.as_of,
    validation: review(request),
    disclaimer: MODEL.disclaimer,
  };
}
