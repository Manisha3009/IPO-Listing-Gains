/**
 * Runs the trained PyTorch ensemble in TypeScript.
 *
 * Training happens in Python. scripts/export_vercel.py writes the weights and the
 * preprocessing settings to data/model.json, and this file repeats the forward pass of
 * src/models/model.py step by step. tests/engine.test.ts compares it with PyTorch.
 */
import modelJson from "./data/model.json" with { type: "json" };
import type { Category, Scenario } from "../types.ts";

export interface ModelInputs {
  sector: string;
  issue_price: number;
  issue_size_cr: number;
  gmp?: number | null;
  qib_subscription?: number | null;
  nii_subscription?: number | null;
  retail_subscription?: number | null;
  market_sentiment: string;
  market_index_performance: number;
}

interface Block {
  weight: number[][];
  bias: number[];
  gamma: number[];
  beta: number[];
  mean: number[];
  variance: number[];
}

interface Head {
  weight: number[];
  bias: number;
}

interface ScenarioModel {
  scale: number;
  interval_factor: number;
  interval_level: number;
  anchor: {
    kind: string;
    constant: number;
    intercept: number;
    coefficients: Record<string, number>;
    medians: Record<string, number>;
  };
  preprocessor: {
    numeric: string[];
    lower: number[];
    upper: number[];
    medians: number[];
    means: number[];
    scales: number[];
    indicators: string[];
    sectors: string[];
  };
  context: {
    as_of: string;
    recent_ipo_gain: number;
    sector_recent_gain: Record<string, number>;
  };
  unused_inputs: Record<string, string>;
  members: { blocks: Block[]; gain: Head; sigma: Head }[];
}

export const MODEL = modelJson as unknown as {
  version: string;
  data_label: string;
  categories: Category[];
  category_bounds: number[];
  category_ranges: Record<Category, string>;
  disclaimer: string;
  post_only: string[];
  scenarios: Record<Scenario, ScenarioModel>;
};

const KNEE = 20;
const BATCH_NORM_EPSILON = 1e-5;
const MIN_SIGMA = 0.05;
const SENTIMENT: Record<string, number> = { Bearish: -1, Neutral: 0, Bullish: 1 };
const WEIGHTS = { qib: 0.5, nii: 0.15, retail: 0.35 };

const compress = (percent: number) => Math.asinh(percent / KNEE);
export const expand = (value: number) => Math.sinh(value) * KNEE;
const logOrMissing = (value: number | null | undefined) =>
  value === null || value === undefined ? NaN : Math.log1p(value);
const dot = (a: number[], b: number[]) => a.reduce((sum, value, i) => sum + value * b[i], 0);
const average = (values: number[]) => values.reduce((a, b) => a + b, 0) / values.length;

/** Published QIB figures leave out anchor investors, the training data includes them. */
export const qibIncludingAnchor = (qib: number, anchorShare = 0.6) =>
  (1 - anchorShare) * qib + anchorShare;

/** The formulas of src/features/feature_engineering.py. NaN means missing. */
function computeFeatures(inputs: ModelInputs, scenario: Scenario): Record<string, number> {
  const { context } = MODEL.scenarios[scenario];
  const features: Record<string, number> = {
    log_issue_price: Math.log(inputs.issue_price),
    log_issue_size: Math.log(inputs.issue_size_cr),
    market_momentum: inputs.market_index_performance,
    market_sentiment_score: SENTIMENT[inputs.market_sentiment] ?? NaN,
    recent_ipo_gain: context.recent_ipo_gain,
    sector_recent_gain: context.sector_recent_gain[inputs.sector] ?? context.recent_ipo_gain,
  };
  if (scenario === "post_subscription") {
    const qib = logOrMissing(inputs.qib_subscription);
    const nii = logOrMissing(inputs.nii_subscription);
    const retail = logOrMissing(inputs.retail_subscription);
    const hasGmp = inputs.gmp !== null && inputs.gmp !== undefined;
    Object.assign(features, {
      gmp_score: hasGmp ? compress((100 * (inputs.gmp as number)) / inputs.issue_price) : NaN,
      gmp_available: hasGmp ? 1 : 0,
      qib_demand: qib,
      nii_demand: nii,
      retail_demand_score: retail,
      institutional_demand_score:
        (WEIGHTS.qib * qib + WEIGHTS.nii * nii) / (WEIGHTS.qib + WEIGHTS.nii),
      subscription_demand_score:
        WEIGHTS.qib * qib + WEIGHTS.nii * nii + WEIGHTS.retail * retail,
    });
  }
  return features;
}

/** Fill a missing GMP from subscription demand and return the starting estimate. */
function applyAnchor(features: Record<string, number>, { anchor }: ScenarioModel): number {
  if (anchor.kind !== "gmp") return anchor.constant;
  if (Number.isNaN(features.gmp_score)) {
    features.gmp_score = Object.entries(anchor.coefficients).reduce((sum, [name, weight]) => {
      const value = Number.isNaN(features[name]) ? anchor.medians[name] : features[name];
      return sum + weight * value;
    }, anchor.intercept);
  }
  return features.gmp_score;
}

/** Cap, fill, scale and encode exactly as in src/data/preprocessing.py. */
function preprocess(
  features: Record<string, number>,
  sector: string,
  { preprocessor: p }: ScenarioModel,
): number[] {
  const numeric = p.numeric.map((name, i) => {
    const value = features[name];
    const filled = Number.isNaN(value)
      ? p.medians[i]
      : Math.min(Math.max(value, p.lower[i]), p.upper[i]);
    return (filled - p.means[i]) / p.scales[i];
  });
  const flags = p.indicators.map((name) => (Number.isNaN(features[name]) ? 1 : 0));
  const sectors = p.sectors.map((name) => (name === sector ? 1 : 0));
  return [...numeric, ...flags, ...sectors];
}

/** Linear, batch normalisation with stored statistics, ReLU. Dropout is off. */
function runBlock(x: number[], block: Block): number[] {
  return block.bias.map((bias, unit) => {
    const linear = dot(block.weight[unit], x) + bias;
    const normalised =
      (linear - block.mean[unit]) / Math.sqrt(block.variance[unit] + BATCH_NORM_EPSILON);
    return Math.max(0, normalised * block.gamma[unit] + block.beta[unit]);
  });
}

export interface Forecast {
  gain: number;
  low: number;
  high: number;
  startingEstimate: number;
  category: Category;
}

export function forecast(
  inputs: ModelInputs,
  scenario: Scenario,
  qibExcludesAnchor = true,
): Forecast {
  const model = MODEL.scenarios[scenario];
  const row = { ...inputs };
  if (qibExcludesAnchor && row.qib_subscription !== null && row.qib_subscription !== undefined) {
    row.qib_subscription = qibIncludingAnchor(row.qib_subscription);
  }
  const features = computeFeatures(row, scenario);
  const anchor = applyAnchor(features, model);
  const x = preprocess(features, row.sector, model);

  const outputs = model.members.map((member) => {
    const hidden = member.blocks.reduce(runBlock, x);
    const level =
      anchor / model.scale + dot(member.gain.weight, hidden) + member.gain.bias;
    const raw = dot(member.sigma.weight, hidden) + member.sigma.bias + 0.5;
    return { level, sigma: Math.log1p(Math.exp(raw)) + MIN_SIGMA };
  });
  const level = average(outputs.map((output) => output.level));
  const reach = model.interval_factor * average(outputs.map((output) => output.sigma));
  const gain = expand(level * model.scale);
  return {
    gain,
    low: Math.max(expand((level - reach) * model.scale), -100),
    high: expand((level + reach) * model.scale),
    startingEstimate: expand(anchor),
    category: MODEL.categories[MODEL.category_bounds.filter((bound) => gain >= bound).length],
  };
}
