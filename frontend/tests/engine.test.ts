/** The built-in API must give the same answers as the PyTorch model. Run: npm test */
import assert from "node:assert/strict";
import { test } from "node:test";
import cases from "./parity.json" with { type: "json" };
import { forecast } from "../lib/server/engine.ts";
import type { ModelInputs } from "../lib/server/engine.ts";
import { checkRequest, predict } from "../lib/server/predict.ts";
import type { CheckedRequest } from "../lib/server/predict.ts";
import type { Scenario } from "../lib/types.ts";

const VALID = {
  scenario: "post_subscription",
  company_name: "Example Industries",
  sector: "Industrials & Capital Goods",
  issue_price: 250,
  issue_size_cr: 900,
  gmp: 45,
  qib_subscription: 62.5,
  nii_subscription: 38.2,
  retail_subscription: 9.4,
  market_sentiment: "Neutral",
  market_index_performance: 1.2,
};
const checked = (change: object) => {
  const result = checkRequest({ ...VALID, ...change });
  assert.ok(!Array.isArray(result), JSON.stringify(result));
  return result as CheckedRequest;
};
const fields = (change: object) => {
  const result = checkRequest({ ...VALID, ...change });
  return Array.isArray(result) ? result.map((item) => item.field) : [];
};

test("forecasts match PyTorch for every exported case", () => {
  assert.ok(cases.length >= 100);
  for (const item of cases) {
    const result = forecast(
      item.inputs as ModelInputs,
      item.scenario as Scenario,
      item.qib_excludes_anchor,
    );
    const pairs: [number, number][] = [
      [result.gain, item.expected.predicted_gain_pct],
      [result.low, item.expected.low_pct],
      [result.high, item.expected.high_pct],
      [result.startingEstimate, item.expected.starting_estimate_pct],
    ];
    for (const [ours, theirs] of pairs) {
      assert.ok(Math.abs(ours - theirs) <= 1e-4 * Math.max(1, Math.abs(theirs)), `${ours} ${theirs}`);
    }
    assert.equal(result.category, item.expected.category);
  }
});

test("price formula and range agree with the forecast", () => {
  const result = predict(checked({}));
  const price = 250 * (1 + result.predicted_gain_pct / 100);
  assert.ok(Math.abs(result.estimated_listing_price - price) < 0.01);
  assert.ok(result.interval.low_pct < result.predicted_gain_pct);
  assert.ok(result.interval.high_pct > result.predicted_gain_pct);
  assert.equal(result.validation.status, "valid");
});

test("the early scenario ignores later information and says so", () => {
  const early = { scenario: "pre_subscription" };
  const withGmp = predict(checked(early));
  const without = predict(
    checked({ ...early, gmp: null, qib_subscription: null, nii_subscription: null,
      retail_subscription: null }),
  );
  assert.equal(withGmp.predicted_gain_pct, without.predicted_gain_pct);
  assert.ok(withGmp.validation.ignored_inputs.some((item) => item.field === "gmp"));
});

test("unused financials and unusual values are reported", () => {
  const { validation } = predict(checked({ pe_ratio: 20, issue_size_cr: 60_000 }));
  assert.deepEqual(validation.ignored_inputs.map((item) => item.field), ["pe_ratio"]);
  assert.match(validation.warnings[0], /60,000/);
});

test("invalid inputs are rejected with the right field", () => {
  assert.deepEqual(fields({ issue_price: 0 }), ["issue_price"]);
  assert.deepEqual(fields({ issue_price: "250" }), ["issue_price"]);
  assert.deepEqual(fields({ issue_price: Infinity }), ["issue_price"]);
  assert.deepEqual(fields({ sector: "Space Travel" }), ["sector"]);
  assert.deepEqual(fields({ sector: "toString" }), ["sector"]);
  assert.deepEqual(fields({ company_name: " " }), ["company_name"]);
  assert.deepEqual(fields({ qib_subscription: null }), ["qib_subscription"]);
  assert.deepEqual(fields({ gmp: -400 }), ["gmp"]);
  assert.deepEqual(fields({ actual_listing_price: 400 }), ["actual_listing_price"]);
  assert.ok(Array.isArray(checkRequest([1])));
  assert.ok(Array.isArray(checkRequest(null)));
});
