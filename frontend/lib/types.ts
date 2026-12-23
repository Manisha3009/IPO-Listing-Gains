export type Scenario = "pre_subscription" | "post_subscription";
export type Category = "Potential Loss" | "Low Gain" | "Moderate Gain" | "Strong Gain";

export interface NamedGain {
  company_name: string;
  gain_pct: number;
  listing_date: string;
}

export interface ModelSummary {
  test_mae: number;
  test_rmse: number;
  test_r2: number;
  test_accuracy: number;
  test_f1_macro: number;
  interval_coverage: number;
  parameters_per_network: number;
  inputs_after_encoding: number;
}

export interface Overview {
  total_ipos: number;
  average_gain: number;
  median_gain: number;
  positive_share: number;
  highest: NamedGain;
  lowest: NamedGain;
  first_listing: string;
  last_listing: string;
  category_counts: Record<Category, number>;
  data_label: "real" | "synthetic" | "mixed" | "empty";
  recent: {
    id: number;
    company_name: string;
    sector: string | null;
    listing_date: string;
    issue_price: number;
    actual_listing_price: number;
    actual_listing_gain_pct: number;
    category: Category;
  }[];
  model?: { version: string; data_label: string; summary: Record<Scenario, ModelSummary> };
}

export interface GroupSummary {
  ipos: number;
  average_gain: number;
  median_gain: number;
  positive_share: number;
}

export interface Trends {
  yearly: (GroupSummary & { year: number })[];
  monthly: (GroupSummary & { month: string })[];
  issue_size: (GroupSummary & { size: string })[];
}

export type SectorSummary = GroupSummary & { sector: string };

export interface DemandPoint {
  company_name: string;
  sector: string | null;
  listing_date: string;
  issue_size_cr: number;
  qib_subscription: number | null;
  nii_subscription: number | null;
  retail_subscription: number | null;
  total_subscription: number | null;
  gmp_pct: number | null;
  actual_listing_gain_pct: number;
}

export interface Ipo {
  id: number;
  company_name: string;
  symbol: string | null;
  sector: string | null;
  issue_price: number;
  issue_size_cr: number;
  gmp: number | null;
  qib_subscription: number | null;
  nii_subscription: number | null;
  retail_subscription: number | null;
  total_subscription: number | null;
  market_sentiment: string | null;
  market_index_performance: number | null;
  open_date: string | null;
  listing_date: string;
  actual_listing_price: number | null;
  actual_listing_gain_pct: number | null;
  listing_close_price: number | null;
}

export interface IpoPage {
  items: Ipo[];
  total: number;
  page: number;
  page_size: number;
}

export interface Prediction {
  prediction_id: string;
  company_name: string;
  scenario: Scenario;
  predicted_gain_pct: number;
  issue_price: number;
  estimated_listing_price: number;
  category: Category;
  category_ranges: Record<Category, string>;
  interval: {
    level: number;
    low_pct: number;
    high_pct: number;
    low_price: number;
    high_price: number;
    method: string;
  };
  starting_estimate_pct: number;
  typical_error_pct: number;
  model_version: string;
  training_data: string;
  context_as_of: string;
  validation: {
    status: "valid" | "valid_with_warnings";
    warnings: string[];
    ignored_inputs: { field: string; reason: string }[];
  };
  disclaimer: string;
}

export interface RegressionScores {
  mae: number;
  mse: number;
  rmse: number;
  r2: number;
  direction_accuracy: number;
  rows?: number;
}

export interface ClassificationScores {
  accuracy: number;
  precision_macro: number;
  recall_macro: number;
  f1_macro: number;
}

export interface SplitPart {
  rows: number;
  first_open_date: string;
  last_open_date: string;
  average_gain: number;
  median_gain: number;
  rows_with_gmp: number;
}

export interface ModelMetrics {
  version: string;
  scenario: Scenario;
  data_label: string;
  split: { train: SplitPart; validation: SplitPart; test: SplitPart };
  test: {
    rows: number;
    regression: RegressionScores;
    regression_with_gmp?: RegressionScores;
    regression_without_gmp?: RegressionScores;
    classification: ClassificationScores & {
      within_one_category: number;
      per_class: {
        category: Category;
        precision: number;
        recall: number;
        f1: number;
        support: number;
      }[];
      confusion_matrix: number[][];
      labels: Category[];
    };
    interval: { target_coverage: number; coverage: number; mean_width: number };
  };
  baselines: {
    regression: Record<string, RegressionScores>;
    classification: Record<string, ClassificationScores>;
  };
  permutation_importance: { input: string; mae_increase: number; std: number }[];
  walk_forward: {
    year: number;
    ipos: number;
    mae: number;
    r2: number;
    median_baseline_mae: number;
    average_gain: number;
  }[];
  test_predictions: {
    company_name: string;
    listing_date: string;
    actual: number;
    predicted: number;
    low: number;
    high: number;
  }[];
  training_curves: {
    member: number;
    best_epoch: number;
    epochs: { epoch: number; train_loss: number; val_loss: number }[];
  }[];
}

export interface FeatureInfo {
  name: string;
  group: string;
  formula: string;
  description: string;
  inputs: string[];
}

export interface ModelInfo {
  version: string;
  created_at: string;
  data_label: string;
  dataset_rows: number;
  dataset_fingerprint: string;
  torch_version: string;
  category_ranges: Record<Category, string>;
  config: {
    hidden_sizes: number[];
    dropout: number;
    learning_rate: number;
    weight_decay: number;
    batch_size: number;
    max_epochs: number;
    patience: number;
    huber_delta: number;
    classification_weight: number;
    recency_half_life_years: number;
    ensemble_size: number;
    seed: number;
    interval_level: number;
    split: { train_end: string; val_end: string };
  };
  summary: Record<Scenario, ModelSummary>;
  scenarios: Record<
    Scenario,
    {
      features: FeatureInfo[];
      dropped_features: Record<string, string>;
      unused_inputs: Record<string, string>;
      network_inputs: number;
      anchor: string;
    }
  >;
}

export interface UploadResult {
  upload_id: string;
  file_name: string;
  report: {
    is_valid: boolean;
    rows: number;
    valid_rows: number;
    duplicate_rows: number;
    missing_required_columns: string[];
    unknown_columns: string[];
    issue_count: number;
    issues: { row: number; column: string; problem: string }[];
    missing_values: Record<string, number>;
    outliers: Record<string, number>;
  };
  columns: string[];
  preview: Record<string, string | number | boolean | null>[];
  download_available: boolean;
  /** Sent by the built-in API, which does not store files. */
  processed_csv?: string;
}
