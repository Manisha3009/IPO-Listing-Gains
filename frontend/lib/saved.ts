import type { Prediction } from "./types";

const KEY = "listing-day-forecasts";
const LIMIT = 8;

/** Forecasts are remembered in this browser only. Storage can be blocked, so every call is safe. */
export function readSaved(): Prediction[] {
  try {
    const value: unknown = JSON.parse(window.localStorage.getItem(KEY) ?? "[]");
    return Array.isArray(value) ? (value as Prediction[]) : [];
  } catch {
    return [];
  }
}

export function savePrediction(prediction: Prediction): boolean {
  try {
    const others = readSaved().filter((item) => item.prediction_id !== prediction.prediction_id);
    window.localStorage.setItem(KEY, JSON.stringify([prediction, ...others].slice(0, LIMIT)));
    return true;
  } catch {
    return false;
  }
}

export function clearSaved(): void {
  try {
    window.localStorage.removeItem(KEY);
  } catch {
    // nothing was stored
  }
}
