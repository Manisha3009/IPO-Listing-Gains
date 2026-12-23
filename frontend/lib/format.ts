import type { Category } from "./types";

export const COLORS = {
  gain: "#2E7D52",
  loss: "#D08A3C",
  neutral: "#8A8F88",
  ink: "#2F332F",
  soft: "#5E645D",
  line: "#E4E4DF",
  sand: "#EFE9DC",
} as const;

export const CATEGORY_COLORS: Record<Category, string> = {
  "Potential Loss": "#D08A3C",
  "Low Gain": "#A9C4B2",
  "Moderate Gain": "#6BA384",
  "Strong Gain": "#2E7D52",
};

export const SECTORS = [
  "Automobile & Components",
  "Chemicals & Agri Inputs",
  "Consumer Goods & Retail",
  "Energy & Power",
  "Financial Services",
  "Healthcare & Pharma",
  "Industrials & Capital Goods",
  "Infrastructure & Construction",
  "Logistics & Business Services",
  "Media, Travel & Hospitality",
  "Metals & Mining",
  "Real Estate",
  "Technology & Telecom",
  "Textiles & Apparel",
];

const MINUS = "\u2212";

export function signed(value: number, digits = 1): string {
  const text = Math.abs(value).toFixed(digits);
  if (Number(text) === 0) return `${text}%`;
  return `${value < 0 ? MINUS : "+"}${text}%`;
}

export function rupees(value: number, digits = 2): string {
  return `₹${value.toLocaleString("en-IN", {
    minimumFractionDigits: Number.isInteger(value) ? 0 : digits,
    maximumFractionDigits: digits,
  })}`;
}

export function plain(value: number | null | undefined, digits = 2, unit = ""): string {
  if (value === null || value === undefined) return "Not recorded";
  return `${value.toLocaleString("en-IN", { maximumFractionDigits: digits })}${unit}`;
}

export function share(value: number, digits = 0): string {
  return `${(value * 100).toFixed(digits)}%`;
}

export function day(value: string | null | undefined): string {
  if (!value) return "Not recorded";
  return new Date(`${value.slice(0, 10)}T00:00:00Z`).toLocaleDateString("en-IN", {
    day: "numeric",
    month: "short",
    year: "numeric",
    timeZone: "UTC",
  });
}

export function monthYear(value: string): string {
  return new Date(`${value.slice(0, 10)}T00:00:00Z`).toLocaleDateString("en-IN", {
    month: "long",
    year: "numeric",
    timeZone: "UTC",
  });
}
