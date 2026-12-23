/**
 * Checks and cleans uploaded files with the rules of src/data/validation.py.
 * Nothing is stored: the cleaned file goes back in the same response.
 */
import { readSheet } from "read-excel-file/node";
import rules from "./data/rules.json" with { type: "json" };
import { readable } from "./predict.ts";
import type { UploadResult } from "../types.ts";

type Cell = string | number | boolean | Date | null;
type Row = Record<string, string | number | boolean | null>;

export class UploadError extends Error {}

const MAX_ROWS = 5000;
const MAX_UNPACKED_BYTES = 40 * 1024 * 1024;
const PREVIEW_ROWS = 20;
const MAX_ISSUES = 100;
const aliases = rules.aliases as Record<string, string>;
const ranges = rules.ranges as unknown as Record<string, [number, number]>;

const snake = (name: string) =>
  name.trim().toLowerCase().replace(/[^a-z0-9]+/g, "_").replace(/^_+|_+$/g, "");

/** Small CSV reader for quoted fields, doubled quotes and all line endings. */
export function parseCsv(text: string): string[][] {
  const rows: string[][] = [];
  let row: string[] = [];
  let field = "";
  let quoted = false;
  const source = text.replace(/^\uFEFF/, "");
  for (let i = 0; i < source.length; i++) {
    const char = source[i];
    if (quoted) {
      if (char !== '"') field += char;
      else if (source[i + 1] === '"') {
        field += '"';
        i++;
      } else quoted = false;
    } else if (char === '"' && field === "") quoted = true;
    else if (char === ",") {
      row.push(field);
      field = "";
    } else if (char === "\n" || char === "\r") {
      if (char === "\r" && source[i + 1] === "\n") i++;
      row.push(field);
      rows.push(row);
      row = [];
      field = "";
    } else field += char;
  }
  if (quoted) throw new UploadError("The file could not be read as a table.");
  if (field !== "" || row.length > 0) rows.push([...row, field]);
  return rows.filter((cells) => cells.some((cell) => cell.trim() !== ""));
}

/** Add up the unpacked sizes listed in a zip directory before anything is unpacked. */
function unpackedSize(content: Buffer): number {
  let total = 0;
  let entries = 0;
  let at = content.indexOf("PK\u0001\u0002", 0, "latin1");
  while (at >= 0 && at + 46 <= content.length) {
    total += content.readUInt32LE(at + 24);
    entries++;
    at = content.indexOf("PK\u0001\u0002", at + 46, "latin1");
  }
  if (entries === 0) throw new UploadError("The Excel file is damaged.");
  return total;
}

async function readTable(name: string, content: Buffer): Promise<Cell[][]> {
  const lower = name.toLowerCase();
  if (!lower.endsWith(".csv") && !lower.endsWith(".xlsx")) {
    throw new UploadError("Only .csv and .xlsx files are accepted.");
  }
  if (content.length === 0) throw new UploadError("The file is empty.");
  if (lower.endsWith(".csv")) {
    if (content.includes(0)) throw new UploadError("This does not look like a text CSV file.");
    return parseCsv(content.toString("utf-8"));
  }
  if (content.subarray(0, 2).toString("latin1") !== "PK") {
    throw new UploadError("This is not a real Excel file.");
  }
  if (unpackedSize(content) > MAX_UNPACKED_BYTES) {
    throw new UploadError("The Excel file is too large once unpacked.");
  }
  try {
    return (await readSheet(content)) as Cell[][];
  } catch {
    throw new UploadError("The Excel file is damaged.");
  }
}

function toNumber(value: Cell): number | null {
  if (typeof value === "number") return Number.isFinite(value) ? value : null;
  const text = String(value ?? "").replace(/[,%₹x\s]/g, "");
  if (text === "" || !/^[+-]?(\d+\.?\d*|\.\d+)(e[+-]?\d+)?$/i.test(text)) return null;
  const number = Number(text);
  return Number.isFinite(number) ? number : null;
}

const MONTHS = "jan feb mar apr may jun jul aug sep oct nov dec".split(" ");

/** Accepts 2024-05-31, 31/05/2024, 31-05-24 and 31 May 2024. Returns an ISO date. */
export function toDate(value: Cell): string | null {
  if (value instanceof Date) {
    return Number.isNaN(value.getTime()) ? null : value.toISOString().slice(0, 10);
  }
  const text = String(value ?? "").trim();
  let year: number, month: number, day: number;
  const iso = /^(\d{4})[-/](\d{1,2})[-/](\d{1,2})(?:[T ].*)?$/.exec(text);
  const indian = /^(\d{1,2})[-/. ](\d{1,2}|[a-z]{3,9})[-/., ]+(\d{4}|\d{2})$/i.exec(text);
  if (iso) [year, month, day] = [Number(iso[1]), Number(iso[2]), Number(iso[3])];
  else if (indian) {
    day = Number(indian[1]);
    month = Number(indian[2]) || MONTHS.indexOf(indian[2].slice(0, 3).toLowerCase()) + 1;
    year = Number(indian[3]) + (indian[3].length === 2 ? 2000 : 0);
  } else return null;
  const date = new Date(Date.UTC(year, month - 1, day));
  const valid = date.getUTCMonth() === month - 1 && date.getUTCDate() === day;
  return valid ? date.toISOString().slice(0, 10) : null;
}

function convert(column: string, value: Cell): string | number | boolean | null {
  if (rules.numbers.includes(column)) return toNumber(value);
  if (rules.dates.includes(column)) return toDate(value);
  if (rules.booleans.includes(column)) {
    return ["true", "1", "yes"].includes(String(value ?? "").toLowerCase());
  }
  const text = String(value ?? "").trim();
  return text === "" ? null : text;
}

function quantile(sorted: number[], q: number): number {
  const position = (sorted.length - 1) * q;
  const base = Math.floor(position);
  const next = sorted[Math.min(base + 1, sorted.length - 1)];
  return sorted[base] + (next - sorted[base]) * (position - base);
}

function countOutliers(rows: Row[], column: string): number {
  const values = rows.map((row) => row[column]).filter((v): v is number => typeof v === "number");
  if (values.length < 10) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const [q1, q3] = [quantile(sorted, 0.25), quantile(sorted, 0.75)];
  const reach = 3 * (q3 - q1);
  return reach === 0 ? 0 : values.filter((v) => v < q1 - reach || v > q3 + reach).length;
}

function toCsv(rows: Row[]): string {
  const cell = (column: string, value: Row[string]) => {
    if (value === null) return "";
    let text = typeof value === "boolean" ? (value ? "True" : "False") : String(value);
    // Stops spreadsheet programs from running text such as =CMD().
    if (rules.texts.includes(column) && /^[=+\-@\t\r]/.test(text)) text = `'${text}`;
    return /[",\r\n]/.test(text) ? `"${text.replaceAll('"', '""')}"` : text;
  };
  const lines = rows.map((row) => rules.columns.map((name) => cell(name, row[name])).join(","));
  return [rules.columns.join(","), ...lines].join("\n") + "\n";
}

export async function processUpload(name: string, content: Buffer): Promise<UploadResult> {
  const fileName =
    (name.split(/[\\/]/).pop() ?? "").replace(/[^A-Za-z0-9._ -]/g, "_").slice(0, 120) || "upload";
  const table = await readTable(fileName, content);
  if (table.length < 2) throw new UploadError("The file has no data rows.");
  if (table.length - 1 > MAX_ROWS) {
    throw new UploadError(
      `The file has ${readable(table.length - 1)} rows. The limit is ${readable(MAX_ROWS)}.`,
    );
  }

  const header = table[0].map((cell) => {
    const key = snake(String(cell ?? ""));
    return aliases[key] ?? key;
  });
  const supplied = new Set(header.filter(Boolean));
  const issues: { row: number; column: string; problem: string }[] = [];
  const add = (row: number, column: string, problem: string) =>
    issues.push({ row: row + 1, column, problem });
  const missingColumns = rules.required.filter((column) => !supplied.has(column));

  const seen = new Set<string>();
  let duplicates = 0;
  const kept: Row[] = [];
  const body = missingColumns.length > 0 ? [] : table.slice(1);
  body.forEach((cells, index) => {
    const row: Row = {};
    for (const column of rules.columns) {
      const position = header.indexOf(column);
      row[column] = convert(column, position < 0 ? null : (cells[position] ?? null));
    }
    const key = `${row.company_name}|${row.listing_date}`;
    if (seen.has(key)) {
      duplicates++;
      return;
    }
    seen.add(key);

    let usable = true;
    for (const column of rules.required) {
      if (row[column] === null) {
        add(index, column, "missing or unreadable required value");
        usable = false;
      }
    }
    for (const [column, [low, high]] of Object.entries(ranges)) {
      const value = row[column];
      if (typeof value === "number" && (value < low || value > high)) {
        add(index, column,
          `${readable(value)} is outside ${readable(low)} to ${readable(high)}`);
        if (rules.required.includes(column)) usable = false;
        row[column] = null;
      }
    }
    for (const [column, allowed] of [
      ["sector", rules.sectors],
      ["ipo_type", rules.ipo_types],
      ["market_sentiment", rules.sentiments],
      ["market_sentiment_at_close", rules.sentiments],
    ] as [string, string[]][]) {
      const value = row[column];
      if (value === null) continue;
      const match = allowed.find((item) => item.toLowerCase() === String(value).toLowerCase());
      if (!match) add(index, column, `'${String(value).slice(0, 60)}' is not a known value`);
      row[column] = match ?? null;
    }

    const listing = row.listing_date as string | null;
    if (listing && row.open_date && (row.open_date as string) >= listing) {
      add(index, "open_date", "opening date is not before the listing date");
      row.open_date = row.close_date = null;
    }
    // Values recorded on or after listing would reveal the outcome.
    for (const [stamp, columns] of [
      ["gmp_as_of", ["gmp"]],
      ["subscription_as_of",
        ["qib_subscription", "nii_subscription", "retail_subscription", "total_subscription"]],
    ] as [string, string[]][]) {
      if (listing && row[stamp] && (row[stamp] as string) >= listing) {
        add(index, stamp, "recorded on or after listing, value removed");
        for (const column of columns) row[column] = null;
      }
    }

    const [open, issue] = [row.actual_listing_price, row.issue_price];
    if (typeof open === "number" && typeof issue === "number") {
      const gain = (open / issue - 1) * 100;
      const given = row.actual_listing_gain_pct;
      if (typeof given === "number" && Math.abs(gain - given) > 0.5) {
        add(index, "actual_listing_gain_pct", "did not match the prices, recomputed");
      }
      row.actual_listing_gain_pct = Number(gain.toFixed(4));
    }
    if (usable) kept.push(row);
  });

  const isValid = missingColumns.length === 0 && kept.length > 0;
  const count = (names: string[], counter: (name: string) => number) =>
    Object.fromEntries(names.map((n) => [n, counter(n)] as const).filter(([, total]) => total > 0));
  return {
    upload_id: crypto.randomUUID(),
    file_name: fileName,
    report: {
      is_valid: isValid,
      rows: table.length - 1,
      valid_rows: kept.length,
      duplicate_rows: duplicates,
      missing_required_columns: missingColumns,
      unknown_columns: [...supplied].filter((name) => !rules.columns.includes(name)).sort(),
      issue_count: issues.length,
      issues: issues.slice(0, MAX_ISSUES),
      missing_values: kept.length
        ? count(rules.spec_columns, (name) => kept.filter((row) => row[name] === null).length)
        : {},
      outliers: count(rules.numbers, (name) => countOutliers(kept, name)),
    },
    columns: rules.columns.filter(
      (name) => name !== "is_synthetic" && kept.some((row) => row[name] !== null),
    ),
    preview: kept.slice(0, PREVIEW_ROWS),
    download_available: isValid,
    processed_csv: isValid ? toCsv(kept) : undefined,
  };
}
