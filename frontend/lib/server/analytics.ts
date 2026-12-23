/** Historical records and summaries, as in backend/services/analytics_service.py. */
import infoJson from "./data/info.json" with { type: "json" };
import iposJson from "./data/ipos.json" with { type: "json" };
import rules from "./data/rules.json" with { type: "json" };
import { MODEL } from "./engine.ts";
import type {
  Category,
  DemandPoint,
  GroupSummary,
  Ipo,
  IpoPage,
  ModelInfo,
  Overview,
  SectorSummary,
  Trends,
} from "../types.ts";

type Listed = Ipo & { actual_listing_gain_pct: number; actual_listing_price: number };

const IPOS = iposJson as unknown as Listed[];
export const INFO = infoJson as unknown as ModelInfo;

const round = (value: number, digits = 2) => Number(value.toFixed(digits));
const yearOf = (ipo: Ipo) => Number(ipo.listing_date.slice(0, 4));
const categoryOf = (gain: number): Category =>
  MODEL.categories[MODEL.category_bounds.filter((bound) => gain >= bound).length];

function median(values: number[]): number {
  const sorted = [...values].sort((a, b) => a - b);
  const middle = sorted.length >> 1;
  return sorted.length % 2 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
}

function summarise(group: Listed[]): GroupSummary {
  const gains = group.map((ipo) => ipo.actual_listing_gain_pct);
  return {
    ipos: group.length,
    average_gain: round(gains.reduce((a, b) => a + b, 0) / gains.length),
    median_gain: round(median(gains)),
    positive_share: round(gains.filter((gain) => gain > 0).length / gains.length, 4),
  };
}

function groupBy(rows: Listed[], key: (ipo: Listed) => string): Map<string, Listed[]> {
  const groups = new Map<string, Listed[]>();
  for (const row of rows) {
    const name = key(row);
    const group = groups.get(name);
    if (group) group.push(row);
    else groups.set(name, [row]);
  }
  return groups;
}

export interface YearRange {
  first?: number;
  last?: number;
}

const inYears = ({ first, last }: YearRange) =>
  IPOS.filter((ipo) => yearOf(ipo) >= (first ?? 0) && yearOf(ipo) <= (last ?? 9999));

export function overview(): Overview {
  const byDate = [...IPOS].sort((a, b) => a.listing_date.localeCompare(b.listing_date));
  const byGain = [...IPOS].sort((a, b) => a.actual_listing_gain_pct - b.actual_listing_gain_pct);
  const named = (ipo: Listed) => ({
    company_name: ipo.company_name,
    gain_pct: round(ipo.actual_listing_gain_pct),
    listing_date: ipo.listing_date,
  });
  const counts = Object.fromEntries(MODEL.categories.map((name) => [name, 0])) as Record<
    Category,
    number
  >;
  for (const ipo of IPOS) counts[categoryOf(ipo.actual_listing_gain_pct)] += 1;
  const { ipos, ...summary } = summarise(IPOS);
  const recent = byDate.slice(-10).reverse();
  return {
    total_ipos: ipos,
    ...summary,
    highest: named(byGain[byGain.length - 1]),
    lowest: named(byGain[0]),
    first_listing: byDate[0].listing_date,
    last_listing: byDate[byDate.length - 1].listing_date,
    category_counts: counts,
    data_label: "real",
    recent: recent.map((ipo) => ({
      id: ipo.id,
      company_name: ipo.company_name,
      sector: ipo.sector,
      listing_date: ipo.listing_date,
      issue_price: ipo.issue_price,
      actual_listing_price: ipo.actual_listing_price,
      actual_listing_gain_pct: ipo.actual_listing_gain_pct,
      category: categoryOf(ipo.actual_listing_gain_pct),
    })),
    model: { version: INFO.version, data_label: INFO.data_label, summary: INFO.summary },
  };
}

export function sectors(range: YearRange): SectorSummary[] {
  return [...groupBy(inYears(range), (ipo) => ipo.sector ?? "Not recorded")]
    .map(([sector, group]) => ({ sector, ...summarise(group) }))
    .sort((a, b) => b.median_gain - a.median_gain || a.sector.localeCompare(b.sector));
}

export function trends(range: YearRange): Trends {
  const rows = inYears(range).sort((a, b) => a.listing_date.localeCompare(b.listing_date));
  const size = (ipo: Listed) =>
    rules.size_labels[rules.size_bounds.filter((bound) => ipo.issue_size_cr >= bound).length];
  const bySize = groupBy(rows, size);
  return {
    yearly: [...groupBy(rows, (ipo) => ipo.listing_date.slice(0, 4))].map(([year, group]) => ({
      year: Number(year),
      ...summarise(group),
    })),
    monthly: [...groupBy(rows, (ipo) => ipo.listing_date.slice(0, 7))].map(([month, group]) => ({
      month,
      ...summarise(group),
    })),
    issue_size: rules.size_labels.flatMap((label) => {
      const group = bySize.get(label);
      return group ? [{ size: label, ...summarise(group) }] : [];
    }),
  };
}

export function demand(range: YearRange): DemandPoint[] {
  return inYears(range).map((ipo) => ({
    company_name: ipo.company_name,
    sector: ipo.sector,
    listing_date: ipo.listing_date,
    issue_size_cr: ipo.issue_size_cr,
    qib_subscription: ipo.qib_subscription,
    nii_subscription: ipo.nii_subscription,
    retail_subscription: ipo.retail_subscription,
    total_subscription: ipo.total_subscription,
    gmp_pct: ipo.gmp === null ? null : round((100 * ipo.gmp) / ipo.issue_price),
    actual_listing_gain_pct: ipo.actual_listing_gain_pct,
  }));
}

const SORT_KEYS = {
  listing_date: "listing_date",
  gain: "actual_listing_gain_pct",
  issue_size: "issue_size_cr",
  subscription: "total_subscription",
  company: "company_name",
} as const;
export type SortKey = keyof typeof SORT_KEYS;
export const isSortKey = (value: string): value is SortKey => value in SORT_KEYS;

export interface IpoQuery {
  search?: string;
  sector?: string;
  year?: number;
  sort: SortKey;
  descending: boolean;
  page: number;
  pageSize: number;
}

export function listIpos(query: IpoQuery): IpoPage {
  const search = query.search?.trim().toLowerCase();
  const key = SORT_KEYS[query.sort];
  const direction = query.descending ? -1 : 1;
  const rows = IPOS.filter(
    (ipo) =>
      (!search || ipo.company_name.toLowerCase().includes(search)) &&
      (!query.sector || ipo.sector === query.sector) &&
      (!query.year || yearOf(ipo) === query.year),
  ).sort((a, b) => {
    const [x, y] = [a[key], b[key]];
    if (x === null || y === null) return x === y ? a.id - b.id : x === null ? 1 : -1;
    if (x === y) return a.id - b.id;
    return (x < y ? -1 : 1) * direction;
  });
  const start = (query.page - 1) * query.pageSize;
  return {
    items: rows.slice(start, start + query.pageSize),
    total: rows.length,
    page: query.page,
    page_size: query.pageSize,
  };
}

export const findIpo = (id: number) => IPOS.find((ipo) => ipo.id === id);
