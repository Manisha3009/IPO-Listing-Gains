import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { test } from "node:test";
import { listIpos, overview, sectors, trends } from "../lib/server/analytics.ts";
import { UploadError, parseCsv, processUpload, toDate } from "../lib/server/dataset.ts";

const upload = (text: string, name = "a.csv") => processUpload(name, Buffer.from(text));
const HEAD = "Company,Sector,Issue Price,Issue Size,QIB,Listing Date,Listing Price,Listing Gain\n";

test("the sample file is accepted completely", async () => {
  const file = await readFile(new URL("../public/ipo_sample_synthetic.csv", import.meta.url));
  const result = await processUpload("sample.csv", file);
  assert.equal(result.report.rows, 240);
  assert.equal(result.report.valid_rows, 240);
  assert.equal(result.report.issue_count, 0);
  assert.equal(parseCsv(result.processed_csv as string).length, 241);
});

test("every cleaning rule works", async () => {
  const result = await upload(
    HEAD +
      'Alpha,financial services,"1,250",500,12.5x,2024-05-10,1500,20\n' +
      'Alpha,financial services,"1,250",500,12.5x,2024-05-10,1500,20\n' +
      "Beta,Space Travel,100,300,9999999,15/06/2024,90,55\n" +
      "Gamma,,-5,200,3,2024-07-01,60,0\n" +
      "Delta,,80,100,4,bad,88,10\n",
  );
  assert.deepEqual(result.preview.map((row) => row.company_name), ["Alpha", "Beta"]);
  assert.equal(result.report.duplicate_rows, 1);
  const [alpha, beta] = result.preview;
  assert.equal(alpha.issue_price, 1250);
  assert.equal(alpha.sector, "Financial Services");
  assert.equal(beta.qib_subscription, null);
  assert.equal(beta.listing_date, "2024-06-15");
  assert.equal(beta.actual_listing_gain_pct, -10);
});

test("missing columns are named", async () => {
  const { report } = await upload("Company,Issue Size,Listing Date\nA,1,2024-01-01\n");
  assert.equal(report.is_valid, false);
  assert.deepEqual(report.missing_required_columns, ["issue_price"]);
});

test("formulas cannot run in the exported file", async () => {
  const result = await upload(HEAD + '"=HYPERLINK(""http://x"")",,100,500,1,2024-01-01,,\n');
  assert.match(result.processed_csv as string, /'=HYPERLINK/);
});

test("bad files are refused", async () => {
  for (const [text, name] of [
    ["a,b\n1,2", "x.exe"], ["not a zip", "x.xlsx"], ["PK broken", "x.xlsx"], ["", "x.csv"],
    ["\u0000\u0001", "x.csv"], ["a,b\n", "x.csv"], ['"open,b\n1,2', "x.csv"],
  ]) {
    await assert.rejects(upload(text, name), UploadError, name);
  }
});

test("dates are read in Indian order", () => {
  assert.equal(toDate("05/06/2024"), "2024-06-05");
  assert.equal(toDate("5 Jun 2024"), "2024-06-05");
  assert.equal(toDate("31/02/2024"), null);
});

test("summaries are consistent", () => {
  const all = overview();
  assert.ok(all.total_ipos > 700);
  const total = (rows: { ipos: number }[]) => rows.reduce((sum, row) => sum + row.ipos, 0);
  assert.equal(total(sectors({})), all.total_ipos);
  assert.equal(total(trends({}).yearly), all.total_ipos);
  assert.deepEqual(trends({ first: 2025 }).yearly.map((row) => row.year), [2025, 2026]);
  const found = listIpos({ search: "swiggy", sort: "gain", descending: true, page: 1, pageSize: 5 });
  assert.equal(found.total, 1);
});
