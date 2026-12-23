"use client";

import { useState } from "react";
import type { FormEvent } from "react";
import { API_URL, ApiError, BUILT_IN_API, postFile } from "@/lib/api";
import type { UploadResult } from "@/lib/types";
import { PageHead } from "./PageHead";
import { Problem } from "./States";

const MAX_MB = BUILT_IN_API ? 4 : 5;
const words = (name: string) => name.replaceAll("_", " ");

export function DataPage() {
  const [file, setFile] = useState<File | null>(null);
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState<ApiError | null>(null);
  const [result, setResult] = useState<UploadResult | null>(null);

  async function submit(event: FormEvent) {
    event.preventDefault();
    if (!file) return;
    if (file.size > MAX_MB * 1024 * 1024) {
      setProblem(new ApiError(`The file is larger than ${MAX_MB} MB.`, 0));
      return;
    }
    setBusy(true);
    setProblem(null);
    try {
      setResult(await postFile<UploadResult>("/api/data/upload", file));
    } catch (error) {
      if (error instanceof ApiError) setProblem(error);
    } finally {
      setBusy(false);
    }
  }

  return (
    <>
      <PageHead title="Check a dataset">
        Upload IPO records as CSV or Excel. You see what is wrong with them and can download a
        cleaned copy.
      </PageHead>
      <form className="form" style={{ maxWidth: "34rem" }} onSubmit={submit}>
        <div className="field">
          <label htmlFor="file">File (.csv or .xlsx, up to {MAX_MB} MB)</label>
          <input
            id="file"
            type="file"
            accept=".csv,.xlsx"
            required
            onChange={(event) => setFile(event.target.files?.[0] ?? null)}
          />
          <span className="hint">
            Required columns: company name, issue price, issue size and listing date.
          </span>
        </div>
        {problem && <Problem error={problem} />}
        <div className="actions">
          <button className="button" type="submit" disabled={!file || busy}>
            {busy ? "Checking" : "Check file"}
          </button>
          <a className="button-quiet" href={`${API_URL}/api/data/template`}>
            Download sample file
          </a>
        </div>
        <p className="small">
          The sample file contains synthetic companies. Your upload is checked only: it does not
          change the public dataset or the model.{" "}
          {BUILT_IN_API
            ? "Your file is not stored."
            : "The cleaned copy is deleted after about a day."}
        </p>
      </form>
      {result && <Report result={result} />}
    </>
  );
}

function DownloadCleaned({ result }: { result: UploadResult }) {
  const { processed_csv: csv, file_name: name, upload_id: id } = result;
  if (csv === undefined) {
    return (
      <a className="button" href={`${API_URL}/api/data/uploads/${id}/processed`}>
        Download cleaned file
      </a>
    );
  }
  const save = () => {
    const address = URL.createObjectURL(new Blob([csv], { type: "text/csv;charset=utf-8" }));
    const link = document.createElement("a");
    link.href = address;
    link.download = `${name.replace(/\.[^.]+$/, "")}_processed.csv`;
    link.click();
    setTimeout(() => URL.revokeObjectURL(address), 1000);
  };
  return (
    <button type="button" className="button" onClick={save}>
      Download cleaned file
    </button>
  );
}

function Report({ result }: { result: UploadResult }) {
  const { report } = result;
  const missing = Object.entries(report.missing_values);
  const outliers = Object.entries(report.outliers);
  return (
    <>
      <section className="section">
        <h2>{result.file_name}</h2>
        {!report.is_valid && (
          <p className="notice">
            {report.missing_required_columns.length > 0
              ? `Add these required columns: ${report.missing_required_columns.map(words).join(", ")}.`
              : "No row has all the required values."}
          </p>
        )}
        <dl className="facts">
          <div>
            <dt>Rows read</dt>
            <dd>{report.rows}</dd>
          </div>
          <div>
            <dt>Usable rows</dt>
            <dd>{report.valid_rows}</dd>
          </div>
          <div>
            <dt>Duplicates removed</dt>
            <dd>{report.duplicate_rows}</dd>
          </div>
          <div>
            <dt>Values with problems</dt>
            <dd>{report.issue_count}</dd>
          </div>
        </dl>
        {result.download_available && (
          <div className="actions">
            <DownloadCleaned result={result} />
          </div>
        )}
      </section>
      {report.issues.length > 0 && (
        <section className="section">
          <h2>Problems found</h2>
          <div className="table-scroll" style={{ maxHeight: "24rem", overflowY: "auto" }}>
            <table>
              <thead>
                <tr>
                  <th scope="col">Row</th>
                  <th scope="col">Column</th>
                  <th scope="col">Problem</th>
                </tr>
              </thead>
              <tbody>
                {report.issues.map((issue, index) => (
                  <tr key={index}>
                    <td>{issue.row}</td>
                    <td>{words(issue.column)}</td>
                    <td>{issue.problem}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {report.issue_count > report.issues.length && (
            <p className="small">
              The first {report.issues.length} of {report.issue_count} problems are shown.
            </p>
          )}
        </section>
      )}
      {(missing.length > 0 || outliers.length > 0 || report.unknown_columns.length > 0) && (
        <section className="section prose">
          <h2>Good to know</h2>
          <ul>
            {missing.length > 0 && (
              <li>
                Empty values: {missing.map(([name, count]) => `${words(name)} (${count})`).join(", ")}
                .
              </li>
            )}
            {outliers.length > 0 && (
              <li>
                Unusually high or low values, kept as they are:{" "}
                {outliers.map(([name, count]) => `${words(name)} (${count})`).join(", ")}.
              </li>
            )}
            {report.unknown_columns.length > 0 && (
              <li>Columns that were not recognised: {report.unknown_columns.map(words).join(", ")}.</li>
            )}
          </ul>
        </section>
      )}
      {result.preview.length > 0 && (
        <section className="section">
          <h2>First {result.preview.length} cleaned rows</h2>
          <div className="table-scroll" tabIndex={0} role="region" aria-label="Preview">
            <table>
              <thead>
                <tr>
                  {result.columns.map((column) => (
                    <th key={column} scope="col">
                      {words(column)}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {result.preview.map((row, index) => (
                  <tr key={index}>
                    {result.columns.map((column) => (
                      <td key={column} style={{ whiteSpace: "nowrap" }}>
                        {row[column] === null ? "" : String(row[column])}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}
    </>
  );
}
