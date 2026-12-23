"use client";

import { useEffect, useState } from "react";
import { BUILT_IN_API } from "@/lib/api";
import type { ApiError } from "@/lib/api";

export function Loading({ what }: { what: string }) {
  const [slow, setSlow] = useState(false);
  useEffect(() => {
    const timer = setTimeout(() => setSlow(true), 4000);
    return () => clearTimeout(timer);
  }, []);
  return (
    <div className="state" role="status">
      <span className="spinner" aria-hidden="true" />
      <p>
        Loading {what}
        {slow && !BUILT_IN_API && (
          <span className="state-more">
            The server sleeps when nobody uses it and needs about a minute to start.
          </span>
        )}
      </p>
    </div>
  );
}

export function Problem({ error, retry }: { error: ApiError; retry?: () => void }) {
  return (
    <div className="state state-problem" role="alert">
      <p>{error.message}</p>
      {retry && (
        <button type="button" className="button-quiet" onClick={retry}>
          Try again
        </button>
      )}
    </div>
  );
}

export function SyntheticNotice({ label }: { label?: string }) {
  if (!label || label === "real" || label === "empty") return null;
  return (
    <p className="notice" role="note">
      {label === "mixed"
        ? "Some records shown here are synthetic. They do not describe real companies."
        : "These records are synthetic sample data. They do not describe real companies."}
    </p>
  );
}
