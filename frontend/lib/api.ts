"use client";

import { useCallback, useEffect, useState } from "react";

/**
 * Address of the FastAPI backend. Empty means the API built into this site (app/api),
 * which is the default on Vercel. Local development talks to FastAPI on port 8000.
 */
const DEFAULT_URL = process.env.NODE_ENV === "development" ? "http://localhost:8000" : "";
export const API_URL = (process.env.NEXT_PUBLIC_API_URL || DEFAULT_URL).replace(/\/+$/, "");
export const BUILT_IN_API = API_URL === "";

export interface FieldProblem {
  field: string;
  message: string;
}

export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number,
    readonly fields: FieldProblem[] = [],
  ) {
    super(message);
  }
}

const wait = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));

/** The free server sleeps when idle. A sleeping server answers with these codes. */
const RETRY_STATUS = new Set([502, 503, 504]);

async function readError(response: Response): Promise<ApiError> {
  let detail: unknown;
  try {
    detail = (await response.json()).detail;
  } catch {
    detail = undefined;
  }
  if (Array.isArray(detail)) {
    const fields = detail as FieldProblem[];
    return new ApiError("Some values need a correction.", response.status, fields);
  }
  const text = typeof detail === "string" ? detail : `The server answered with ${response.status}.`;
  return new ApiError(text, response.status);
}

/** Read-only requests are repeated while the server wakes up. */
export async function getJson<T>(path: string, signal?: AbortSignal, attempts = 6): Promise<T> {
  for (let attempt = 1; ; attempt++) {
    try {
      const response = await fetch(`${API_URL}${path}`, { signal });
      if (response.ok) return (await response.json()) as T;
      if (!RETRY_STATUS.has(response.status) || attempt >= attempts) throw await readError(response);
    } catch (error) {
      if (signal?.aborted || error instanceof ApiError) throw error;
      if (attempt >= attempts) {
        throw new ApiError("The forecast server cannot be reached.", 0);
      }
    }
    await wait(Math.min(1500 * attempt, 8000));
  }
}

export async function postJson<T>(path: string, body: unknown): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${API_URL}${path}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
  } catch {
    throw new ApiError("The forecast server cannot be reached. Try again in a minute.", 0);
  }
  if (!response.ok) throw await readError(response);
  return (await response.json()) as T;
}

export async function postFile<T>(path: string, file: File): Promise<T> {
  const form = new FormData();
  form.append("file", file);
  let response: Response;
  try {
    response = await fetch(`${API_URL}${path}`, { method: "POST", body: form });
  } catch {
    throw new ApiError("The forecast server cannot be reached. Try again in a minute.", 0);
  }
  if (!response.ok) throw await readError(response);
  return (await response.json()) as T;
}

interface ApiState<T> {
  path: string | null;
  data?: T;
  error?: ApiError;
}

/** Load a path and keep the previous result visible while a new one is loading. */
export function useApi<T>(path: string | null) {
  const [state, setState] = useState<ApiState<T>>({ path: null });
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    if (!path) return;
    const controller = new AbortController();
    getJson<T>(path, controller.signal)
      .then((data) => setState({ path, data }))
      .catch((error: unknown) => {
        if (controller.signal.aborted) return;
        const known = error instanceof ApiError ? error : new ApiError("Unexpected problem.", 0);
        setState((previous) => ({ path, data: previous.data, error: known }));
      });
    return () => controller.abort();
  }, [path, attempt]);

  const retry = useCallback(() => {
    setState((previous) => ({ path: null, data: previous.data }));
    setAttempt((value) => value + 1);
  }, []);
  const settled = state.path === path;
  return {
    data: state.data,
    error: settled ? state.error : undefined,
    loading: Boolean(path) && !settled,
    retry,
  };
}
