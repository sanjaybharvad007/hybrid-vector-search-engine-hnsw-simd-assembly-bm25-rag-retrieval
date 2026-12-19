// Client for the search server: typed requests, a timeout, and retries for failures worth retrying.

export type Mode = "dense" | "lexical" | "hybrid";

export interface SearchOptions {
  mode?: Mode;
  k?: number;
  ef?: number;
  includeText?: boolean;
}

export interface Hit {
  id: number;
  score: number;
  text?: string;
}

export interface SearchResponse {
  mode: Mode;
  took_ms: number;
  results: Hit[];
}

export interface Health {
  status: string;
  documents: number;
  dim: number;
  kernel: string;
}

type FetchLike = (url: string, init?: { method?: string; headers?: Record<string, string>; body?: string; signal?: AbortSignal }) => Promise<{
  status: number;
  ok: boolean;
  json(): Promise<unknown>;
}>;

export interface ClientOptions {
  baseUrl: string;
  timeoutMs?: number;
  retries?: number;
  backoffMs?: number;
  fetch?: FetchLike;
  sleep?: (ms: number) => Promise<void>;
}

/** The server understood the request and refused it (4xx). Retrying will not help. */
export class RequestError extends Error {
  readonly status: number;
  constructor(status: number, message: string) {
    super(message);
    this.name = "RequestError";
    this.status = status;
  }
}

/** The server could not be reached or kept failing (network error, timeout, 5xx) after all retries. */
export class UnavailableError extends Error {
  readonly attempts: number;
  constructor(attempts: number, message: string) {
    super(message);
    this.name = "UnavailableError";
    this.attempts = attempts;
  }
}

export class SearchClient {
  private readonly baseUrl: string;
  private readonly timeoutMs: number;
  private readonly retries: number;
  private readonly backoffMs: number;
  private readonly doFetch: FetchLike;
  private readonly sleep: (ms: number) => Promise<void>;

  constructor(options: ClientOptions) {
    this.baseUrl = options.baseUrl.replace(/\/+$/, "");
    this.timeoutMs = options.timeoutMs ?? 2000;
    this.retries = options.retries ?? 2;
    this.backoffMs = options.backoffMs ?? 50;
    this.doFetch = options.fetch ?? (globalThis.fetch as unknown as FetchLike);
    this.sleep = options.sleep ?? ((ms) => new Promise((resolve) => setTimeout(resolve, ms)));
  }

  async search(query: string, options: SearchOptions = {}): Promise<SearchResponse> {
    if (query.trim() === "") throw new RequestError(400, "query must not be empty");
    const body: Record<string, unknown> = { query };
    if (options.mode !== undefined) body.mode = options.mode;
    if (options.k !== undefined) body.k = options.k;
    if (options.ef !== undefined) body.ef = options.ef;
    if (options.includeText !== undefined) body.include_text = options.includeText;
    return (await this.call("/v1/search", body)) as SearchResponse;
  }

  async health(): Promise<Health> {
    return (await this.call("/health")) as Health;
  }

  // Searching is read-only, so repeating a request is always safe.
  private async call(path: string, body?: unknown): Promise<unknown> {
    let last = "no attempt made";
    for (let attempt = 1; attempt <= this.retries + 1; attempt++) {
      const controller = new AbortController();
      const timer = setTimeout(() => controller.abort(), this.timeoutMs);
      try {
        const response = await this.doFetch(this.baseUrl + path, {
          method: body === undefined ? "GET" : "POST",
          headers: { "content-type": "application/json" },
          body: body === undefined ? undefined : JSON.stringify(body),
          signal: controller.signal,
        });
        if (response.ok) return await response.json();
        const detail = ((await response.json().catch(() => ({}))) as { error?: string }).error ?? `status ${response.status}`;
        if (response.status >= 400 && response.status < 500) throw new RequestError(response.status, detail);
        last = detail;
      } catch (error) {
        if (error instanceof RequestError) throw error;
        last = error instanceof Error ? error.message : String(error);
      } finally {
        clearTimeout(timer);
      }
      if (attempt <= this.retries) await this.sleep(this.backoffMs * 2 ** (attempt - 1));
    }
    throw new UnavailableError(this.retries + 1, `search server unavailable: ${last}`);
  }
}
