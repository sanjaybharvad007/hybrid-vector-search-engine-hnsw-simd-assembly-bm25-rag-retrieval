import { test } from "node:test";
import assert from "node:assert/strict";
import { RequestError, SearchClient, UnavailableError } from "../src/index.ts";

type Call = { url: string; method?: string; body?: string };

function fake(script: (Error | { status: number; body: unknown })[]) {
  const calls: Call[] = [];
  const sleeps: number[] = [];
  const fetch = async (url: string, init: { method?: string; body?: string } = {}) => {
    calls.push({ url, method: init.method, body: init.body });
    const next = script.shift();
    if (next === undefined) throw new Error("no more scripted replies");
    if (next instanceof Error) throw next;
    return { status: next.status, ok: next.status >= 200 && next.status < 300, json: async () => next.body };
  };
  return { calls, sleeps, fetch, sleep: async (ms: number) => void sleeps.push(ms) };
}

const hit = { mode: "hybrid", took_ms: 0.4, results: [{ id: 3, score: 0.03, text: "doc" }] };

test("search sends only the options that were given", async () => {
  const f = fake([{ status: 200, body: hit }, { status: 200, body: hit }]);
  const client = new SearchClient({ baseUrl: "http://s/", fetch: f.fetch, sleep: f.sleep });
  assert.deepEqual(await client.search("part zx-4821"), hit);
  assert.equal(f.calls[0]!.url, "http://s/v1/search");
  assert.deepEqual(JSON.parse(f.calls[0]!.body!), { query: "part zx-4821" });
  await client.search("q", { mode: "dense", k: 5, ef: 128, includeText: false });
  assert.deepEqual(JSON.parse(f.calls[1]!.body!), { query: "q", mode: "dense", k: 5, ef: 128, include_text: false });
});

test("an empty query is refused without a request", async () => {
  const f = fake([]);
  const client = new SearchClient({ baseUrl: "http://s", fetch: f.fetch, sleep: f.sleep });
  await assert.rejects(client.search("   "), RequestError);
  assert.equal(f.calls.length, 0);
});

test("a 4xx is reported once, with the server's message, and not retried", async () => {
  const f = fake([{ status: 400, body: { error: "unknown mode" } }]);
  const client = new SearchClient({ baseUrl: "http://s", fetch: f.fetch, sleep: f.sleep });
  await assert.rejects(client.search("q"), (e: unknown) => e instanceof RequestError && e.status === 400 && e.message === "unknown mode");
  assert.equal(f.calls.length, 1);
});

test("network errors and 5xx are retried with exponential backoff", async () => {
  const f = fake([new Error("connection reset"), { status: 503, body: {} }, { status: 200, body: hit }]);
  const client = new SearchClient({ baseUrl: "http://s", fetch: f.fetch, sleep: f.sleep, retries: 2, backoffMs: 50 });
  assert.deepEqual(await client.search("q"), hit);
  assert.equal(f.calls.length, 3);
  assert.deepEqual(f.sleeps, [50, 100]);
});

test("after the last retry the failure says how many attempts were made", async () => {
  const f = fake([new Error("down"), new Error("down"), new Error("still down")]);
  const client = new SearchClient({ baseUrl: "http://s", fetch: f.fetch, sleep: f.sleep, retries: 2 });
  await assert.rejects(client.search("q"), (e: unknown) => e instanceof UnavailableError && e.attempts === 3 && e.message.includes("still down"));
});

test("health is a GET", async () => {
  const f = fake([{ status: 200, body: { status: "ok", documents: 5, dim: 2, kernel: "avx2" } }]);
  const client = new SearchClient({ baseUrl: "http://s", fetch: f.fetch, sleep: f.sleep });
  assert.equal((await client.health()).documents, 5);
  assert.equal(f.calls[0]!.method, "GET");
});
