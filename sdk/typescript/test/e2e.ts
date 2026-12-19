// Run queries from a file against a live server and print what came back.
//   node test/e2e.ts http://127.0.0.1:PORT queries.json     (queries.json: [{"query": "...", "mode": "hybrid"}])
import { readFileSync } from "node:fs";
import { RequestError, SearchClient } from "../src/index.ts";
import type { Mode } from "../src/index.ts";

const [baseUrl, path] = process.argv.slice(2);
if (!baseUrl || !path) throw new Error("usage: node test/e2e.ts <url> <queries.json>");
const client = new SearchClient({ baseUrl, retries: 1 });
const queries = JSON.parse(readFileSync(path, "utf8")) as { query: string; mode: Mode }[];
const results: number[][] = [];
for (const q of queries) results.push((await client.search(q.query, { mode: q.mode, k: 10, includeText: false })).results.map((r) => r.id));
let rejected = "";
try {
  await client.search("x", { mode: "magic" as Mode });
} catch (error) {
  rejected = error instanceof RequestError ? `${error.status}` : "wrong error type";
}
process.stdout.write(JSON.stringify({ health: await client.health(), results, rejected }));
