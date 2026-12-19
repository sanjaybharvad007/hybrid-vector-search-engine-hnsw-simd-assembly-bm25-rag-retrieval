-- Analysis of the server's query log (one JSON object per line), run with DuckDB.
-- The file name is substituted for {log} by the caller.

-- Latency by mode: how many queries, and the percentiles that matter for a search box.
SELECT mode,
       count(*)                                         AS queries,
       round(quantile_cont(took_us, 0.50) / 1000.0, 3)  AS p50_ms,
       round(quantile_cont(took_us, 0.95) / 1000.0, 3)  AS p95_ms,
       round(quantile_cont(took_us, 0.99) / 1000.0, 3)  AS p99_ms,
       round(avg(len(results)), 2)                      AS mean_results,
       round(avg(CASE WHEN len(results) = 0 THEN 1.0 ELSE 0.0 END), 4) AS empty_share
FROM read_json('{log}', format = 'newline_delimited',
               columns = {ts: 'BIGINT', mode: 'VARCHAR', k: 'INTEGER', ef: 'INTEGER', took_us: 'BIGINT', results: 'INTEGER[]', query_tokens: 'INTEGER'})
GROUP BY mode
ORDER BY mode;
