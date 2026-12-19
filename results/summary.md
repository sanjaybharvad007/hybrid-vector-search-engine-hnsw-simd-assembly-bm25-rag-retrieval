| Measurement | Value |
|---|---|
| One distance, 16 dimensions: scalar / avx2 / asm | 7.6 / 2.3 / 2.4 ns |
| One distance, 64 dimensions: scalar / avx2 / asm | 31.3 / 5.2 / 5.4 ns |
| One distance, 128 dimensions: scalar / avx2 / asm | 56.5 / 9.3 / 8.8 ns |
| One distance, 384 dimensions: scalar / avx2 / asm | 359.6 / 153.3 / 151.9 ns |
| One distance, 768 dimensions: scalar / avx2 / asm | 619.2 / 318.2 / 320.0 ns |
| One distance, 1536 dimensions: scalar / avx2 / asm | 1075.2 / 630.8 / 630.3 ns |
| Graph search ef=10 | recall 0.718, 38,650 queries/s, 407 distances |
| Graph search ef=20 | recall 0.843, 25,860 queries/s, 578 distances |
| Graph search ef=40 | recall 0.921, 16,431 queries/s, 868 distances |
| Graph search ef=80 | recall 0.965, 10,136 queries/s, 1356 distances |
| Graph search ef=160 | recall 0.986, 5,912 queries/s, 2228 distances |
| Graph search ef=320 | recall 0.996, 3,207 queries/s, 3917 distances |
| Recall@10, paraphrase: dense / lexical / hybrid | 0.823 / 0.618 / 0.829 |
| Recall@10, keyword: dense / lexical / hybrid | 0.000 / 1.000 / 1.000 |
| Recall@10, mixed: dense / lexical / hybrid | 0.397 / 1.000 / 0.933 |
| Go server and Python return identical lists | 4500 of 4500 |
| Server-side latency, dense | p50 0.107 ms, p99 0.237 ms |
| Server-side latency, hybrid | p50 0.126 ms, p99 0.295 ms |
| Server-side latency, lexical | p50 0.016 ms, p99 0.082 ms |
