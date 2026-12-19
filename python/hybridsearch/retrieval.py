"""Dense, lexical and hybrid retrieval over one corpus, and the measures used to compare them."""
import numpy as np

from .native import LexicalIndex, VectorIndex

RRF_K = 60


def rrf(rankings, k: int = 10, rrf_k: int = RRF_K) -> list:
    """Reciprocal rank fusion: each list gives a document 1 / (rrf_k + rank). It needs no score calibration,
    which matters because BM25 scores and vector distances are on unrelated scales.
    Returns [(doc id, fused score)], best first; ties by smaller id."""
    scores = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, start=1):
            scores[int(doc)] = scores.get(int(doc), 0.0) + 1.0 / (rrf_k + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:k]


class Retriever:
    def __init__(self, embedder, vectors: VectorIndex, lexical: LexicalIndex, candidates: int = 50):
        self.embedder, self.vectors, self.lexical, self.candidates = embedder, vectors, lexical, candidates

    @classmethod
    def build(cls, docs, embedder, m: int = 16, ef_construction: int = 200, **kwargs):
        vectors, lexical = VectorIndex(embedder.dim, m, ef_construction), LexicalIndex()
        vectors.add(embedder.embed_many(docs))
        for doc in docs:
            lexical.add(doc)
        return cls(embedder, vectors, lexical, **kwargs)

    def dense(self, query: str, k: int = 10, ef: int = 64, exact: bool = False) -> list:
        q = self.embedder.embed(query)
        if not q.any():                     # no known word: a zero vector is equally far from everything
            return []
        ids, _ = self.vectors.search_exact(q, k) if exact else self.vectors.search(q, k, ef)
        return [int(i) for i in ids]

    def lexical_search(self, query: str, k: int = 10) -> list:
        return [int(i) for i in self.lexical.search(query, k)[0]]

    def hybrid(self, query: str, k: int = 10, ef: int = 64) -> list:
        n = max(self.candidates, k)
        return [doc for doc, _ in rrf([self.dense(query, n, max(ef, n)), self.lexical_search(query, n)], k)]
