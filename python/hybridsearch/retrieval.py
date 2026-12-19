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
