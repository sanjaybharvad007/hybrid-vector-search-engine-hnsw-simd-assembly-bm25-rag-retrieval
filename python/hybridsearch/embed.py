"""A small text embedding model, trained here: the mean of learned word vectors, scaled to unit length.

It is the simplest model that can learn "these different words mean the same thing" from (query, document)
pairs, and simple enough that the Go server computes the same embedding from two exported files (a word list
and a matrix) without any ML runtime.
"""
import json
import pathlib
from collections import Counter

import numpy as np
import torch

from .tokenizer import tokenize


class Embedder:
    def __init__(self, vocab: list, matrix):
        self.vocab, self.matrix = list(vocab), np.ascontiguousarray(matrix, dtype=np.float32)
        self.index = {w: i for i, w in enumerate(self.vocab)}
        self.dim = self.matrix.shape[1]

    def embed(self, text: str):
        """Unit-length vector; all zeros if no word of the text is known."""
        ids = [self.index[t] for t in tokenize(text) if t in self.index]
        if not ids:
            return np.zeros(self.dim, np.float32)
        # Plain left-to-right sums in double precision, then one rounding to float32. NumPy's own sum uses
        # pairwise addition, which gives a different last bit than the simple loop in the Go server.
        total = np.zeros(self.dim, np.float64)
        for i in ids:
            total += self.matrix[i]
        mean = (total / len(ids)).tolist()
        squares = 0.0
        for x in mean:
            squares += x * x
        if squares == 0.0:
            return np.zeros(self.dim, np.float32)
        return (np.array(mean) / squares ** 0.5).astype(np.float32)
