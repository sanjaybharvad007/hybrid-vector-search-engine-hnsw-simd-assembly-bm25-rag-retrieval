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

    def embed_many(self, texts) -> np.ndarray:
        return np.stack([self.embed(t) for t in texts])

    def known(self, text: str) -> int:
        return sum(t in self.index for t in tokenize(text))

    def save(self, directory):
        d = pathlib.Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        (d / "vocab.txt").write_text("\n".join(self.vocab) + "\n")
        self.matrix.astype("<f4").tofile(d / "embeddings.f32")
        (d / "embedder.json").write_text(json.dumps({"dim": self.dim, "words": len(self.vocab)}))

    @classmethod
    def load(cls, directory):
        d = pathlib.Path(directory)
        meta = json.loads((d / "embedder.json").read_text())
        vocab = (d / "vocab.txt").read_text().split("\n")[:-1]
        return cls(vocab, np.fromfile(d / "embeddings.f32", dtype="<f4").reshape(meta["words"], meta["dim"]))


def build_vocab(texts, min_count: int = 2) -> list:
    """Words seen at least min_count times. A token seen once (an identifier) gets no vector: there is nothing
    to learn it from. This is the property that makes dense retrieval blind to exact identifiers."""
    counts = Counter(t for text in texts for t in tokenize(text))
    return sorted(w for w, c in counts.items() if c >= min_count)


def train(pairs, vocab: list, dim: int = 64, epochs: int = 6, batch: int = 256, lr: float = 0.05, temperature: float = 0.05, seed: int = 0, log=None) -> Embedder:
    """Contrastive training on (query, document) pairs: each query should be closer to its own document than
    to the other documents in the batch."""
    torch.manual_seed(seed)
    index = {w: i for i, w in enumerate(vocab)}
    bag = torch.nn.EmbeddingBag(len(vocab), dim, mode="mean")
    torch.nn.init.normal_(bag.weight, std=0.1)
    opt = torch.optim.Adam(bag.parameters(), lr=lr)

    def encode(texts):
        ids, offsets = [], []
        for text in texts:
            offsets.append(len(ids))
            ids.extend(index[t] for t in tokenize(text) if t in index)
        return torch.nn.functional.normalize(bag(torch.tensor(ids, dtype=torch.long), torch.tensor(offsets, dtype=torch.long)), dim=1)

    usable = [(q, d) for q, d in pairs if any(t in index for t in tokenize(q))]
    rng = np.random.default_rng(seed)
    for epoch in range(epochs):
        order, total = rng.permutation(len(usable)), 0.0
        for start in range(0, len(order) - batch + 1, batch):
            chunk = [usable[i] for i in order[start:start + batch]]
            q, d = encode([c[0] for c in chunk]), encode([c[1] for c in chunk])
            logits = q @ d.T / temperature
            target = torch.arange(len(chunk))
            loss = (torch.nn.functional.cross_entropy(logits, target) + torch.nn.functional.cross_entropy(logits.T, target)) / 2
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach())
        if log:
            log(f"epoch {epoch + 1}: loss {total / max(1, len(order) // batch):.3f}")
    return Embedder(vocab, bag.weight.detach().numpy())
