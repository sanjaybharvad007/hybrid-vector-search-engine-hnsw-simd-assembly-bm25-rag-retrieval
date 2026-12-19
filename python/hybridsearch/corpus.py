"""A synthetic corpus built so that the two retrieval methods fail in different places, as they do on real text.

The world has *concepts*. Each concept can be written with several different words (synonyms). A document is
about one topic and mentions a dozen of the topic's concepts, choosing one word for each. Every document also
carries a unique identifier token, like a part number.

Three kinds of query, each aimed at one known document:

  paraphrase  six of the document's concepts, most of them written with a synonym the document does NOT use
              (each word is kept with probability 0.3). There is little word overlap, so BM25 has almost
              nothing to go on; a model that has learned which words mean the same thing does.
  keyword     the document's identifier. It occurs once in the whole corpus, so an embedding model has never
              learned it (it is out of vocabulary); BM25 finds it at once.
  mixed       three paraphrased concepts and the identifier.

Because each query was made from one document, relevance is known exactly.
"""
import numpy as np

LETTERS = "abcdefghijklmnopqrstuvwxyz"


def _words(rng, n: int, low: int = 4, high: int = 9) -> list:
    seen = set()
    while len(seen) < n:
        seen.add("".join(rng.choice(list(LETTERS), size=int(rng.integers(low, high)))))
    return sorted(seen)


def generate(n_docs: int = 20000, n_concepts: int = 3000, synonyms: int = 4, n_topics: int = 60, topic_size: int = 200, doc_concepts: int = 12, seed: int = 0) -> dict:
    """Returns {"docs": [text], "doc_concepts": [[(concept, synonym index)]], "identifiers": [str], "surface": [[word]]}."""
    rng = np.random.default_rng(seed)
    words = _words(rng, n_concepts * synonyms)
    rng.shuffle(words)
    surface = [words[c * synonyms:(c + 1) * synonyms] for c in range(n_concepts)]
    topics = [rng.choice(n_concepts, size=topic_size, replace=False) for _ in range(n_topics)]
    docs, doc_concepts_out, identifiers = [], [], []
    for d in range(n_docs):
        topic = topics[int(rng.integers(n_topics))]
        concepts = rng.choice(topic, size=doc_concepts, replace=False)
        chosen = [(int(c), int(rng.integers(synonyms))) for c in concepts]
        identifier = f"{''.join(rng.choice(list(LETTERS), size=3))}{int(rng.integers(10 ** 5, 10 ** 6))}x{d}"
        tokens = [surface[c][s] for c, s in chosen] + [identifier]
        rng.shuffle(tokens)
        docs.append(" ".join(tokens))
        doc_concepts_out.append(chosen)
        identifiers.append(identifier)
    return {"docs": docs, "doc_concepts": doc_concepts_out, "identifiers": identifiers, "surface": surface, "synonyms": synonyms}


def paraphrase(corpus: dict, doc: int, rng, n_concepts: int = 6, keep: float = 0.3) -> str:
    """Some of the document's concepts. Each keeps the document's own word with probability `keep` and is
    otherwise written with a synonym the document did not use."""
    picks = rng.choice(len(corpus["doc_concepts"][doc]), size=n_concepts, replace=False)
    out = []
    for i in picks:
        concept, used = corpus["doc_concepts"][doc][int(i)]
        if rng.random() < keep:
            out.append(corpus["surface"][concept][used])
        else:
            out.append(corpus["surface"][concept][int(rng.choice([s for s in range(corpus["synonyms"]) if s != used]))])
    return " ".join(out)


def queries(corpus: dict, docs, kind: str, seed: int = 0) -> list:
    """[(query text, relevant doc id)] of one kind for the given documents."""
    rng = np.random.default_rng(seed)
    out = []
    for d in docs:
        d = int(d)
        if kind == "paraphrase":
            text = paraphrase(corpus, d, rng)
        elif kind == "keyword":
            text = corpus["identifiers"][d]
        elif kind == "mixed":
            text = paraphrase(corpus, d, rng, 3) + " " + corpus["identifiers"][d]
        else:
            raise ValueError(f"unknown query kind {kind!r}")
        out.append((text, d))
    return out
