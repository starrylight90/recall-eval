import math
import re
from collections import Counter

from .chunk import Chunk

STOP = set("a an the of to in on for and or is are be by with at as it that this from within after before must can".split())


def tokenize(s: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", s.lower()) if t not in STOP]


class BM25:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks, self.k1, self.b = chunks, k1, b
        self.tf = [Counter(tokenize(c.text)) for c in chunks]
        self.len = [sum(t.values()) for t in self.tf]
        self.avg = sum(self.len) / max(len(chunks), 1)
        df: Counter = Counter()
        for t in self.tf:
            df.update(t.keys())
        n = len(chunks)
        self.idf = {w: math.log(1 + (n - d + 0.5) / (d + 0.5)) for w, d in df.items()}

    def scores(self, query: str) -> list[float]:
        q = tokenize(query)
        out = []
        for tf, ln in zip(self.tf, self.len):
            s = 0.0
            for w in q:
                if w in tf:
                    f = tf[w]
                    s += self.idf[w] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * ln / self.avg))
            out.append(s)
        return out


class TfidfCosine:
    """Lexical vector retriever. The interface matches an embedding retriever, so a real
    embedding model can replace it without touching the evals."""

    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        docs = [Counter(tokenize(c.text)) for c in chunks]
        df: Counter = Counter()
        for d in docs:
            df.update(d.keys())
        n = len(chunks)
        self.idf = {w: math.log((1 + n) / (1 + x)) + 1 for w, x in df.items()}
        self.vecs = [self._vec(d) for d in docs]

    def _vec(self, counts: Counter) -> dict[str, float]:
        v = {w: (1 + math.log(c)) * self.idf.get(w, 0.0) for w, c in counts.items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {w: x / norm for w, x in v.items()}

    def scores(self, query: str) -> list[float]:
        q = self._vec(Counter(tokenize(query)))
        return [sum(w * v.get(t, 0.0) for t, w in q.items()) for v in self.vecs]


def rank(scores: list[float]) -> list[int]:
    return sorted(range(len(scores)), key=lambda i: -scores[i])


class Retriever:
    def __init__(self, chunks: list[Chunk], mode: str = "hybrid"):
        self.chunks, self.mode = chunks, mode
        self.bm25, self.vec = BM25(chunks), TfidfCosine(chunks)

    def search(self, query: str, k: int = 3) -> list[tuple[Chunk, float]]:
        if self.mode == "bm25":
            s = self.bm25.scores(query)
            order = rank(s)
        elif self.mode == "vector":
            s = self.vec.scores(query)
            order = rank(s)
        else:  # reciprocal rank fusion
            fused = [0.0] * len(self.chunks)
            for sc in (self.bm25.scores(query), self.vec.scores(query)):
                for pos, i in enumerate(rank(sc)):
                    if sc[i] > 0:
                        fused[i] += 1 / (60 + pos + 1)
            s, order = fused, rank(fused)
        return [(self.chunks[i], s[i]) for i in order[:k] if s[i] > 0]
