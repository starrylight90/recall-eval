import re
from dataclasses import dataclass, field

from .chunk import Chunk
from .retrieve import tokenize


@dataclass
class Answer:
    text: str
    citations: list[str] = field(default_factory=list)
    abstained: bool = False


def sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def answer(question: str, hits: list[tuple[Chunk, float]], min_overlap: float = 0.3) -> Answer:
    """Extractive answerer: returns the best-supported sentence and cites its chunk.
    Abstains when the evidence barely overlaps the question. A real LLM can replace this
    function; the evals only depend on the Answer shape."""
    q = set(tokenize(question))
    best, best_score, best_chunk = None, 0.0, None
    for chunk, _ in hits:
        for s in sentences(chunk.text):
            toks = set(tokenize(s))
            score = len(q & toks) / max(len(q), 1)
            if score > best_score:
                best, best_score, best_chunk = s, score, chunk
    if best is None or best_score < min_overlap:
        return Answer("I don't have enough information in the documents to answer that.", [], True)
    return Answer(best, [best_chunk.id])
