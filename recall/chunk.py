from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Chunk:
    id: str
    doc: str
    text: str


def chunk_text(doc: str, text: str, max_words: int = 60, overlap: int = 10) -> list[Chunk]:
    """Split on paragraphs, then window long paragraphs with overlap."""
    chunks: list[Chunk] = []
    n = 0
    for para in (p.strip() for p in text.split("\n\n")):
        if not para or para.startswith("#"):
            continue
        words = para.split()
        start = 0
        while start < len(words):
            piece = words[start : start + max_words]
            chunks.append(Chunk(f"{doc}#{n}", doc, " ".join(piece)))
            n += 1
            if start + max_words >= len(words):
                break
            start += max_words - overlap
    return chunks


def load_corpus(folder: Path, **kw) -> list[Chunk]:
    out: list[Chunk] = []
    for f in sorted(folder.glob("*.md")):
        out += chunk_text(f.stem, f.read_text(encoding="utf-8"), **kw)
    return out
