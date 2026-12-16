"""Retrieval and generation are scored separately so a regression can be located:
retrieval metrics say whether the right evidence was fetched; generation metrics say
whether the answer is correct, grounded in the cited evidence, and abstains when it should."""
import json
from pathlib import Path

from .chunk import Chunk
from .generate import answer, sentences
from .retrieve import Retriever, tokenize


def relevant_ids(chunks: list[Chunk], phrase: str) -> set[str]:
    return {c.id for c in chunks if phrase.lower() in c.text.lower()}


def grounded(ans_text: str, cited: list[Chunk], threshold: float = 0.8) -> bool:
    """Every answer sentence must be mostly covered by the text of a cited chunk."""
    if not cited:
        return False
    cited_tokens = set()
    for c in cited:
        cited_tokens |= set(tokenize(c.text))
    for s in sentences(ans_text):
        toks = tokenize(s)
        if toks and sum(t in cited_tokens for t in toks) / len(toks) < threshold:
            return False
    return True


def run_eval(chunks: list[Chunk], golden: list[dict], mode: str = "hybrid", k: int = 3) -> dict:
    ret = Retriever(chunks, mode)
    by_id = {c.id: c for c in chunks}
    hits_at_k, rr = [], []
    correct, faithful, abstain_ok = [], [], []
    failures = []
    for g in golden:
        hits = ret.search(g["q"], k)
        ans = answer(g["q"], hits)
        if g.get("answerable", True):
            rel = relevant_ids(chunks, g["must_contain"])
            ids = [c.id for c, _ in hits]
            hit = any(i in rel for i in ids)
            hits_at_k.append(hit)
            rr.append(next((1 / (p + 1) for p, i in enumerate(ids) if i in rel), 0.0))
            ok = not ans.abstained and all(p.lower() in ans.text.lower() for p in g["answer_has"])
            correct.append(ok)
            faithful.append(grounded(ans.text, [by_id[i] for i in ans.citations]) if not ans.abstained else False)
            if not (hit and ok):
                failures.append({"q": g["q"], "retrieved": ids, "answer": ans.text})
        else:
            abstain_ok.append(ans.abstained)
            if not ans.abstained:
                failures.append({"q": g["q"], "should_abstain": True, "answer": ans.text})
    mean = lambda xs: round(sum(xs) / len(xs), 4) if xs else 0.0
    return {
        "mode": mode,
        "k": k,
        "retrieval": {"hit_rate@k": mean(hits_at_k), "mrr": mean(rr)},
        "generation": {
            "answer_correctness": mean(correct),
            "faithfulness": mean(faithful),
            "abstention_accuracy": mean(abstain_ok),
        },
        "failures": failures,
    }


def flat(report: dict) -> dict:
    return {**{f"retrieval.{k}": v for k, v in report["retrieval"].items()},
            **{f"generation.{k}": v for k, v in report["generation"].items()}}


def check_regression(report: dict, baseline: dict, tolerance: float = 0.02) -> list[str]:
    """Return one message per metric that dropped more than tolerance below baseline."""
    cur, base = flat(report), baseline["metrics"]
    return [f"{m}: {cur[m]:.3f} < baseline {v:.3f}" for m, v in base.items() if cur[m] < v - tolerance]


def load_golden(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))
