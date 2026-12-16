import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from recall.chunk import chunk_text, load_corpus
from recall.evals import check_regression, flat, grounded, load_golden, run_eval
from recall.generate import answer
from recall.retrieve import BM25, Retriever

ROOT = Path(__file__).resolve().parent.parent
CHUNKS = load_corpus(ROOT / "data" / "docs")
GOLDEN = load_golden(ROOT / "data" / "golden.json")


class Tests(unittest.TestCase):
    def test_chunk_overlap_and_ids(self):
        text = " ".join(f"w{i}" for i in range(100))
        cs = chunk_text("d", text, max_words=40, overlap=10)
        self.assertEqual([c.id for c in cs], ["d#0", "d#1", "d#2"])
        self.assertEqual(cs[0].text.split()[-10:], cs[1].text.split()[:10])

    def test_bm25_ranks_relevant_chunk_first(self):
        s = BM25(CHUNKS).scores("canary traffic percent")
        self.assertIn("deploys", CHUNKS[s.index(max(s))].id)

    def test_abstains_on_unanswerable(self):
        q = "Who is the CEO?"
        self.assertTrue(answer(q, Retriever(CHUNKS).search(q)).abstained)

    def test_grounding_rejects_unsupported_text(self):
        self.assertFalse(grounded("Refunds take 90 hours via cryptocurrency.", [CHUNKS[0]]))
        self.assertFalse(grounded("anything", []))

    def test_baseline_passes_and_gate_catches_regression(self):
        good = run_eval(CHUNKS, GOLDEN, "hybrid", 3)
        base = {"metrics": flat(good)}
        self.assertEqual(check_regression(good, base), [])
        bad = run_eval(CHUNKS, GOLDEN, "hybrid", 1)
        bad["retrieval"]["hit_rate@k"] = 0.1
        self.assertTrue(check_regression(bad, base))

    def test_quality_floor(self):
        r = run_eval(CHUNKS, GOLDEN, "hybrid", 3)
        self.assertGreaterEqual(r["retrieval"]["hit_rate@k"], 0.9)
        self.assertGreaterEqual(r["generation"]["abstention_accuracy"], 0.9)


if __name__ == "__main__":
    unittest.main()
