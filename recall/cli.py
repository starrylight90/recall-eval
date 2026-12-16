import argparse
import json
import sys
from pathlib import Path

from .chunk import load_corpus
from .evals import check_regression, flat, load_golden, run_eval
from .generate import answer
from .retrieve import Retriever

ROOT = Path(__file__).resolve().parent.parent
DOCS, GOLDEN, BASELINE = ROOT / "data" / "docs", ROOT / "data" / "golden.json", ROOT / "baseline.json"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="recall")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("ask")
    a.add_argument("question")
    a.add_argument("--k", type=int, default=3)
    e = sub.add_parser("eval")
    e.add_argument("--mode", default="hybrid", choices=["bm25", "vector", "hybrid"])
    e.add_argument("--k", type=int, default=3)
    e.add_argument("--update-baseline", action="store_true")
    args = p.parse_args(argv)
    chunks = load_corpus(DOCS)
    if args.cmd == "ask":
        hits = Retriever(chunks).search(args.question, args.k)
        ans = answer(args.question, hits)
        print(ans.text, ans.citations or "")
        return 0
    report = run_eval(chunks, load_golden(GOLDEN), args.mode, args.k)
    print(json.dumps({k: v for k, v in report.items() if k != "failures"}, indent=2))
    for f in report["failures"]:
        print("FAIL", json.dumps(f))
    if args.update_baseline:
        BASELINE.write_text(json.dumps({"metrics": flat(report)}, indent=2))
        print("baseline updated")
        return 0
    if BASELINE.exists():
        bad = check_regression(report, json.loads(BASELINE.read_text()))
        if bad:
            print("REGRESSION:\n  " + "\n  ".join(bad))
            return 1
        print("No regression vs baseline.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
