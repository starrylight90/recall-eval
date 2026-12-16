# recall: a RAG pipeline you can regression-test

A small, dependency-free retrieval-augmented QA pipeline built around one idea: **score retrieval and generation separately**, so when quality drops you know which half broke.

```
docs -> chunk -> BM25 + vector (reciprocal rank fusion) -> answerer (cites chunks) -> evals
```

## What the eval measures

| Stage | Metric | Question it answers |
|---|---|---|
| Retrieval | hit-rate@k, MRR | Did the right evidence come back, and how high? |
| Generation | answer correctness | Does the answer contain the expected facts? |
| Generation | faithfulness | Is every answer sentence supported by the chunk it cites? |
| Generation | abstention accuracy | Does it refuse questions the documents can't answer? |

`python -m recall.cli eval` compares against `baseline.json` and exits non-zero on a regression, so it can gate CI.

## Run it

```powershell
python -m recall.cli ask "How often are production secrets rotated?"
python -m recall.cli eval                # hybrid, k=3, checks baseline
python -m recall.cli eval --mode bm25 --k 2     # try other configs; the gate logic is covered by a unit test
python -m unittest discover -s tests -v
```

## A real finding from building it

The first run showed retrieval hit-rate 1.0 but answer correctness 0.58. Retrieval was fine and the answerer abstained too often. Sweeping the abstention threshold showed a narrow good window (0.25-0.30): below it the system answers questions it shouldn't, above it it refuses answerable ones. That is exactly the trade-off the separate metrics expose.

## Honest limits

- The vector retriever is lexical TF-IDF, and the answerer is extractive. Both sit behind small interfaces (`Retriever.search`, `answer`) so an embedding model or an LLM can replace them and be scored by the same evals.
- The corpus is 4 short synthetic documents and 15 golden questions. It demonstrates the method; it is not a benchmark.
