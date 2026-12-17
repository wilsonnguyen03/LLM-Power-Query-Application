"""Evaluate retrieval and end-to-end answer accuracy on eval/eval_set.json.

    python eval/run_eval.py                 # retrieval ablation + full pipeline
    python eval/run_eval.py --no-gen        # retrieval only (fast)

Metrics
  Recall@k   fraction of answerable questions where one of the top-k
             passages contains every string in the question's `must` list.
  Answer     fraction of answerable questions whose generated answer
             contains an accepted answer string.
  Abstain    fraction of unanswerable questions where the system declined.
  Overall    correct / total across answerable and unanswerable questions.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))
import rag  # noqa: E402
from sentence_transformers import SentenceTransformer  # noqa: E402


def norm(t):
    # whitespace-insensitive: '38, 000-word' should match '38,000'
    return "".join(t.lower().split())


def matches(answer, accepted):
    return any(norm(a) in norm(answer) for a in accepted)


def hit(passages, must):
    return any(all(m.lower() in p["text"].lower() for m in must) for p in passages)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-gen", action="store_true")
    ap.add_argument("--k", type=int, default=rag.DEFAULT_PASSAGES)
    ap.add_argument("--model", default="reader", help='"reader" (extractive) or an HF chat model id')
    ap.add_argument("--set", default="eval_set.json", help="eval_set.json (dev) or heldout_set.json (test)")
    args = ap.parse_args()

    spec = json.load(open(ROOT / "eval" / args.set, encoding="utf8"))
    questions = spec["questions"]
    answerable = [q for q in questions if q.get("answerable", True)]
    unanswerable = [q for q in questions if not q.get("answerable", True)]

    pages = rag.extract_pages(open(ROOT / spec["document"], "rb").read())
    chunks = rag.chunk_pages(pages)
    print(f"{len(pages)} pages -> {len(chunks)} chunks")

    embed_model = SentenceTransformer(rag.EMBED_MODEL)
    cache = ROOT / "eval" / ".vectors.npy"
    if cache.exists() and np.load(cache).shape[0] == len(chunks):
        vectors = np.load(cache)
    else:
        vectors = rag.embed(embed_model, [c["text"] for c in chunks])
        np.save(cache, vectors)
    reranker = rag.load_reranker()

    configs = {
        "dense only": dict(use_bm25=False, reranker=None),
        "dense + BM25": dict(use_bm25=True, reranker=None),
        "dense + BM25 + rerank": dict(use_bm25=True, reranker=reranker),
    }
    print(f"\n{'retrieval config':26s} Recall@1 Recall@3 Recall@5")
    retrievers = {}
    for name, cfg in configs.items():
        r = rag.Retriever(chunks, embed_model, vectors=vectors, **cfg)
        retrievers[name] = r
        res = [r.search(q["q"], 5) for q in answerable]
        rec = [np.mean([hit(p[:k], q["must"]) for p, q in zip(res, answerable)]) for k in (1, 3, 5)]
        print(f"{name:26s} {rec[0]:8.2f} {rec[1]:8.2f} {rec[2]:8.2f}")

    final = retrievers["dense + BM25 + rerank"]
    top_a = [final.search(q["q"], 1)[0]["score"] for q in answerable]
    top_u = [final.search(q["q"], 1)[0]["score"] for q in unanswerable]
    print(f"\nTop rerank score  answerable: min {min(top_a):.2f} median {np.median(top_a):.2f}"
          f"   unanswerable: median {np.median(top_u):.2f} max {max(top_u):.2f}")
    print(f"Abstain threshold in use: {final.min_score}")
    if args.no_gen:
        return

    gen = rag.load_reader() if args.model == "reader" else rag.load_generator(args.model)
    ok_a, fails = 0, []
    for q in answerable:
        ans, passes = rag.answer_query(final, gen, q["q"], args.k)
        good = matches(ans, q["ans"])
        ok_a += good
        if not good:
            fails.append((q["q"], ans, [p["page"] for p in passes]))
    ok_u = sum(rag.answer_query(final, gen, q["q"], args.k)[0] == rag.NOT_FOUND for q in unanswerable)

    n = len(questions)
    print(f"\nAnswer accuracy  {ok_a}/{len(answerable)} = {ok_a/len(answerable):.0%}")
    print(f"Abstain accuracy {ok_u}/{len(unanswerable)} = {ok_u/len(unanswerable):.0%}")
    print(f"OVERALL          {ok_a+ok_u}/{n} = {(ok_a+ok_u)/n:.0%}")
    for q, a, pg in fails:
        print(f"  MISS  {q[:68]}\n        -> {a[:100]!r} (pages {pg})")


if __name__ == "__main__":
    main()
