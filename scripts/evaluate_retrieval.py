"""Measure how often each retrieval stage returns the page that answers a question.

A question counts as answered by a stage when one of the stage's top chunks comes
from an accepted source file and from a page in the reference range.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from sovereignlex.config import get_settings  # noqa: E402
from sovereignlex.retrieval.pipeline import retrieve_two_stage  # noqa: E402
from sovereignlex.retrieval.reranker import CrossEncoderReranker  # noqa: E402


def is_hit(chunks, sources: list[str], pages: list[int]) -> bool:
    return any(c.source in sources and c.page_number in pages for c in chunks)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions",
                        default=str(PROJECT_ROOT / "eval/questions.json"))
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--enable-llm-judge", action="store_true")
    parser.add_argument("--reranker", help="Cross-encoder model (default: from .env)")
    parser.add_argument("--output", default=str(PROJECT_ROOT / "eval/results.json"))
    args = parser.parse_args()

    settings = get_settings()
    reranker = CrossEncoderReranker(args.reranker or settings.cross_encoder_model_name)
    questions = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    stages = ["vector", "reranked"] + (["judge"] if args.enable_llm_judge else [])
    hits = {s: 0 for s in stages}
    rows = []

    for q in questions:
        result = retrieve_two_stage(
            query=q["question"],
            settings=settings,
            rerank_top_k=args.top_k,
            enable_llm_judge=args.enable_llm_judge,
            judge_top_k=args.top_k,
            reranker=reranker,
        )
        picks = {
            "vector": result.similarity_candidates[: args.top_k],
            "reranked": result.reranked_chunks[: args.top_k],
            "judge": result.final_chunks_selected[: args.top_k],
        }
        row = {"reference": q["reference"], "question": q["question"]}
        for s in stages:
            ok = is_hit(picks[s], q["sources"], q["pages"])
            hits[s] += ok
            row[s] = ok
            row[f"{s}_pages"] = [(c.source, c.page_number) for c in picks[s]]
        rows.append(row)
        marks = " ".join(f"{s}={'yes' if row[s] else 'no'}" for s in stages)
        print(f"{q['reference']:<18} {marks}")

    n = len(questions)
    summary = {s: round(hits[s] / n, 3) for s in stages}
    print("\nShare of questions with the right page in the top", args.top_k)
    for s in stages:
        print(f"  {s:<9} {hits[s]}/{n} = {summary[s]:.0%}")
    Path(args.output).write_text(
        json.dumps({"top_k": args.top_k,
                    "reranker": args.reranker or settings.cross_encoder_model_name,
                    "llm_judge": args.enable_llm_judge, "summary": summary,
                    "questions": rows},
                   indent=2, ensure_ascii=False),
        encoding="utf-8")


if __name__ == "__main__":
    main()
