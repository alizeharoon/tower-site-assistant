"""Command-line evaluation.

Examples
  python run_evaluation.py --retrieval-only                 # basic vs advanced retrieval (no LLM calls)
  python run_evaluation.py                                  # retrieval + all 12 tests + 3 custom tests
  python run_evaluation.py --cases T05,T06,T09 --judge      # a few cases, with LLM-judge scoring
Keys come from environment variables: GROQ_API_KEY (default provider) or GOOGLE_API_KEY (--provider gemini,
and for --embeddings gemini).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

from tower import config
from tower.agent import make_llm
from tower.evaluation import (evaluate_case, load_test_cases, retrieval_comparison, save_rows, timestamped)
from tower.knowledge import KnowledgeBase


def main() -> int:
    p = argparse.ArgumentParser(description="Evaluate the Tower Site Assistant")
    p.add_argument("--provider", choices=list(config.PROVIDERS), default=config.LLM_PROVIDER)
    p.add_argument("--model", default="", help="chat model name (default: the provider's default)")
    p.add_argument("--embeddings", choices=["gemini", "local"], default=config.DEFAULT_EMBEDDINGS)
    p.add_argument("--k", type=int, default=config.TOP_K)
    p.add_argument("--retrieval-only", action="store_true")
    p.add_argument("--cases", default="", help="comma-separated test IDs (default: all)")
    p.add_argument("--no-custom", action="store_true", help="skip our own unseen cases U01-U03")
    p.add_argument("--judge", action="store_true", help="score correctness/faithfulness with an LLM judge")
    p.add_argument("--vision", action="store_true", help="also cross-check OCR with the model's vision")
    p.add_argument("--rps", type=float, default=0.0, help="LLM requests per second (default: provider's)")
    args = p.parse_args()

    spec = config.PROVIDERS[args.provider]
    api_key = os.environ.get(spec["key"], "")
    google_key = os.environ.get("GOOGLE_API_KEY", "")
    settings = config.Settings(api_key=api_key, provider=args.provider, llm_model=args.model or spec["model"],
                               google_api_key=google_key, embeddings=args.embeddings, use_vision=args.vision,
                               requests_per_second=args.rps or spec["rps"])
    kb = KnowledgeBase(args.embeddings, google_key)

    print(f"== Retrieval comparison (k={args.k}, embeddings={args.embeddings})")
    comp = retrieval_comparison(kb, k=args.k)
    for r in comp["rows"]:
        print(f"{r['test_id']}: expected {r['expected_sections']} | basic {r['basic_sections']} | "
              f"advanced {r['advanced_sections']} (filter {r['model_filter']})")
    print("\n" + "metric".ljust(22) + "basic   advanced")
    for label in ("strict", "lenient"):
        for metric in ("precision", "recall", "mrr"):
            print(f"{label + ' ' + metric:<22}{comp['summary'][f'basic_{label}_{metric}']:<8}"
                  f"{comp['summary'][f'advanced_{label}_{metric}']}")
    print("\nNote:", comp["limitation"])
    out = timestamped("retrieval_comparison", "json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(comp, indent=2), encoding="utf-8")
    print("Saved", out)
    if args.retrieval_only:
        return 0

    if not api_key:
        print(f"\nSet {spec['key']} to run the agent tests.")
        return 1
    llm = make_llm(settings)
    wanted = {c.strip().upper() for c in args.cases.split(",") if c.strip()}
    cases = [c for c in load_test_cases(include_custom=not args.no_custom) if not wanted or c["test_id"] in wanted]
    rows = []
    for case in cases:
        print(f"\n== {case['test_id']}: {case['question']}")
        row = evaluate_case(case, kb, settings, llm=llm, use_judge=args.judge)
        rows.append(row)
        print(f"tools: {row['tool_trace']}\nsafety {row['safety_pass']} | tool selection {row['tool_selection_0_to_2']} | "
              f"evidence {row['evidence_recall']} | {row['seconds']}s\n{row['actual_answer'][:600]}")
    path = save_rows(rows, timestamped("evaluation_log"))
    print("\nSaved evaluation log:", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
