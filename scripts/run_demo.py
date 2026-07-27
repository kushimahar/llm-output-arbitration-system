#!/usr/bin/env python3
"""Runs all four scripted demo cases through the real pipeline and prints a
side-by-side summary -- the fastest way to see the system's whole story
(catching a factual error, a logic error, a missed sub-question, and giving
a clean bill of health) without opening the API or the UI.

Usage: python scripts/run_demo.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv

from src.demo_cases import DEMO_CASES
from src.graph import arbitrate
from src.storage import save_arbitration


def main():
    load_dotenv()
    print("Running all 4 demo cases through the arbitration pipeline...\n")

    rows = []
    for key, request in DEMO_CASES.items():
        result = arbitrate(request)
        save_arbitration(result)
        rows.append((key, request, result))

        print("=" * 78)
        print(f"{request.label}")
        print("-" * 78)
        confirmed_dims = {d for ci in result.verdict.confirmed_issues for d in ci.raised_by}
        for c in sorted(result.critiques, key=lambda c: c.dimension.value):
            flag = " <-- confirmed issue(s) here drove the verdict" if c.dimension in confirmed_dims else ""
            print(f"  {c.dimension.value:12s} {c.score:.1f}/5  (confidence {c.confidence:.1f}/5, "
                  f"{len(c.issues)} issue(s), {c.critic_model}){flag}")
        print(f"  disagreements detected: {len(result.disagreements)}")
        print(f"  VERDICT: {result.verdict.quality_score:.1f}/10  "
              f"(confidence {result.verdict.confidence:.1f}/5"
              f"{', short-circuited' if result.short_circuited else ''})")
        print(f"  {result.verdict.summary}")
        print()

    print("=" * 78)
    print("Summary")
    print("-" * 78)
    for key, request, result in rows:
        print(f"  {result.verdict.quality_score:5.1f}/10  {request.label}")


if __name__ == "__main__":
    main()
