#!/usr/bin/env python3
"""CLI report for pedigree-collapse analysis (parts 1-2).

Writes experiments/cgm_pedigree_collapse_analysis_results.txt.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

_EXP = Path(__file__).resolve().parent
_REPO = _EXP.parent
if str(_EXP) not in sys.path:
    sys.path.insert(0, str(_EXP))
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from cgm_pedigree_collapse_analysis_1 import run_analysis_1
from cgm_pedigree_collapse_analysis_2 import run_analysis_2
from cgm_pedigree_collapse_analysis_common import RESULTS_PATH


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--part",
        type=int,
        choices=(1, 2),
        default=None,
        help="Run only report part 1 or 2 (debug)",
    )
    parser.add_argument("--output", type=Path, default=RESULTS_PATH)
    parser.add_argument("--pair-trials", type=int, default=4000)
    parser.add_argument("--horizon", type=int, default=20000)
    parser.add_argument("--pedigree-trials", type=int, default=64)
    parser.add_argument("--generations", type=int, default=24)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    if min(args.pair_trials, args.horizon, args.pedigree_trials) < 1:
        parser.error("Trial counts and horizon must be positive")
    if not 0 <= args.generations <= 60:
        parser.error("Generations must lie between 0 and 60")
    if args.seed < 0:
        parser.error("Seed must be nonnegative")

    lines: list[str] = []
    if args.part in (None, 1):
        lines.extend(run_analysis_1(args))
        if args.part is None:
            lines.append("")
            lines.append("=" * 5)
            lines.append("")
    if args.part in (None, 2):
        lines.extend(run_analysis_2(args))

    text = "\n".join(lines) + "\n"
    for line in lines:
        print(line)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(text, encoding="utf-8")
    print(f"\nResults written to {args.output.resolve()}")


if __name__ == "__main__":
    raise SystemExit(main())
