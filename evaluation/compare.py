"""Paired comparison of two runs on the same questions (exact McNemar test).

    python -m evaluation.compare results/direct-MODEL results/planner-MODEL
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path


def mcnemar_exact(only_a: int, only_b: int) -> float:
    """Two-sided p-value. Only questions where exactly one system is right carry information."""
    n = only_a + only_b
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(only_a, only_b) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def _load(directory: Path):
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    lines = (directory / "records.jsonl").read_text(encoding="utf-8").splitlines()
    return summary, {r["id"]: r for r in map(json.loads, lines)}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_a", type=Path)
    parser.add_argument("run_b", type=Path)
    args = parser.parse_args(argv)
    (summary_a, a), (summary_b, b) = _load(args.run_a), _load(args.run_b)
    if set(a) != set(b) or summary_a["config"]["sales_rows"] != summary_b["config"]["sales_rows"]:
        print("Error: the runs used different questions or data sizes.", file=sys.stderr)
        return 1
    if summary_a["system_errors"] or summary_b["system_errors"]:
        print("Error: a run contains API errors. Rerun it first.", file=sys.stderr)
        return 1

    only_a = [i for i in a if a[i]["correct"] and not b[i]["correct"]]
    only_b = [i for i in a if b[i]["correct"] and not a[i]["correct"]]
    name_a, name_b = summary_a["config"]["run_name"], summary_b["config"]["run_name"]
    print(f"{'category':14}{name_a[:24]:>26}{name_b[:24]:>26}")
    for category, g in summary_a["by_category"].items():
        other = summary_b["by_category"][category]
        print(f"{category:14}{g['accuracy']:>26.1%}{other['accuracy']:>26.1%}")
    print(f"{'overall':14}{summary_a['overall']['accuracy']:>26.1%}{summary_b['overall']['accuracy']:>26.1%}")
    print(f"\nOnly {name_a} correct ({len(only_a)}): {', '.join(only_a) or '-'}")
    print(f"Only {name_b} correct ({len(only_b)}): {', '.join(only_b) or '-'}")
    print(f"Exact McNemar p = {mcnemar_exact(len(only_a), len(only_b)):.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
