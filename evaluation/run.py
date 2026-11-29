"""Run one system over the benchmark.

    python -m evaluation.run --system oracle     # executor sanity check
    python -m evaluation.run --system rules      # offline baseline
    python -m evaluation.run --system planner    # LLM plan + Pandas execution
    python -m evaluation.run --system direct     # LLM reads the whole table
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

from tablemind import load_table
from tablemind.errors import LLMError
from tablemind.llm import LLMClient

from .benchmark import QUESTIONS, read_truth_frame
from .error_analysis import classify
from .make_data import generate
from .report import write_reports
from .scoring import is_correct
from .systems import build_system

MAX_CONSECUTIVE_API_ERRORS = 3


class AmbiguousQuestion(Exception):
    pass


def check_unambiguous(questions, paths: dict) -> None:
    """Fail before any model call if the data size creates a tie."""
    truth = {name: read_truth_frame(path) for name, path in paths.items()}
    for q in questions:
        try:
            q.answer(truth[q.dataset])
        except AssertionError as exc:
            raise AmbiguousQuestion(
                f"At this --sales-rows value, {q.id} has no unique answer ({exc}). "
                "Sizes 25, 50, 100, 150, 300, 600 and 1000 are tested.") from None


def evaluate(system, system_name: str, questions, paths: dict) -> list[dict]:
    tables = {name: load_table(path, name=name) for name, path in paths.items()}
    truth = {name: read_truth_frame(path) for name, path in paths.items()}
    records, api_errors = [], 0
    for q in questions:
        gold = q.answer(truth[q.dataset])
        try:
            prediction = system.run(q, tables[q.dataset])
        except Exception as exc:  # a crash is a bug: record it loudly and stop
            raise RuntimeError(f"The system crashed on question {q.id}: {exc!r}") from exc
        correct = is_correct(q, gold, prediction)
        label = "" if correct else classify(q, prediction, system_name, tables[q.dataset].columns)
        api_errors = api_errors + 1 if label == "system_error" else 0
        if api_errors >= MAX_CONSECUTIVE_API_ERRORS:
            raise LLMError(f"Stopping after repeated API errors: {prediction.text}")
        records.append({
            "id": q.id, "dataset": q.dataset, "category": q.category, "question": q.question,
            "gold": "insufficient_data" if q.kind == "insufficient" else gold,
            "status": prediction.status, "correct": correct, "error_label": label,
            "prediction_text": prediction.text, "plan": prediction.plan, "stage": prediction.stage,
            "repairs": prediction.repairs, "warnings": prediction.warnings,
        })
    return records


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--system", required=True, choices=["oracle", "rules", "planner", "direct"])
    parser.add_argument("--max-repairs", type=int, help="plan repair attempts (default 1)")
    parser.add_argument("--no-linking", action="store_true", help="ablation: no schema/value hints")
    parser.add_argument("--no-guard", action="store_true", help="ablation: no missing-year check")
    parser.add_argument("--sales-rows", type=int, default=150, help="size experiment (minimum 25)")
    parser.add_argument("--limit", type=int, help="only the first N questions (smoke test)")
    parser.add_argument("--bare", action="store_true",
                        help="planner with no repair, linking or guard: the fair match for 'direct'")
    parser.add_argument("--overwrite", action="store_true", help="replace an existing run folder")
    parser.add_argument("--run-name", help="output folder name under results/")
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--no-cache", action="store_true", help="always call the model (for repeat trials)")
    args = parser.parse_args(argv)
    if args.sales_rows < 25:
        parser.error("--sales-rows must be at least 25 (lookup questions use those orders)")
    if args.bare and args.system != "planner":
        parser.error("--bare applies to --system planner")
    if args.bare:
        args.max_repairs, args.no_linking, args.no_guard = 0, True, True
    changed = args.max_repairs is not None or args.no_linking or args.no_guard
    if changed and args.system in ("oracle", "direct"):
        parser.error(f"pipeline options do not apply to --system {args.system}")
    if args.no_linking and args.system == "rules":
        parser.error("the rules planner depends on linking")
    pipeline = args.system in ("planner", "rules")
    repairs = 1 if args.max_repairs is None else args.max_repairs

    client = None
    try:
        if args.system in ("planner", "direct"):
            cache = None if args.no_cache else args.out / "llm_cache.jsonl"
            client = LLMClient.from_env(cache_path=cache)
        system = build_system(args.system, client, repairs,
                              not args.no_linking, not args.no_guard)
        # Ablations get their own folder so they never overwrite the main run.
        suffixes = [(client, f"-{client.model}" if client else ""),
                    (args.bare, "-bare"),
                    (not args.bare and repairs != 1, f"-repairs{repairs}"),
                    (not args.bare and args.no_linking, "-nolinking"),
                    (not args.bare and args.no_guard, "-noguard"),
                    (args.sales_rows != 150, f"-rows{args.sales_rows}"),
                    (args.limit, f"-first{args.limit}")]
        name = args.run_name or args.system + "".join(s for used, s in suffixes if used)
        name = name.replace("/", "_").replace(":", "_")
        if (args.out / name / "records.jsonl").exists() and not args.overwrite:
            print(f"Error: {args.out / name} already holds a run. Use --run-name (e.g. for a "
                  "second trial) or --overwrite.", file=sys.stderr)
            return 1
        questions = QUESTIONS[: args.limit]
        with tempfile.TemporaryDirectory() as directory:
            paths = generate(Path(directory), n_sales=args.sales_rows)
            check_unambiguous(questions, paths)
            records = evaluate(system, args.system, questions, paths)
    except (LLMError, AmbiguousQuestion) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    config = {
        "run_name": name, "system": args.system, "model": client.model if client else None,
        "provider": client.provider if client else None,
        "max_repairs": repairs if pipeline else None,
        "linking": not args.no_linking if pipeline else None,
        "guard": not args.no_guard if pipeline else None,
        "sales_rows": args.sales_rows, "questions": len(records),
        "questions_with_plans": sum(q.plan is not None for q in questions),
    }
    if client:
        # Cached replies cost nothing, so these count only new calls.
        config.update(new_api_calls=client.calls, input_tokens=client.input_tokens,
                      output_tokens=client.output_tokens)
    summary = write_reports(args.out / name, records, config)

    print(f"\n{name}: {summary['overall']['correct']}/{summary['overall']['total']} correct")
    for category, g in summary["by_category"].items():
        print(f"  {category:13} {g['correct']:>3}/{g['total']:<3} {g['accuracy']:.1%}")
    if summary["system_errors"]:
        print(f"  WARNING: {summary['system_errors']} API errors; this run is not valid.")
    print(f"Report: {args.out / name / 'report.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
