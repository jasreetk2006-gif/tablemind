"""Turn per-question records into accuracy tables and an error report."""

from __future__ import annotations

import csv
import json
import math
from collections import Counter
from pathlib import Path

from .benchmark import CATEGORIES
from .error_analysis import LABELS


def wilson(correct: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a proportion; behaves well for small samples."""
    if total == 0:
        return (0.0, 0.0)
    p = correct / total
    denominator = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return (max(0.0, centre - half), min(1.0, centre + half))


def accuracy(records: list[dict]) -> dict:
    correct, total = sum(r["correct"] for r in records), len(records)
    low, high = wilson(correct, total)
    return {"correct": correct, "total": total, "accuracy": correct / total if total else None,
            "ci95": [round(low, 4), round(high, 4)]}


def summarise(records: list[dict], config: dict) -> dict:
    def group(key, order=None):
        names = order or sorted({r[key] for r in records})
        return {n: accuracy([r for r in records if r[key] == n]) for n in names
                if any(r[key] == n for r in records)}

    answerable = [r for r in records if r["category"] != "unanswerable"]
    unanswerable = [r for r in records if r["category"] == "unanswerable"]

    def rate(items, predicate):
        return sum(map(predicate, items)) / len(items) if items else None

    return {
        "config": config,
        "overall": accuracy(records),
        "answerable_only": accuracy(answerable),
        "by_category": group("category", CATEGORIES),
        "by_dataset": group("dataset"),
        "false_refusal_rate": rate(answerable, lambda r: r["status"] == "insufficient_data"),
        "no_answer_rate": rate(answerable, lambda r: r["status"] in ("unsupported", "error")),
        "hallucination_rate": rate(unanswerable, lambda r: r["status"] == "answered"),
        "refusal_stages": dict(Counter(
            r["stage"] for r in records if r["status"] == "insufficient_data")),
        "error_labels": dict(Counter(r["error_label"] for r in records if not r["correct"]).most_common()),
        "system_errors": sum(r["error_label"] == "system_error" for r in records),
    }


def _table(title: str, groups: dict) -> list[str]:
    lines = [f"## {title}", "", "| Group | Correct | Accuracy | 95% CI |", "|---|---|---|---|"]
    for name, g in groups.items():
        lines.append(f"| {name} | {g['correct']}/{g['total']} | {g['accuracy']:.1%} | "
                     f"{g['ci95'][0]:.0%}–{g['ci95'][1]:.0%} |")
    return lines + [""]


def markdown(summary: dict, records: list[dict]) -> str:
    config = summary["config"]
    lines = [f"# Evaluation report: {config['run_name']}", "",
             f"Configuration: `{json.dumps(config)}`", ""]
    if config["system"] == "oracle":
        lines += [f"> **Executor check only.** The oracle runs hand-written reference plans "
                  f"({config['questions_with_plans']} of {config['questions']} questions have one; the "
                  "rest are refused by construction). It measures no model.", ""]
    if summary["system_errors"]:
        lines += [f"> **Invalid run:** {summary['system_errors']} question(s) failed with API errors. "
                  "Fix the cause and rerun before quoting any number.", ""]
    lines += _table("Overall", {"all": summary["overall"], "answerable": summary["answerable_only"]})
    lines += _table("By reasoning category", summary["by_category"])
    lines += _table("By dataset", summary["by_dataset"])

    def percent(value):
        return "n/a" if value is None else f"{value:.1%}"

    lines += ["## Reliability", "",
              f"- False refusal rate (answerable questions refused): {percent(summary['false_refusal_rate'])}",
              f"- Answerable questions with no usable answer (unsupported or error): "
              f"{percent(summary['no_answer_rate'])}",
              f"- Hallucination rate (unanswerable questions answered): {percent(summary['hallucination_rate'])}",
              f"- Refusals by stage: `{json.dumps(summary['refusal_stages'])}`",
              ""]
    lines += ["## Failure modes (automatic first-pass labels)", ""]
    if not summary["error_labels"]:
        lines += ["No incorrect answers.", ""]
    else:
        lines += ["| Label | Count | Meaning |", "|---|---|---|"]
        lines += [f"| {k} | {v} | {LABELS[k]} |" for k, v in summary["error_labels"].items()]
        lines += ["", "## Incorrect answers", ""]
        for r in records:
            if not r["correct"]:
                lines += [f"### {r['id']} ({r['category']}, {r['error_label']})",
                          f"- Question: {r['question']}",
                          f"- Expected: `{r['gold']}`",
                          f"- Got ({r['status']}): {r['prediction_text'][:300]}", ""]
    return "\n".join(lines)


def write_reports(directory: Path, records: list[dict], config: dict) -> dict:
    directory.mkdir(parents=True, exist_ok=True)
    summary = summarise(records, config)
    with (directory / "records.jsonl").open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, default=str) + "\n")
    (directory / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (directory / "report.md").write_text(markdown(summary, records), encoding="utf-8")
    fields = ["id", "dataset", "category", "question", "gold", "status", "prediction_text",
              "error_label", "stage", "plan", "manual_label", "notes"]
    with (directory / "errors.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for record in records:
            if not record["correct"]:
                writer.writerow({**record, "plan": json.dumps(record["plan"]),
                                 "manual_label": "", "notes": ""})
    return summary
