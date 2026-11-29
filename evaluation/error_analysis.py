"""Assign a first-pass failure label to each incorrect answer.

The labels are heuristics: a wrong prediction is compared with the reference plan
to find the first visible difference. They are a starting point for manual review
(see the empty `manual_label` column in errors.csv), not a diagnosis.
"""

from __future__ import annotations

import json

from .benchmark import Question
from .systems import Prediction

LABELS = {
    "system_error": "The model API failed; not a reasoning error",
    "hallucinated_answer": "Answered although the data cannot support an answer",
    "false_refusal": "Refused although the question is answerable",
    "unsupported_question": "The offline planner could not interpret the question",
    "invalid_plan": "No valid, executable plan was produced",
    "unreadable_reply": "The model reply was cut off or had no readable answer",
    "wrong_refusal_reason": "Refused only because a faulty plan matched no data",
    "wrong_columns": "Plan did not use a column that the reference plan needs",
    "wrong_filter": "Plan filtered on different conditions",
    "wrong_operation": "Plan used different operations or functions",
    "wrong_ranking_direction": "Plan ranked in the opposite direction or kept a different count",
    "wrong_answer_selection": "Plan resembles the reference but returned a different value or column",
    "wrong_value": "Direct model stated a wrong number (arithmetic or row selection)",
    "wrong_entity": "Direct model named the wrong item(s)",
}


def _references(node, found: set) -> set:
    """All column names mentioned anywhere in a list of steps."""
    if isinstance(node, dict):
        for key, value in node.items():
            if key in ("column", "by", "key", "index", "columns", "values", "args"):
                for item in value if isinstance(value, list) else [value]:
                    if isinstance(item, str):
                        found.add(item.lower())
                    else:
                        _references(item, found)
            else:
                _references(value, found)
    elif isinstance(node, list):
        for item in node:
            _references(item, found)
    return found


def _literal(value) -> str:
    """So that 1007, 1007.0 and "1007" compare as equal."""
    try:
        return repr(float(value))
    except (TypeError, ValueError):
        return str(value).strip().lower()


def _filters(plan: dict) -> set:
    out = set()
    for step in plan.get("steps", []):
        if step["op"] == "filter":
            value = step["value"]
            if isinstance(value, list):
                value = sorted(_literal(v) for v in value)
            elif not isinstance(value, dict):
                value = _literal(value)
            out.add(json.dumps([step["cmp"], value], sort_keys=True))
    return out


def _operations(plan: dict) -> list:
    out = []
    for step in plan.get("steps", []):
        if step["op"] == "aggregate":
            out += [f"aggregate:{m['fn']}" for m in step["metrics"]]
        elif step["op"] == "derive":
            out.append(f"derive:{step['fn']}")
        elif step["op"] not in ("filter", "sort"):
            out.append(step["op"])
    return sorted(out)


def _ranking(plan: dict) -> list:
    return [(s.get("order", "desc"), s.get("n", 1)) for s in plan.get("steps", []) if s["op"] == "top"]


def classify(question: Question, prediction: Prediction, system: str, source_columns) -> str:
    if prediction.stage == "llm":
        return "system_error"
    if prediction.stage == "parse":
        return "unreadable_reply"
    if question.kind == "insufficient" and prediction.status == "insufficient_data":
        return "wrong_refusal_reason"
    if question.kind == "insufficient" and prediction.status == "answered":
        return "hallucinated_answer"
    if prediction.status == "unsupported":
        return "unsupported_question"
    if question.kind != "insufficient" and prediction.status == "insufficient_data":
        return "false_refusal"
    if system == "direct":
        if prediction.status == "error":
            return "unreadable_reply"
        return "wrong_value" if question.kind == "number" else "wrong_entity"
    if prediction.status == "error" or not prediction.plan or not question.plan:
        return "invalid_plan"

    source = {c.lower() for c in source_columns}
    got, want = prediction.plan, question.plan
    needed = (_references(want["steps"], set()) | {c.lower() for c in want["answer_columns"]}) & source
    used = _references(got.get("steps", []), set()) | {c.lower() for c in got.get("answer_columns", [])}
    if needed - used:
        return "wrong_columns"
    if _filters(got) != _filters(want):
        return "wrong_filter"
    if _operations(got) != _operations(want):
        return "wrong_operation"
    if _ranking(got) != _ranking(want):
        return "wrong_ranking_direction"
    return "wrong_answer_selection"
