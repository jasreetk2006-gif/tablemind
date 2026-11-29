"""Compare a prediction with ground truth. The same rules apply to every system."""

from __future__ import annotations

import math

from tablemind.linking import tokens

from .benchmark import Question
from .systems import Prediction

# Absolute tolerance: forgives rounding to two decimals, nothing larger.
TOLERANCE = 0.0051


def to_number(value) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, str):
        value = value.strip().replace(",", "").strip("$%")
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def normalise(value) -> str:
    if isinstance(value, bool):
        return "yes" if value else "no"
    number = to_number(value)
    if number is not None:
        return str(int(number)) if number.is_integer() else f"{number:.12g}"
    return " ".join(str(value).strip().lower().split())


def is_correct(question: Question, gold, prediction: Prediction) -> bool:
    kind = question.kind
    if kind == "insufficient":
        if prediction.status != "insufficient_data":
            return False
        # An executor refusal (e.g. an empty filter) earns credit only where the
        # reference solution also discovers the gap while executing. Otherwise a
        # broken plan would score as a correct refusal.
        return prediction.stage != "executor" or question.plan is not None
    if prediction.status != "answered" or not prediction.rows:
        return False
    rows, columns = prediction.rows, prediction.answer_columns

    if kind == "number":
        if len(rows) != 1:
            return False
        # Exactly one number may be offered (ID columns aside), so listing several
        # candidates never counts.
        values = [c for c in columns if "id" not in tokens(c)] or columns
        numbers = [n for n in (to_number(rows[0].get(c)) for c in values) if n is not None]
        return len(numbers) == 1 and abs(numbers[0] - float(gold)) <= TOLERANCE
    if kind == "entity":
        if len(rows) != 1:
            return False
        cells = [rows[0].get(c) for c in columns]
        if normalise(gold) not in {normalise(v) for v in cells}:
            return False
        # Extra cells may only be supporting numbers or names the question already gave.
        asked = question.question.lower()
        return all(normalise(v) == normalise(gold) or to_number(v) is not None
                   or str(v).strip().lower() in asked for v in cells)
    if kind in ("set", "ranking"):
        wanted = [normalise(v) for v in gold]
        for column in columns:
            got = [normalise(row.get(column)) for row in rows]
            if (got == wanted) if kind == "ranking" else (sorted(got) == sorted(wanted)):
                return True
        return False
    raise ValueError(f"Unknown answer kind '{kind}'.")
