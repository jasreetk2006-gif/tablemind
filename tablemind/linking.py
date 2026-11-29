"""Stage 1: relevant data identification (schema linking and value linking).

Finds which columns and cell values the question mentions. The result is a hint
for the planner, and it also powers one deterministic refusal check.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .data import Table

_YEAR = re.compile(r"(?<![\d$.,])(19\d{2}|20\d{2})(?![\d%]|[.,]\d)")
# The guard only fires on clearly temporal wording ("in 2021"), because a wrong
# refusal is possible whenever a 4-digit number might be a threshold or a bound.
_TEMPORAL_BEFORE = re.compile(r"(\bin|\bduring|\bfor|\byear|\bfy)\s*$", re.IGNORECASE)
_RANGE_AFTER = re.compile(r"^\s*(-|–|to\b|and\b|or\b)", re.IGNORECASE)


def tokens(text: str) -> list[str]:
    """Lower-case word tokens with a crude plural strip ('regions' -> 'region')."""
    words = re.findall(r"[a-z]+|\d+", str(text).lower().replace("_", " "))
    return [w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w for w in words]


@dataclass
class Links:
    columns: list[str] = field(default_factory=list)  # best matches first
    values: list[tuple[str, str]] = field(default_factory=list)  # (column, cell value)

    def as_dict(self) -> dict:
        return {
            "mentioned_columns": self.columns,
            "mentioned_values": [{"column": c, "value": v} for c, v in self.values],
        }


def link(question: str, table: Table) -> Links:
    q_tokens = set(tokens(question))
    q_lower = question.lower()

    scored = []
    for position, col in enumerate(table.columns):
        col_tokens = tokens(col)
        overlap = [t for t in col_tokens if t in q_tokens]
        words = [t for t in overlap if not t.isdigit()]
        if words:  # a year alone is not enough to link a column
            scored.append((-len(overlap) / len(col_tokens), -len(overlap), position, col))
    columns = [item[-1] for item in sorted(scored)]

    values = []
    for col, profile in table.columns.items():
        if profile.kind == "number":
            continue
        for value in table.df[col].dropna().unique():
            text = str(value).lower()
            if len(text) >= 2 and re.search(rf"(?<!\w){re.escape(text)}(?!\w)", q_lower):
                values.append((col, str(value)))
    return Links(columns=columns, values=values[:20])


def missing_years(question: str, table: Table) -> list[str]:
    """Years the question asks about that appear nowhere in the table.

    Only applies to tables that contain years at all (in headers, text, dates or a
    year column). This catches a common hallucination: answering a question about
    2022 with 2023 data.
    """
    known: set[str] = set()
    for col, profile in table.columns.items():
        known.update(_YEAR.findall(col.replace("_", " ")))
        is_year_column = "year" in re.split(r"[^a-z]+", col.lower())
        if profile.kind != "number" or is_year_column:
            for value in table.raw[col].unique():
                known.update(_YEAR.findall(str(value)))
    if not known:
        return []

    missing = []
    for match in _YEAR.finditer(question):
        year = match.group(1)
        if (year in known or not _TEMPORAL_BEFORE.search(question[: match.start()])
                or _RANGE_AFTER.search(question[match.end():])):
            continue
        # The number may be an ordinary cell value (e.g. an ID).
        if any((table.raw[c].str.strip() == year).any() for c in table.raw.columns):
            continue
        missing.append(year)
    return missing
