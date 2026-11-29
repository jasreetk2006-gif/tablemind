"""Stage 2 (offline): a deliberately simple keyword-based planner.

It exists for two reasons: the app works without any API key, and it is a
non-LLM baseline in the evaluation. It handles templated questions only. When it
cannot map a question it says "unsupported", which is different from claiming
that the data is insufficient.
"""

from __future__ import annotations

import re

from .data import Table
from .linking import Links, link, tokens

_MAX = r"\b(highest|largest|most|greatest|maximum|max|best|top|biggest)\b"
_MIN = r"\b(lowest|smallest|least|fewest|minimum|min|worst|cheapest)\b"
_COMPARE = [
    (r"\b(?:at least|no less than)\b", ">="),
    (r"\b(?:at most|no more than)\b", "<="),
    (r"\b(?:more than|greater than|above|over|exceeding|higher than)\b", ">"),
    (r"\b(?:less than|fewer than|below|under|lower than)\b", "<"),
]


def _unsupported(reason: str) -> dict:
    return {"status": "unsupported", "reason": f"The offline planner {reason}."}


def _aggregation(question: str) -> str | None:
    for pattern, fn in [
        (r"\b(average|mean)\b", "mean"), (r"\bmedian\b", "median"),
        (r"\b(total|sum|combined)\b", "sum"), (r"\b(how many|number of|count)\b", "count"),
    ]:
        if re.search(pattern, question):
            return fn
    return None


def _unknown_names(question: str, table: Table, links: Links) -> list[str]:
    """Capitalised words (likely names) that match nothing in the table."""
    known = {t for c in table.columns for t in tokens(c)}
    known |= {t for _, value in links.values for t in tokens(value)}
    words = re.findall(r"\b[A-Z][a-z]+\b", question)[1:]  # skip the first word
    return [w for w in words if not set(tokens(w)) <= known]


def _unused_numbers(question: str, plan: dict) -> list[str]:
    """Numbers in the question that the plan ignores, e.g. an unapplied year."""
    used = set(re.findall(r"\d+(?:\.\d+)?", str(plan).replace(".0}", "}").replace(".0,", ",")))
    asked = re.findall(r"\d+(?:\.\d+)?", question.replace(",", ""))
    return [n for n in asked if n not in used]


class RuleBasedPlanner:
    name = "rules"

    def plan(self, question: str, table: Table, links: Links | None = None, feedback: str = "") -> dict:
        q = question.lower()
        links = links or link(question, table)
        if re.search(r"\b(not|without|except|excluding)\b|n't\b", q):
            return _unsupported("cannot handle negation")
        unknown = _unknown_names(question, table, links)
        if unknown:
            return _unsupported(f"does not recognise {', '.join(unknown)}")
        plan = self._match(q, table, links)
        if plan["status"] == "ok":
            unused = _unused_numbers(q, plan)
            if unused:
                return _unsupported(f"could not use the number(s) {', '.join(unused)}")
        return plan

    def _match(self, q: str, table: Table, links: Links) -> dict:
        numeric = [c for c, p in table.columns.items() if p.kind == "number"]
        text = [c for c, p in table.columns.items() if p.kind == "text"]
        mentioned_numeric = [c for c in links.columns if c in numeric]

        steps, filtered = [], []
        by_column: dict[str, list[str]] = {}
        for col, value in links.values:
            by_column.setdefault(col, []).append(value)
        for col, values in by_column.items():
            steps.append(
                {"op": "filter", "column": col, "cmp": "==", "value": values[0]}
                if len(values) == 1
                else {"op": "filter", "column": col, "cmp": "in", "value": values}
            )
            filtered.append(col)

        # Numeric thresholds: "<column> ... more than <number>"
        for pattern, cmp in _COMPARE:
            match = re.search(pattern + r"\s+\$?([\d,]*\.?\d+)", q)
            if match:
                before = tokens(q[: match.start()])
                after = tokens(q[match.end():])[:2]
                candidates = [c for c in mentioned_numeric if set(tokens(c)) & set(after)]
                if not candidates:
                    candidates = sorted(
                        (c for c in mentioned_numeric if set(tokens(c)) & set(before)),
                        key=lambda c: -max(i for i, t in enumerate(before) if t in tokens(c)),
                    )
                if candidates:
                    steps.append({"op": "filter", "column": candidates[0], "cmp": cmp,
                                  "value": float(match.group(1).replace(",", ""))})
                    mentioned_numeric = [c for c in mentioned_numeric if c != candidates[0]]
                    break

        # A name-like column identifies rows in answers.
        label = max(text, key=lambda c: table.columns[c].unique, default=None)
        # "at least 100" is a threshold, not a request for the smallest value.
        wording = q
        for pattern, _ in _COMPARE:
            wording = re.sub(pattern, " ", wording)
        direction = ("desc" if re.search(_MAX, wording)
                     else "asc" if re.search(_MIN, wording) else None)
        fn = _aggregation(q)
        years = re.findall(r"\b(?:19|20)\d{2}\b", q)

        # Percentage growth between two years of a wide table.
        if re.search(r"\b(growth|percent\w* (change|increase|growth))\b", q) and len(years) >= 2 and direction:
            old, new = sorted(years)[0], sorted(years)[-1]
            stems = {c.replace(old, "{}") for c in numeric if old in c}
            pairs = [s for s in stems if s.format(new) in numeric
                     and set(tokens(s.replace("{}", ""))) & set(tokens(q))]
            if len(pairs) != 1 or not label:
                return _unsupported("could not find matching columns for both years")
            steps += [
                {"op": "derive", "name": "pct_growth", "fn": "pct_change",
                 "args": [pairs[0].format(old), pairs[0].format(new)]},
                {"op": "top", "by": "pct_growth", "order": direction},
            ]
            return {"status": "ok", "category": "numerical", "steps": steps,
                    "answer_columns": [label, "pct_growth"]}

        # "Which <group> has the highest total/average <number>?"
        group = next(
            (c for c in links.columns if c in text and c not in filtered
             and table.columns[c].unique < len(table.df)
             and re.search(rf"\b(which|per|by|each)\s+{re.escape(tokens(c)[-1])}", q)),
            None,
        )
        if group and direction and fn and (mentioned_numeric or fn == "count"):
            column = "*" if fn == "count" else mentioned_numeric[0]
            steps += [
                {"op": "aggregate", "by": [group],
                 "metrics": [{"column": column, "fn": fn, "name": "metric"}]},
                {"op": "top", "by": "metric", "order": direction},
            ]
            return {"status": "ok", "category": "multistep", "steps": steps,
                    "answer_columns": [group, "metric"]}

        if fn == "count":
            steps.append({"op": "aggregate", "metrics": [{"column": "*", "fn": "count", "name": "row_count"}]})
            return {"status": "ok", "category": "aggregation", "steps": steps,
                    "answer_columns": ["row_count"]}

        if not mentioned_numeric:
            asked = [c for c in links.columns if c not in filtered]
            if filtered and asked:
                return {"status": "ok", "category": "lookup", "steps": steps,
                        "answer_columns": asked[:1]}
            return _unsupported("could not match the question to a column")
        target = mentioned_numeric[0]

        if direction and label:
            steps.append({"op": "top", "by": target, "order": direction})
            asked = next((c for c in links.columns if c in text and c not in filtered), label)
            return {"status": "ok", "category": "comparison", "steps": steps,
                    "answer_columns": [asked, target]}
        if fn:
            steps.append({"op": "aggregate", "metrics": [{"column": target, "fn": fn, "name": "metric"}]})
            return {"status": "ok", "category": "aggregation", "steps": steps,
                    "answer_columns": ["metric"]}
        if filtered:
            return {"status": "ok", "category": "lookup", "steps": steps, "answer_columns": [target]}
        return _unsupported("did not recognise the kind of question")
