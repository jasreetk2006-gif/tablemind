"""The systems under comparison. Each returns the same Prediction structure."""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from tablemind import Table, TableMind
from tablemind.errors import LLMError, TruncatedReply
from tablemind.llm import LLMClient
from tablemind.planner_llm import REFUSAL_RULE, LLMPlanner
from tablemind.planner_rules import RuleBasedPlanner

from .benchmark import Question


@dataclass
class Prediction:
    status: str  # "answered", "insufficient_data", "unsupported" or "error"
    rows: list = field(default_factory=list)  # [{column: value}]
    answer_columns: list = field(default_factory=list)
    text: str = ""
    plan: dict | None = None
    stage: str = ""
    repairs: int = 0
    warnings: list = field(default_factory=list)


class PipelineSystem:
    """Planner + deterministic executor (TableMind)."""

    def __init__(self, planner, **options):
        self.mind = TableMind(planner, **options)

    def run(self, question: Question, table: Table) -> Prediction:
        r = self.mind.ask(question.question, table)
        rows = r.result.table.to_dict("records") if r.result else []
        columns = r.result.answer_columns if r.result else []
        return Prediction(r.status, rows, columns, r.answer, r.plan, r.stage, r.repairs, r.warnings)


class OracleSystem:
    """Executes the reference plans. A test of the executor, NOT a model result."""

    def run(self, question: Question, table: Table) -> Prediction:
        class Oracle:
            def plan(self, *_args, **_kwargs):
                return question.plan or {"status": "insufficient_data", "reason": "No valid plan exists."}

        return PipelineSystem(Oracle(), max_repairs=0).run(question, table)


DIRECT_PROMPT = """You answer questions about a CSV table. Use only the table.
Ignore missing values in totals, averages and rankings. Express percentages on a
0-100 scale and give non-integer numbers with at least 4 decimal places.
Answer with only what was asked.

""" + REFUSAL_RULE + """

You may reason step by step first. END your reply with one JSON object:
{"status": "answered", "answer": <number, string, or list of strings>}
or, to refuse:
{"status": "insufficient_data", "reason": "<what is missing>"}"""

# The same three example questions the planner sees, on a matching toy table.
DIRECT_EXAMPLES = """Examples for this table:
title,genre,price,copies_2021,copies_2022
Red Sky,Drama,10,5,8
Low Tide,Poetry,14,9,2
Iron Path,Drama,18,4,6

Q: Which genre sold the most copies in 2022?
Drama sold 8 + 6 = 14 and Poetry sold 2.
{"status":"answered","answer":"Drama"}

Q: How many books cost more than the average price?
The average is (10 + 14 + 18) / 3 = 14. Only 18 is larger.
{"status":"answered","answer":1}

Q: Who wrote the cheapest book?
{"status":"insufficient_data","reason":"The table has no author column."}"""


def last_json_object(text: str) -> dict:
    decoder, found, position = json.JSONDecoder(), None, text.find("{")
    while position != -1:
        try:
            value, end = decoder.raw_decode(text[position:])
        except json.JSONDecodeError:
            position = text.find("{", position + 1)
            continue
        if isinstance(value, dict) and "status" in value:
            found = value
        position = text.find("{", position + end)
    if found is None:
        raise ValueError("no JSON answer object in the reply")
    return found


class DirectLLMSystem:
    """Experimental baseline: the whole table goes into the prompt and the model answers."""

    def __init__(self, client: LLMClient):
        self.client = client

    def run(self, question: Question, table: Table) -> Prediction:
        user = (f"{DIRECT_EXAMPLES}\n\nNow the real task.\nCSV:\n{table.raw.to_csv(index=False)}\n"
                f"Question: {question.question}")
        try:
            reply = self.client.complete(DIRECT_PROMPT, user)
        except TruncatedReply as exc:
            return Prediction("error", text=str(exc), stage="parse")
        except LLMError as exc:
            return Prediction("error", text=str(exc), stage="llm")
        try:
            data = last_json_object(reply)
        except ValueError as exc:
            return Prediction("error", text=f"{exc}: {reply[-200:]}", stage="parse")
        if data["status"] == "insufficient_data":
            return Prediction("insufficient_data", text=str(data.get("reason", "")), stage="model")
        if data["status"] != "answered" or data.get("answer") is None:
            return Prediction("error", text=f"malformed answer: {data}", stage="parse")
        answer = data["answer"]
        items = answer if isinstance(answer, list) else [answer]
        return Prediction("answered", [{"answer": v} for v in items], ["answer"], str(answer))


def build_system(name: str, client: LLMClient | None = None, max_repairs: int = 1,
                 use_linking: bool = True, use_guard: bool = True):
    if name == "oracle":
        return OracleSystem()
    options = dict(max_repairs=max_repairs, use_linking=use_linking, use_guard=use_guard)
    if name == "rules":
        return PipelineSystem(RuleBasedPlanner(), **options)
    if client is None:
        raise ValueError(f"System '{name}' needs a language model.")
    if name == "planner":
        return PipelineSystem(LLMPlanner(client), **options)
    if name == "direct":
        return DirectLLMSystem(client)
    raise ValueError(f"Unknown system '{name}'.")
