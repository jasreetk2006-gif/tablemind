"""The end-to-end pipeline: link -> plan -> validate -> execute -> explain."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from .data import Table
from .errors import InsufficientData, LLMError, PlanError, TruncatedReply
from .executor import ExecutionResult, execute
from .explain import answer_text, llm_explanation, template_explanation
from .linking import link, missing_years
from .plan import validate_plan


@dataclass
class Response:
    status: str  # "answered", "insufficient_data", "unsupported" or "error"
    answer: str
    explanation: str = ""
    result: ExecutionResult | None = None
    evidence: pd.DataFrame | None = None  # supporting source rows, as uploaded
    plan: dict | None = None
    warnings: list[str] = field(default_factory=list)
    repairs: int = 0
    stage: str = ""  # where a non-answer happened: guard, planner, executor, llm


class TableMind:
    def __init__(self, planner, explainer_client=None, max_repairs: int = 1,
                 use_linking: bool = True, use_guard: bool = True):
        self.planner = planner
        self.explainer_client = explainer_client
        self.max_repairs = max_repairs
        self.use_linking = use_linking
        self.use_guard = use_guard

    def ask(self, question: str, table: Table) -> Response:
        question = question.strip()
        if not question:
            return Response("error", "Please enter a question.", stage="input")

        if self.use_guard:
            years = missing_years(question, table)
            if years:
                return self._refuse(f"The data contains nothing for {', '.join(years)}.", "guard")

        links = link(question, table) if self.use_linking else None
        feedback, plan = "", None
        for attempt in range(self.max_repairs + 1):
            try:
                plan = validate_plan(self.planner.plan(question, table, links, feedback))
                if plan["status"] == "insufficient_data":
                    response = self._refuse(plan["reason"], "planner")
                    response.plan, response.repairs = plan, attempt
                    return response
                if plan["status"] == "unsupported":
                    return Response("unsupported", plan["reason"], plan=plan, stage="planner")
                result = execute(plan, table)
                break
            except PlanError as exc:
                feedback = f"{exc}\nPrevious plan: {plan}"
                error = str(exc)
            except InsufficientData as exc:
                response = self._refuse(str(exc), "executor")
                response.plan, response.repairs = plan, attempt
                return response
            except TruncatedReply as exc:
                return Response("error", str(exc), plan=plan, stage="parse", repairs=attempt)
            except LLMError as exc:
                return Response("error", str(exc), plan=plan, stage="llm", repairs=attempt)
        else:
            return Response(
                "error", f"I could not build a valid query for this question. {error}",
                plan=plan, repairs=self.max_repairs, stage="planner",
            )

        evidence = self._evidence(table, result)
        explanation = template_explanation(result)
        notes = [n for c in result.columns_used for n in table.notes.get(c, [])]
        warnings = notes + list(result.warnings)
        if self.explainer_client:
            try:
                text, rejected = llm_explanation(self.explainer_client, question, result)
                if text:
                    explanation = f"{text}\n\nComputation steps:\n{explanation}"
                else:
                    warnings.append(f"{rejected} Showing the computed steps instead.")
            except LLMError as exc:
                warnings.append(f"Explanation model unavailable: {exc}")
        return Response(
            "answered", answer_text(result), explanation, result, evidence,
            plan, warnings, attempt,
        )

    @staticmethod
    def _refuse(reason: str, stage: str) -> Response:
        return Response("insufficient_data",
                        f"Insufficient information to answer. {reason}", stage=stage)

    @staticmethod
    def _evidence(table: Table, result: ExecutionResult) -> pd.DataFrame:
        """Source rows behind the result, followed by other rows the computation used."""
        identifier = next((c for c in table.columns if table.columns[c].kind == "text"), None)
        wanted = set(result.columns_used) | {identifier}
        columns = [c for c in table.raw.columns if c in wanted] or list(table.raw.columns)
        ids = result.row_ids + result.context_row_ids
        frame = table.raw.loc[ids, columns].copy()
        roles = (["result"] * len(result.row_ids)
                 + ["used in calculation"] * len(result.context_row_ids))

        def free(label):
            while label in table.raw.columns:
                label += "_"
            return label

        # 1 = first data row below the header (blank lines are not counted).
        frame.insert(0, free("data_row"), [i + 1 for i in ids])
        frame.insert(1, free("role"), roles)
        return frame.reset_index(drop=True)
