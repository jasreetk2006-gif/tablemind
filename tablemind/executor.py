"""Stage 3: deterministic execution of a query plan with Pandas.

A hidden "__rows__" column records which source rows produced each result row
(provenance). That is what lets the final answer point at its evidence.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype

from .data import ISO_DATE, Table
from .errors import InsufficientData, PlanError
from .linking import tokens

ROWS = "__rows__"
NUMERIC_ONLY = {"sum", "mean", "median", "min", "max"}
RTOL, ATOL = 1e-12, 1e-12  # so that 0.1 + 0.2 equals 0.3


@dataclass
class ExecutionResult:
    table: pd.DataFrame  # final result without the provenance column
    answer_columns: list[str]
    row_ids: list[int]  # source rows behind the rows of the final result
    columns_used: list[str]  # source columns the plan touched
    trace: list[dict] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    # Other source rows the computation depended on (compared, ranked or averaged).
    context_row_ids: list[int] = field(default_factory=list)


def _close(series, target):
    return np.isclose(series, target, rtol=RTOL, atol=ATOL)


def _merge(lineages) -> tuple:
    return tuple(sorted({i for rows in lineages for i in rows}))


def _preview(frame: pd.DataFrame, limit: int = 10) -> list[dict]:
    view = frame.drop(columns=ROWS).head(limit).astype(object)
    return view.where(view.notna(), None).to_dict("records")


class _Run:
    def __init__(self, table: Table):
        self.table = table
        self.frame = table.df.copy()
        self.frame[ROWS] = [(i,) for i in self.frame.index]
        self.columns_used: list[str] = []
        self.warnings: list[str] = []
        self.note = ""
        self.extra: dict = {}
        self.context: set[int] = set()

    def use_rows(self, frame: pd.DataFrame) -> None:
        self.context.update(_merge(frame[ROWS]))

    # ---- helpers -----------------------------------------------------------
    def is_date(self, name: str) -> bool:
        return name in self.table.columns and self.table.columns[name].kind == "date"

    def column(self, name: str, numeric: bool = False) -> str:
        """Resolve a column name (exact, then case-insensitive)."""
        available = [c for c in self.frame.columns if c != ROWS]
        if name not in available:
            matches = [c for c in available if c.lower() == name.lower()]
            if len(matches) != 1:
                raise PlanError(f"Unknown column '{name}'. Available columns: {available}")
            name = matches[0]
        if numeric and not is_numeric_dtype(self.frame[name]):
            raise PlanError(f"Column '{name}' is not numeric.")
        if name in self.table.columns and name not in self.columns_used:
            self.columns_used.append(name)
        return name

    def warn(self, message: str) -> None:
        if message not in self.warnings:
            self.warnings.append(message)

    def drop_missing(self, column: str, reason: str) -> pd.DataFrame:
        missing = self.frame[column].isna()
        if missing.any():
            self.warn(f"{int(missing.sum())} row(s) with missing '{column}' were excluded {reason}.")
        return self.frame[~missing]

    def reduce(self, series: pd.Series, fn: str, label: str):
        if fn == "count":
            return int(series.count())
        if fn == "nunique":
            return int(series.nunique())
        present = series.dropna()
        if present.empty:
            raise InsufficientData(f"There are no values of '{label}' to compute the {fn} from.")
        if len(present) < len(series):
            self.warn(f"The {fn} of '{label}' ignores {len(series) - len(present)} missing value(s).")
        return float(getattr(present, fn)())

    def reference(self, ref: dict):
        """Evaluate {"agg", "column", "by"} on the current rows."""
        fn = ref["agg"]
        col = self.column(ref["column"], numeric=fn in NUMERIC_ONLY)
        if self.frame.empty:
            raise InsufficientData("No rows are left to compute a reference value from.")
        by = self.columns(ref.get("by", []))
        self.use_rows(self.frame[self.frame[col].notna()])
        if not by:
            value = self.reduce(self.frame[col], fn, col)
            self.extra.setdefault("references", []).append(
                {"agg": fn, "column": col, "value": value, "rows": len(self.frame)})
            return value
        if self.frame[col].isna().any():
            self.warn(f"Group {fn} of '{col}' ignores missing values.")
        blank = self.frame[by].isna().any(axis=1)
        if blank.any():
            self.warn(f"{int(blank.sum())} row(s) with a blank {by} have no group value and are excluded.")
        grouped = self.frame.groupby(by, dropna=True)[col]
        if fn == "sum":  # an all-missing group must stay missing, not become 0
            return grouped.transform("sum", min_count=1)
        return grouped.transform(fn)

    def match_value(self, col: str, value):
        """Convert a filter value to the column's type."""
        if is_numeric_dtype(self.frame[col]):
            try:
                return float(str(value).replace(",", "").strip("$%"))
            except ValueError:
                raise PlanError(f"Column '{col}' is numeric but was compared with {value!r}.") from None
        text = str(value).strip().lower()
        if self.is_date(col) and not ISO_DATE.match(text):
            raise PlanError(f"Column '{col}' holds dates; compare it with a YYYY-MM-DD value, not {value!r}.")
        return text

    def require_present(self, col: str, wanted: list) -> None:
        """Refuse if a named entity or ID does not exist anywhere in the uploaded data.

        Applies to text columns and ID-like numeric columns. For an ordinary number
        ("how many scored exactly 100?") an empty result is a legitimate answer.
        """
        if col not in self.table.columns or self.is_date(col):
            return
        series = self.table.df[col].dropna()
        if self.table.columns[col].kind == "number":
            named_id = "id" in tokens(col)
            if not (named_id and series.is_unique):
                return
        else:
            series = series.astype(str).str.strip().str.lower()
        existing = set(series)
        for original, converted in wanted:
            if converted not in existing:
                raise InsufficientData(f"The data has no row where '{col}' is '{original}'.")

    def columns(self, names: list) -> list[str]:
        resolved = [self.column(n) for n in names]
        if len(set(resolved)) != len(resolved):
            raise PlanError(f"A column is listed twice: {names}")
        return resolved

    # ---- operations --------------------------------------------------------
    def filter(self, step):
        col = self.column(step["column"])
        cmp, value = step["cmp"], step["value"]
        numeric = is_numeric_dtype(self.frame[col])
        ordering = cmp in (">", ">=", "<", "<=")
        if ordering and not numeric and not self.is_date(col):
            raise PlanError(f"Cannot use '{cmp}' on text column '{col}'.")
        if cmp == "contains" and numeric:
            raise PlanError("'contains' only works on text columns.")

        if isinstance(value, dict):
            target = self.reference(value)
            if isinstance(target, pd.Series):
                self.note = f"compared '{col}' with the {value['agg']} of '{value['column']}' per group"
            else:
                self.note = f"threshold: {value['agg']}({value['column']}) = {target:,.4f}"
        elif cmp == "in":
            target = [self.match_value(col, v) for v in value]
            self.require_present(col, list(zip(value, target)))
        elif cmp == "contains":
            target = str(value).strip().lower()
        else:
            target = self.match_value(col, value)
            if cmp == "==":
                self.require_present(col, [(value, target)])

        frame = self.drop_missing(col, "from a filter")
        if isinstance(target, pd.Series):
            target = target.loc[frame.index]
            frame, target = frame[target.notna()], target[target.notna()]
        series = frame[col] if numeric else frame[col].astype(str).str.strip().str.lower()
        if cmp == "contains":
            mask = series.str.contains(target, regex=False)
        elif cmp == "in":
            mask = (pd.Series([bool(_close(v, target).any()) for v in series], index=series.index,
                              dtype=bool) if numeric else series.isin(target))
        else:
            operator = {"==": "eq", "!=": "ne", ">": "gt", ">=": "ge", "<": "lt", "<=": "le"}[cmp]
            mask = getattr(series, operator)(target)
            if numeric:
                close = _close(series, target)
                if cmp in ("==", ">=", "<="):
                    mask = mask | close
                else:
                    mask = mask & ~close
        self.frame = frame[mask]

    def derive(self, step):
        name, fn = step["name"], step["fn"]
        if name in self.frame.columns:
            raise PlanError(f"derive cannot overwrite the existing column '{name}'.")
        operands = []
        for arg in step["args"]:
            if isinstance(arg, dict):
                value = self.reference(arg)
            elif isinstance(arg, str):
                value = self.frame[self.column(arg, numeric=True)]
            else:
                value = float(arg)
            if not isinstance(value, pd.Series):
                value = pd.Series(float(value), index=self.frame.index)
            operands.append(value.astype("float64"))
        a, b = operands

        if fn == "add":
            result = a + b
        elif fn == "subtract":
            result = a - b
        elif fn == "multiply":
            result = a * b
        elif fn in ("divide", "percent_of"):
            if (b == 0).any():
                self.warn(f"'{name}' is undefined where the denominator is zero.")
            result = a / b.where(b != 0) * (100 if fn == "percent_of" else 1)
        else:  # pct_change(old, new)
            if (a <= 0).any():
                self.warn(f"'{name}' is left undefined where the starting value is zero or negative.")
            result = (b - a) / a.where(a > 0) * 100
        undefined = int(result.isna().sum())
        if undefined:
            self.warn(f"'{name}' could not be computed for {undefined} row(s).")
        self.frame = self.frame.assign(**{name: result})
        self.note = f"{name} = {fn}({', '.join(map(str, step['args']))})"

    def aggregate(self, step):
        by = self.columns(step.get("by", []))
        metrics = []
        for m in step["metrics"]:
            col = None if m["column"] == "*" else self.column(m["column"], numeric=m["fn"] in NUMERIC_ONLY)
            metrics.append((col, m["fn"], m["name"]))
        names = [name for _, _, name in metrics]
        if len(set(names)) != len(names) or set(names) & set(by):
            raise PlanError("Metric names must be unique and differ from the grouping columns.")

        if by:
            if self.frame.empty:
                raise InsufficientData("No rows match, so there is nothing to group.")
            for col in by:
                self.frame = self.drop_missing(col, "from grouping")
            groups = [(key, g) for key, g in self.frame.groupby(by, sort=True)]
        else:
            groups = [((), self.frame)]

        records = []
        for key, group in groups:
            record = dict(zip(by, key))
            for col, fn, name in metrics:
                if col is None:
                    record[name] = len(group)
                elif by and group[col].notna().sum() == 0 and fn not in ("count", "nunique"):
                    record[name] = float("nan")
                    self.warn(f"A group has no values for '{col}'.")
                else:
                    record[name] = self.reduce(group[col], fn, col)
            # Rows lacking every aggregated value did not contribute to this result.
            used = [c for c, _, _ in metrics if c is not None]
            if used and len(used) == len(metrics):
                contributing = group[group[used].notna().any(axis=1)]
            else:
                contributing = group
            record[ROWS] = _merge(contributing[ROWS])
            records.append(record)
        self.frame = pd.DataFrame(records, columns=by + names + [ROWS])

    def pivot(self, step):
        index = self.columns(step["index"])
        key = self.column(step["columns"])
        fn = step.get("fn", "sum")
        values = self.column(step["values"], numeric=fn in NUMERIC_ONLY)
        if key in index or values in index or key == values:
            raise PlanError("pivot needs different columns for 'index', 'columns' and 'values'.")
        if self.frame.empty:
            raise InsufficientData("No rows match, so there is nothing to pivot.")
        for col in [key, *index]:
            self.frame = self.drop_missing(col, "from the pivot")
        frame = self.frame
        if frame.empty:
            raise InsufficientData("No complete rows are left to pivot.")
        if frame[key].nunique() > 50:
            raise PlanError(f"Column '{key}' has too many distinct values to pivot.")

        def label(value):
            if isinstance(value, float) and value.is_integer():
                value = int(value)
            return f"{values}_{value}"

        records = []
        keys = sorted(frame[key].unique())
        for group_key, group in frame.groupby(index, sort=True):
            record = dict(zip(index, group_key))
            for k in keys:
                cell = group.loc[group[key] == k, values]
                if cell.notna().any():
                    record[label(k)] = self.reduce(cell, fn, values)
                else:  # absent combinations stay missing; they are never invented as 0
                    record[label(k)] = float("nan")
            record[ROWS] = _merge(group[ROWS])
            records.append(record)
        self.frame = pd.DataFrame(records, columns=index + [label(k) for k in keys] + [ROWS])
        self.note = f"new columns: {[label(k) for k in keys]}"

    def difference(self, step):
        key = self.column(step["key"])
        col = self.column(step["column"], numeric=True)
        picked, lineages = [], []
        for side in ("a", "b"):
            wanted = self.match_value(key, step[side])
            series = self.frame[key]
            if not is_numeric_dtype(series):
                series = series.astype(str).str.strip().str.lower()
            rows = self.frame[series == wanted]
            if rows.empty:
                raise InsufficientData(f"There is no row where '{key}' is '{step[side]}'.")
            if len(rows) > 1:
                raise PlanError(
                    f"'{key}' = '{step[side]}' matches {len(rows)} rows. Aggregate before 'difference'."
                )
            value = rows[col].iloc[0]
            if pd.isna(value):
                raise InsufficientData(f"'{col}' is missing for '{step[side]}'.")
            picked.append(float(value))
            lineages.append(rows[ROWS].iloc[0])
        if step["name"] in (key, col):
            raise PlanError("The difference needs a new column name.")
        self.note = f"{step['a']}: {picked[0]:,.4f}; {step['b']}: {picked[1]:,.4f}"
        self.extra["inputs"] = _preview(self.frame[self.frame[ROWS].isin(lineages)])
        self.frame = pd.DataFrame(
            [{step["name"]: picked[0] - picked[1], ROWS: _merge(lineages)}]
        )

    def sort(self, step):
        col = self.column(step["by"])
        self.frame = self.frame.sort_values(
            col, ascending=step.get("order", "asc") == "asc", kind="stable", na_position="last"
        )

    def top(self, step):
        col = self.column(step["by"])
        if not (is_numeric_dtype(self.frame[col]) or self.is_date(col)):
            raise PlanError(f"Cannot rank by text column '{col}'.")
        n, order = step.get("n", 1), step.get("order", "desc")
        if self.frame.empty:
            raise InsufficientData("No rows match, so nothing can be ranked.")
        frame = self.drop_missing(col, "from the ranking")
        if frame.empty:
            raise InsufficientData(f"'{col}' has no usable values to rank.")
        ranked = frame.sort_values(col, ascending=order == "asc", kind="stable")
        self.extra["candidates"] = _preview(ranked)
        cutoff = ranked[col].iloc[min(n, len(ranked)) - 1]
        keep = ranked[col] <= cutoff if order == "asc" else ranked[col] >= cutoff
        if is_numeric_dtype(ranked[col]):
            keep = keep | _close(ranked[col], cutoff)
        self.use_rows(ranked)
        self.frame = ranked[keep]  # ties at the cutoff are all kept
        if len(self.frame) > n:
            self.warn(f"There is a tie: {len(self.frame)} rows share the cut-off value of '{col}'.")
        self.note = f"ranked {len(ranked)} row(s) by '{col}' ({order})"


def execute(plan: dict, table: Table) -> ExecutionResult:
    """Run a validated plan with status 'ok'."""
    run = _Run(table)
    trace = []
    for number, step in enumerate(plan["steps"], 1):
        run.note, run.extra = "", {}
        before = len(run.frame)
        try:
            getattr(run, step["op"])(step)
        except (TypeError, ValueError, KeyError, OverflowError) as exc:
            raise PlanError(f"Step {number} ({step['op']}) failed: {exc}") from exc
        trace.append(
            {"step": number, "operation": step, "rows_in": before,
             "rows_out": len(run.frame), "note": run.note, **run.extra}
        )

    answer_columns = list(dict.fromkeys(run.column(c) for c in plan["answer_columns"]))
    frame = run.frame
    if frame.empty:
        raise InsufficientData("No rows in the data match the conditions in the question.")
    empty = [c for c in answer_columns if frame[c].isna().all()]
    if empty:
        raise InsufficientData(f"The requested value(s) are missing in the data: {empty}.")
    if frame[answer_columns].isna().any().any():
        run.warn("Some requested values are missing.")

    row_ids = list(_merge(frame[ROWS]))
    shown = list(dict.fromkeys(
        [c for c in frame.columns if c != ROWS and c not in table.columns and c not in answer_columns]
        + answer_columns
    ))
    # Keep identifying columns next to the answer so the result is readable.
    labels = [c for c in frame.columns if c != ROWS and c not in shown
              and c in table.columns and table.columns[c].kind == "text"][:1]
    result = frame[labels + shown].reset_index(drop=True)
    return ExecutionResult(
        table=result, answer_columns=answer_columns, row_ids=row_ids,
        columns_used=run.columns_used, trace=trace, warnings=run.warnings,
        context_row_ids=sorted(run.context - set(row_ids)),
    )
