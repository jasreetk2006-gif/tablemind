"""The query-plan language (a small DSL) and its structural validation.

The LLM never writes Python. It writes a JSON plan using only the operations
below, so model output cannot execute arbitrary code, every step can be checked,
and plans can be compared during error analysis.
"""

from __future__ import annotations

from .errors import PlanError

COMPARATORS = {"==", "!=", ">", ">=", "<", "<=", "in", "contains"}
AGG_FUNCTIONS = {"sum", "mean", "median", "min", "max", "count", "nunique"}
DERIVE_FUNCTIONS = {"add", "subtract", "multiply", "divide", "pct_change", "percent_of"}
CATEGORIES = {"lookup", "aggregation", "comparison", "numerical", "multistep"}
MAX_STEPS = 12

# op -> (required keys, optional keys)
OPERATIONS = {
    "filter": ({"column", "cmp", "value"}, set()),
    "derive": ({"name", "fn", "args"}, set()),
    "aggregate": ({"metrics"}, {"by"}),
    "pivot": ({"index", "columns", "values"}, {"fn"}),
    "difference": ({"key", "a", "b", "column", "name"}, set()),
    "sort": ({"by"}, {"order"}),
    "top": ({"by"}, {"n", "order"}),
}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise PlanError(message)


def _is_name(value) -> bool:
    return isinstance(value, str) and bool(value.strip()) and value != "__rows__"


def _is_names(value) -> bool:
    return isinstance(value, list) and all(_is_name(v) for v in value)


def _is_scalar(value) -> bool:
    return isinstance(value, (str, int, float)) and not isinstance(value, bool)


def _check_reference(ref: dict, where: str) -> None:
    """A computed value such as {"agg": "mean", "column": "price", "by": ["genre"]}."""
    _require(set(ref) <= {"agg", "column", "by"}, f"{where}: unknown keys in {ref}")
    _require(ref.get("agg") in AGG_FUNCTIONS, f"{where}: 'agg' must be one of {sorted(AGG_FUNCTIONS)}")
    _require(_is_name(ref.get("column")), f"{where}: reference needs a 'column'")
    _require("by" not in ref or _is_names(ref["by"]), f"{where}: 'by' must be a list of columns")


def validate_plan(plan) -> dict:
    """Return the plan unchanged, or raise PlanError."""
    try:
        return _validate(plan)
    except TypeError as exc:  # e.g. a list where a string belongs
        raise PlanError(f"The plan contains a value of the wrong type: {exc}") from exc


def _validate(plan) -> dict:
    """Check the plan's shape. Column existence is checked during execution,
    because earlier steps can create columns."""
    _require(isinstance(plan, dict), "The plan must be a JSON object.")
    status = plan.get("status")
    _require(
        status in {"ok", "insufficient_data", "unsupported"},
        "'status' must be 'ok' or 'insufficient_data'.",
    )
    if status != "ok":
        _require(isinstance(plan.get("reason"), str), "A refusal needs a 'reason' string.")
        return plan

    _require(plan.get("category") in CATEGORIES, f"'category' must be one of {sorted(CATEGORIES)}")
    _require(_is_names(plan.get("answer_columns")) and plan["answer_columns"],
             "'answer_columns' must be a non-empty list of column names.")
    steps = plan.get("steps")
    _require(isinstance(steps, list), "'steps' must be a list.")
    _require(len(steps) <= MAX_STEPS, f"A plan may have at most {MAX_STEPS} steps.")

    for number, step in enumerate(steps, 1):
        where = f"Step {number}"
        _require(isinstance(step, dict), f"{where} must be an object.")
        op = step.get("op")
        _require(isinstance(op, str) and op in OPERATIONS,
                 f"{where}: unknown op {op!r}. Allowed: {sorted(OPERATIONS)}")
        required, optional = OPERATIONS[op]
        keys = set(step) - {"op"}
        _require(required <= keys, f"{where} ({op}): missing {sorted(required - keys)}")
        _require(keys <= required | optional,
                 f"{where} ({op}): unknown keys {sorted(keys - required - optional)}")
        where = f"{where} ({op})"

        if "order" in step:
            _require(step["order"] in ("asc", "desc"), f"{where}: 'order' must be 'asc' or 'desc'")
        for key in ("column", "name", "key"):
            if key in step:
                _require(_is_name(step[key]), f"{where}: '{key}' must be a column name")

        if op == "filter":
            _require(isinstance(step["cmp"], str) and step["cmp"] in COMPARATORS,
                     f"{where}: 'cmp' must be one of {sorted(COMPARATORS)}")
            value = step["value"]
            if isinstance(value, dict):
                _require(step["cmp"] not in ("in", "contains"), f"{where}: invalid use of a reference")
                _check_reference(value, where)
            elif step["cmp"] == "in":
                _require(isinstance(value, list) and value and all(map(_is_scalar, value)),
                         f"{where}: 'in' needs a non-empty list")
            else:
                _require(_is_scalar(value), f"{where}: 'value' must be a string or number")
        elif op == "derive":
            _require(isinstance(step["fn"], str) and step["fn"] in DERIVE_FUNCTIONS,
                     f"{where}: 'fn' must be one of {sorted(DERIVE_FUNCTIONS)}")
            args = step["args"]
            _require(isinstance(args, list) and len(args) == 2, f"{where}: 'args' needs exactly 2 items")
            for arg in args:
                if isinstance(arg, dict):
                    _check_reference(arg, where)
                else:
                    _require(_is_scalar(arg), f"{where}: bad argument {arg!r}")
        elif op == "aggregate":
            _require("by" not in step or _is_names(step["by"]), f"{where}: 'by' must be a list")
            metrics = step["metrics"]
            _require(isinstance(metrics, list) and metrics, f"{where}: 'metrics' must be a non-empty list")
            for metric in metrics:
                _require(isinstance(metric, dict) and set(metric) == {"column", "fn", "name"},
                         f"{where}: each metric needs exactly 'column', 'fn', 'name'")
                _require(isinstance(metric["fn"], str) and metric["fn"] in AGG_FUNCTIONS,
                         f"{where}: unknown function {metric['fn']!r}")
                _require(_is_name(metric["name"]) and _is_name(metric["column"]),
                         f"{where}: metric names must be strings")
                _require(metric["column"] != "*" or metric["fn"] == "count",
                         f"{where}: '*' only works with count")
        elif op == "pivot":
            _require(_is_names(step["index"]) and step["index"], f"{where}: 'index' must be a list")
            _require(_is_name(step["columns"]) and _is_name(step["values"]),
                     f"{where}: 'columns' and 'values' must be column names")
            fn = step.get("fn", "sum")
            _require(isinstance(fn, str) and fn in AGG_FUNCTIONS, f"{where}: unknown function")
        elif op == "difference":
            _require(_is_scalar(step["a"]) and _is_scalar(step["b"]), f"{where}: 'a' and 'b' must be values")
        elif op in ("sort", "top"):
            _require(_is_name(step["by"]), f"{where}: 'by' must be a column name")
            if "n" in step:
                n = step["n"]
                _require(isinstance(n, int) and not isinstance(n, bool) and n >= 1,
                         f"{where}: 'n' must be a positive integer")
    return plan
