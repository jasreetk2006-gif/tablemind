import io

import pytest

from evaluation.benchmark import A, D, DIFF, F, P, REF, TOP
from tablemind import load_table
from tablemind.errors import InsufficientData, PlanError
from tablemind.executor import execute
from tablemind.plan import validate_plan


def run(table, answer, *steps):
    return execute(validate_plan(P("lookup", answer, *steps)), table)


def test_growth_ranking_and_provenance(table):
    result = run(table, ["company", "g"], D("g", "pct_change", "revenue_2023", "revenue_2024"), TOP("g"))
    assert result.table[["company", "g"]].to_dict("records") == [{"company": "Acme", "g": 50.0}]
    assert result.row_ids == [0]
    assert set(result.columns_used) == {"company", "revenue_2023", "revenue_2024"}
    assert any("excluded" in w for w in result.warnings)  # Dyno has no 2023 value
    assert len(result.trace[-1]["candidates"]) == 3


def test_aggregate_lineage_and_missing_warning(table):
    result = run(table, ["total"], A(("revenue_2023", "sum", "total")))
    assert result.table["total"][0] == 3500
    assert result.row_ids == [0, 1, 2]  # Dyno has no value, so it did not contribute
    assert any("missing" in w for w in result.warnings)


def test_ties_are_all_returned():
    t = load_table(io.StringIO("name,score\na,5\nb,5\nc,1\n"))
    result = run(t, ["name"], TOP("score"))
    assert result.table["name"].tolist() == ["a", "b"]
    assert any("tie" in w for w in result.warnings)


def test_reference_value_is_recorded(table):
    result = run(table, ["company"], F("revenue_2024", ">", REF("mean", "revenue_2024")))
    assert result.table["company"].tolist() == ["Acme", "Bolt"]
    assert result.trace[0]["references"][0]["value"] == 1275


def test_per_group_reference(table):
    result = run(table, ["company"], F("revenue_2024", ">", REF("mean", "revenue_2024", ["sector"])))
    assert result.table["company"].tolist() == ["Bolt", "Dyno"]


def test_difference(table):
    result = run(table, ["difference"], DIFF("company", "bolt", "Acme", "revenue_2024"))
    assert result.table["difference"][0] == 700
    assert result.row_ids == [0, 1]


def test_pivot_never_invents_zeroes():
    t = load_table(io.StringIO("firm,year,sales\na,2023,10\na,2024,15\nb,2024,7\n"))
    steps = [{"op": "pivot", "index": ["firm"], "columns": "year", "values": "sales"},
             D("g", "pct_change", "sales_2023", "sales_2024")]
    result = run(t, ["firm", "g"], *steps)
    assert result.table["g"].iloc[0] == 50
    assert result.table["g"].isna().iloc[1]


def test_count_of_nothing_is_zero(table):
    result = run(table, ["n"], F("revenue_2024", ">", 10**9), A(("*", "count", "n")))
    assert result.table["n"][0] == 0


def test_ordinary_numeric_equality_with_no_match_counts_zero():
    t = load_table(io.StringIO("name,score\na,5\nb,5\n"))
    assert run(t, ["n"], F("score", "==", 100), A(("*", "count", "n"))).table["n"][0] == 0


@pytest.mark.parametrize("steps, answer", [
    ([F("company", "==", "Zeta")], ["revenue_2024"]),
    ([F("company", "in", ["Acme", "Zeta"]), TOP("revenue_2024")], ["company"]),
    ([F("company", "==", "Dyno")], ["revenue_2023"]),
    ([F("company", "==", "Dyno"), D("g", "pct_change", "revenue_2023", "revenue_2024")], ["g"]),
    ([DIFF("company", "Acme", "Dyno", "revenue_2023")], ["difference"]),
    ([F("revenue_2024", ">", 10**9)], ["company"]),
])
def test_insufficient_data(table, steps, answer):
    with pytest.raises(InsufficientData):
        run(table, answer, *steps)


def test_division_by_zero_is_not_an_answer():
    t = load_table(io.StringIO("name,a,b\nx,1,0\n"))
    with pytest.raises(InsufficientData):
        run(t, ["r"], D("r", "divide", "a", "b"))


def test_date_comparisons_require_iso_values():
    t = load_table(io.StringIO("id,day\n1,2023-05-01\n2,2024-02-03\n"))
    assert run(t, ["id"], F("day", ">=", "2024-01-01")).table["id"].tolist() == [2]
    with pytest.raises(PlanError):
        run(t, ["id"], F("day", "<=", 2024))
    assert run(t, ["id"], TOP("day")).table["id"].tolist() == [2]


@pytest.mark.parametrize("steps, answer", [
    ([TOP("profit")], ["company"]),
    ([TOP("sector")], ["company"]),
    ([A(("sector", "sum", "s"))], ["s"]),
    ([D("revenue_2024", "add", "revenue_2024", 1)], ["revenue_2024"]),
    ([A(("*", "count", "n"))], ["company"]),
    ([A(("*", "count", "n"), by=["sector", "Sector"])], ["n"]),
    ([{"op": "pivot", "index": ["sector"], "columns": "sector", "values": "revenue_2024"}], ["sector"]),
])
def test_plans_that_do_not_fit_the_table(table, steps, answer):
    with pytest.raises(PlanError):
        run(table, answer, *steps)


@pytest.mark.parametrize("plan", [
    None, [], {}, {"status": ["ok"]},
    {"status": "ok", "category": "lookup", "answer_columns": [], "steps": []},
    P("lookup", ["a"], {"op": "exec", "code": "import os"}),
    P("lookup", ["a"], {"op": "top", "by": "a", "n": 0}),
    P("lookup", ["a"], {"op": "filter", "column": "a", "cmp": "~", "value": 1}),
    P("lookup", ["a"], {"op": "filter", "column": "a", "cmp": [">"], "value": 1}),
    P("lookup", ["a"], {"op": "sort", "by": "a", "surprise": 1}),
    P("lookup", ["a"], D("x", "power", "a", 2)),
])
def test_invalid_plans_are_rejected(plan):
    with pytest.raises(PlanError):
        validate_plan(plan)
