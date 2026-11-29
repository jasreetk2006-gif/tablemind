"""Silent-error cases found in review. Each once produced a confident wrong result."""

import io

import pytest

from conftest import ScriptedClient, ScriptedPlanner
from evaluation.benchmark import A, D, F, P, REF, TOP
from tablemind import TableMind, load_table
from tablemind.errors import LLMError
from tablemind.executor import execute
from tablemind.linking import missing_years
from tablemind.llm import LLMClient
from tablemind.planner_rules import RuleBasedPlanner


def csv(text):
    return load_table(io.StringIO(text))


def run(table, answer, *steps):
    return execute(P("lookup", answer, *steps), table)


def test_letter_case_does_not_split_groups():
    t = csv("region,units\nWest,6\nwest,6\nWEST,6\nEast,10\n")
    result = run(t, ["region"], A(("units", "sum", "s"), by=["region"]), TOP("s"))
    assert result.table["region"].tolist() == ["West"]
    assert t.raw["region"][1] == "west" and t.notes["region"]


def test_na_and_none_are_real_text_categories():
    t = csv("region,allergy,n\nNA,None,1\nEU,Peanut,2\n")
    assert t.columns["region"].missing == 0
    assert run(t, ["c"], F("allergy", "!=", "Peanut"), A(("*", "count", "c"))).table["c"][0] == 1


def test_accounting_negatives_and_mixed_currencies():
    t = csv('a,b\n"(5,000)",$1\n100,€1\n')
    assert t.df["a"].tolist() == [-5000.0, 100.0]
    assert t.columns["b"].kind == "text"


def test_cleaning_notes_reach_the_answer():
    t = csv("v\n" + "100\n" * 19 + "1.5M\n")
    plan = P("aggregation", ["s"], A(("v", "sum", "s")))
    response = TableMind(ScriptedPlanner(plan)).ask("Total?", t)
    assert any("1.5M" in w for w in response.warnings)


def test_floating_point_ties_and_thresholds():
    t = csv("team,v\nA,0.1\nA,0.2\nB,0.3\n")
    result = run(t, ["team"], A(("v", "sum", "s"), by=["team"]), TOP("s"))
    assert result.table["team"].tolist() == ["A", "B"]
    t = csv("v\n0.1\n0.1\n0.1\n")
    step = F("v", ">=", REF("mean", "v"))
    assert run(t, ["c"], step, A(("*", "count", "c"))).table["c"][0] == 3


def test_pivot_warns_about_a_blank_index():
    t = csv("firm,year,sales\na,2023,1\n,2023,500\n")
    step = {"op": "pivot", "index": ["firm"], "columns": "year", "values": "sales"}
    assert any("excluded" in w for w in run(t, ["firm"], step).warnings)


def test_evidence_includes_rows_used_in_the_calculation():
    t = csv("name,v\nA,10\nB,20\nC,70\n")
    plan = P("numerical", ["share"], D("share", "percent_of", "v", REF("sum", "v")),
             F("name", "==", "A"))
    response = TableMind(ScriptedPlanner(plan)).ask("Share of A?", t)
    assert response.evidence["role"].tolist() == ["result"] + ["used in calculation"] * 2
    result = run(t, ["name"], TOP("v"))
    assert (result.row_ids, result.context_row_ids) == ([2], [0, 1])


def test_rows_without_the_metric_are_not_evidence_for_a_sum():
    t = csv("name,v\nA,10\nB,\n")
    assert run(t, ["s"], A(("v", "sum", "s"))).row_ids == [0]


def test_counts_of_nothing_stay_zero():
    t = csv("employees\n10\n20\n")
    assert run(t, ["c"], F("employees", "==", 5000), A(("*", "count", "c"))).table["c"][0] == 0
    steps = [F("employees", ">", 99), D("x", "add", "employees", 1), A(("*", "count", "c"))]
    assert run(t, ["c"], *steps).table["c"][0] == 0


@pytest.mark.parametrize("question", [
    "Which orders were placed before 2025?", "Orders after 2022?", "Revenue between 2000 and 3000?",
    "Companies with 2000 or more employees?", "How many are greater than or equal to 2000?",
])
def test_year_guard_leaves_ranges_alone(question):
    t = csv("day,v\n2023-01-01,1\n2024-01-01,2\n")
    assert missing_years(question, t) == []


def test_year_guard_reads_text_dates():
    t = csv("period,revenue_2024\nFY2022,1\n03/05/2021,2\n")
    assert missing_years("Revenue in 2022 or so? And in 2021?", t) == []


@pytest.mark.parametrize("question", [
    "What is the average v of rows not in group x?",
    "How many rows were there in 2023?",
    "How many rows came from the West region?",
])
def test_offline_planner_declines_what_it_would_ignore(question):
    t = csv("grp,v\nx,1\ny,2\n")
    assert TableMind(RuleBasedPlanner()).ask(question, t).status == "unsupported"


def test_at_least_is_not_read_as_lowest():
    t = csv("name,gpa,credits\na,2.0,120\nb,4.0,130\nc,1.0,10\n")
    response = TableMind(RuleBasedPlanner()).ask(
        "What is the average gpa of students with at least 100 credits?", t)
    assert response.answer == "3"


@pytest.mark.parametrize("claim", ["The total is -30.", "About 3 million.", "It is 20."])
def test_explanation_cannot_borrow_unrelated_numbers(claim):
    t = csv("name,v\na,10\nb,20\nc,0\n")
    plan = P("aggregation", ["s"], A(("v", "sum", "s")))
    mind = TableMind(ScriptedPlanner(plan), explainer_client=ScriptedClient(claim))
    assert claim not in mind.ask("Total?", t).explanation


def test_api_key_never_appears_in_errors(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda _: None)
    client = LLMClient(model="m", api_key="sk-SECRET\r\nx", base_url="http://127.0.0.1:9/v1")
    with pytest.raises(LLMError) as error:
        client.complete("s", "u")
    assert "SECRET" not in str(error.value)
