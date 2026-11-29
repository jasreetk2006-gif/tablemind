from conftest import ScriptedClient, ScriptedPlanner
from evaluation.benchmark import A, F, P
from tablemind import TableMind
from tablemind.errors import TruncatedReply
from tablemind.explain import unsupported_numbers
from tablemind.planner_llm import LLMPlanner
from tablemind.planner_rules import RuleBasedPlanner

TOTAL = P("aggregation", ["total"], A(("revenue_2024", "sum", "total")))


def test_answer_carries_explanation_and_evidence(table):
    response = TableMind(ScriptedPlanner(TOTAL)).ask("Total revenue in 2024?", table)
    assert (response.status, response.answer) == ("answered", "5,100")
    assert "total of revenue_2024" in response.explanation
    assert response.evidence["data_row"].tolist() == [1, 2, 3, 4]
    assert set(response.evidence["role"]) == {"result"}
    assert response.evidence["revenue_2024"][0] == "$1,500"


def test_bad_plan_is_repaired_with_the_error_message(table):
    planner = ScriptedPlanner(P("lookup", ["profit"]), TOTAL)
    response = TableMind(planner).ask("Total revenue?", table)
    assert response.status == "answered" and response.repairs == 1
    assert "Unknown column 'profit'" in planner.feedback[1]


def test_gives_up_after_the_repair_limit(table):
    planner = ScriptedPlanner({"bad": 1}, {"bad": 2})
    response = TableMind(planner).ask("Total revenue?", table)
    assert response.status == "error" and response.stage == "planner"


def test_missing_data_is_not_repaired_into_an_answer(table):
    planner = ScriptedPlanner(P("lookup", ["revenue_2024"], F("company", "==", "Zeta")), TOTAL)
    response = TableMind(planner).ask("Revenue of Zeta?", table)
    assert response.status == "insufficient_data" and len(planner.feedback) == 1


def test_year_guard_stops_before_the_model_is_called(table):
    planner = ScriptedPlanner(TOTAL)
    response = TableMind(planner).ask("Total revenue in 2019?", table)
    assert response.stage == "guard" and planner.feedback == []


def test_llm_planner_parses_fenced_json_and_does_not_send_the_table(table):
    client = ScriptedClient('Here you go:\n```json\n{"status":"insufficient_data","reason":"x"}\n```')
    response = TableMind(LLMPlanner(client)).ask("What is the profit?", table)
    assert response.status == "insufficient_data"
    prompt = client.prompts[0][1]
    assert "revenue_2024" in prompt and "$1,500" not in prompt


def test_llm_prompt_stays_small_for_a_large_table(sample_paths):
    from tablemind import load_table

    client = ScriptedClient('{"status":"insufficient_data","reason":"x"}')
    TableMind(LLMPlanner(client)).ask("What is the profit?", load_table(sample_paths["sales"]))
    prompt = client.prompts[0][1]
    assert prompt.count("2023-") + prompt.count("2024-") <= 6  # sample dates only


def test_non_json_reply_triggers_repair(table):
    client = ScriptedClient("I think it is 5100.", '{"status":"insufficient_data","reason":"x"}')
    response = TableMind(LLMPlanner(client)).ask("Total?", table)
    assert response.repairs == 1


def test_llm_explanation_with_invented_number_is_rejected(table):
    client = ScriptedClient("Revenue rose by 9,999 in total.")
    response = TableMind(ScriptedPlanner(TOTAL), explainer_client=client).ask("Total?", table)
    assert "9,999" not in response.explanation
    assert any("numbers not found" in w for w in response.warnings)


def test_llm_explanation_with_grounded_numbers_is_kept(table):
    client = ScriptedClient("Adding up revenue_2024 gives 5,100.")
    response = TableMind(ScriptedPlanner(TOTAL), explainer_client=client).ask("Total?", table)
    assert response.explanation.startswith("Adding")
    assert "Rows:" not in client.prompts[0][1]


def test_number_grounding_allows_rounding():
    assert unsupported_numbers("about 28.7%", '{"g": 28.6531}') == []
    assert unsupported_numbers("about 29.7%", '{"g": 28.6531}') == ["29.7"]


def test_rule_planner_answers_growth_and_admits_limits(table):
    mind = TableMind(RuleBasedPlanner())
    growth = mind.ask(
        "Which company had the highest percentage revenue growth between 2023 and 2024?", table)
    assert growth.status == "answered" and "Acme" in growth.answer
    assert mind.ask("Tell me something interesting.", table).status == "unsupported"


def test_truncated_reply_is_a_model_failure_not_an_outage(table):
    class Truncated:
        def plan(self, *args):
            raise TruncatedReply("cut off")

    response = TableMind(Truncated()).ask("Total?", table)
    assert (response.status, response.stage) == ("error", "parse")
