import pytest

from evaluation.benchmark import CATEGORIES, QUESTIONS, Question, read_truth_frame
from evaluation.compare import mcnemar_exact
from evaluation.error_analysis import classify
from evaluation.make_data import DATA_DIR, generate, sales_rows
from evaluation.report import wilson
from evaluation.run import evaluate
from evaluation.run import main as run_main
from evaluation.scoring import is_correct
from evaluation.systems import OracleSystem, Prediction, last_json_object


def test_question_ids_are_unique_and_every_category_is_covered():
    assert len({q.id for q in QUESTIONS}) == len(QUESTIONS)
    assert {q.category for q in QUESTIONS} == set(CATEGORIES)


def test_committed_samples_match_the_generator(sample_paths):
    for name, path in sample_paths.items():
        assert path.read_text() == (DATA_DIR / f"{name}.csv").read_text()


def test_smaller_sales_tables_are_prefixes_of_larger_ones():
    assert sales_rows(300)[:50] == sales_rows(50)


@pytest.mark.parametrize("rows", [25, 50, 100, 150, 300, 600, 1000])
def test_executor_agrees_with_independent_ground_truth(tmp_path, rows):
    paths = generate(tmp_path, n_sales=rows)
    records = evaluate(OracleSystem(), "oracle", QUESTIONS, paths)
    assert [r["id"] for r in records if not r["correct"]] == []


def test_no_question_is_ambiguous(sample_paths):
    frames = {k: read_truth_frame(v) for k, v in sample_paths.items()}
    for q in QUESTIONS:
        if q.gold:
            q.answer(frames[q.dataset])


def answered(*rows, columns=("v",)):
    return Prediction("answered", list(rows), list(columns))


def q(kind, text="What is it?", plan=None):
    return Question("x", "d", "lookup", text, kind, None, plan)


def test_scoring_rules():
    assert is_correct(q("number"), 12.3456, answered({"v": "12.35"}))
    assert not is_correct(q("number"), 1000, answered({"v": 1001}))
    assert not is_correct(q("number"), 5, answered({"v": 5}, {"v": 5}))
    assert is_correct(q("number"), 7, answered({"name": "x", "v": 7}, columns=("name", "v")))
    assert is_correct(q("number"), 7, answered({"order_id": 3, "v": 7}, columns=("order_id", "v")))
    assert not is_correct(q("number"), 7, answered({"a": 3, "v": 7}, columns=("a", "v")))
    assert is_correct(q("entity"), "Acme", answered({"v": " acme "}))
    assert is_correct(q("entity"), "No", answered({"v": False}))
    assert not is_correct(q("entity"), "Acme", answered({"v": "Acme"}, {"v": "Bolt"}))
    assert not is_correct(q("entity"), "Boston",
                          answered({"a": "Health", "v": "Boston"}, columns=("a", "v")))
    assert is_correct(q("entity", "Major of Marcus Lee?"), "Math",
                      answered({"n": "Marcus Lee", "v": "Math"}, columns=("n", "v")))
    assert not is_correct(q("set"), [1000001], answered({"v": 1000002}))
    assert is_correct(q("set"), ["a", "b"], answered({"v": "b"}, {"v": "a"}))
    assert not is_correct(q("ranking"), ["a", "b"], answered({"v": "b"}, {"v": "a"}))


def test_refusals_must_happen_for_a_sound_reason():
    refusal = q("insufficient")
    assert is_correct(refusal, None, Prediction("insufficient_data", stage="planner"))
    assert not is_correct(refusal, None, Prediction("insufficient_data", stage="executor"))
    with_plan = q("insufficient", plan={"steps": []})
    assert is_correct(with_plan, None, Prediction("insufficient_data", stage="executor"))
    assert not is_correct(refusal, None, Prediction("unsupported"))
    assert not is_correct(refusal, None, Prediction("error"))


def test_ambiguous_data_size_is_reported_before_running(tmp_path, capsys):
    assert run_main(["--system", "oracle", "--sales-rows", "52", "--out", str(tmp_path)]) == 1
    assert "no unique answer" in capsys.readouterr().err


def test_existing_runs_are_not_overwritten(tmp_path):
    arguments = ["--system", "oracle", "--out", str(tmp_path)]
    assert run_main(arguments) == 0
    assert run_main(arguments) == 1
    assert run_main(arguments + ["--overwrite"]) == 0


def question(qid):
    return next(q for q in QUESTIONS if q.id == qid)


def test_error_labels():
    columns = ["company", "sector", "revenue_2023_musd", "revenue_2024_musd"]
    assert classify(question("com-una-1"), answered({"v": 1}), "planner", columns) == "hallucinated_answer"
    assert classify(question("com-com-1"), Prediction("insufficient_data"), "planner", columns) == "false_refusal"
    assert classify(question("com-agg-1"), answered({"v": 1}), "direct", columns) == "wrong_value"

    q = question("com-com-1")
    wrong_direction = {**q.plan, "steps": [{**q.plan["steps"][0], "order": "asc"}]}
    prediction = Prediction("answered", plan=wrong_direction)
    assert classify(q, prediction, "planner", columns) == "wrong_ranking_direction"
    wrong_column = {**q.plan, "steps": [{"op": "top", "by": "revenue_2023_musd"}]}
    assert classify(q, Prediction("answered", plan=wrong_column), "planner", columns) == "wrong_columns"


def test_last_json_object_skips_reasoning():
    reply = 'Check {"a": 1}.\n{"status": "answered", "answer": [1, 2]}'
    assert last_json_object(reply)["answer"] == [1, 2]
    with pytest.raises(ValueError):
        last_json_object("no json")


def test_statistics():
    low, high = wilson(8, 10)
    assert low == pytest.approx(0.4902, abs=1e-3) and high == pytest.approx(0.9433, abs=1e-3)
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(0, 10) == pytest.approx(2 / 1024)
    assert mcnemar_exact(5, 5) == 1.0
