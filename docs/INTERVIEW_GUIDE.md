# Understanding TableMind well enough to defend it

Work through this before putting the project on a resume.

## 1. Before you claim it

- [ ] Install, run `pytest`, and use the app with your own CSV.
- [ ] Run the `direct` and `planner --bare` experiments with at least one real model.
- [ ] Read every wrong answer and fill in `manual_label` in `errors.csv`.
- [ ] Write 20 or more new questions **without changing the code**, then run both systems
      on them. This is your held-out set.
- [ ] Write a findings section in the README in your own words, including results that
      went against your expectation.
- [ ] Make a change yourself, for example a `year_of` date operation: validator, executor,
      prompt, test.
- [ ] Be ready to say how you used AI assistance, and check the lab's application rules.

## 2. Reading order

| Step | File | You should be able to explain |
|---|---|---|
| 1 | `tablemind/pipeline.py` | The whole flow in `TableMind.ask`, and each way it can end |
| 2 | `tablemind/plan.py` | Each operation and why validation happens before execution |
| 3 | `tablemind/executor.py` | `__rows__` lineage, tie handling, missing values, float tolerance |
| 4 | `tablemind/data.py` | Why everything is read as text first |
| 5 | `tablemind/linking.py` | Schema linking, value linking, why the year guard is narrow |
| 6 | `tablemind/planner_llm.py`, `llm.py` | What the model sees, the repair loop, caching |
| 7 | `tablemind/explain.py` | The number-grounding check and what slips past it |
| 8 | `evaluation/` | Ground truth, scoring, ablations, statistics |

Exercise: take `com-mul-1` from `benchmark.py`, run its reference plan, print
`result.trace`, and compute the answer by hand.

## 3. Ideas to know

- **Semantic parsing / text-to-program:** translate language into an executable form.
  TableMind's plan is a small program. Related work to read: Text-to-SQL (the Spider
  benchmark), table question answering (WikiTableQuestions, TabFact, FinQA), and
  program-aided reasoning (PAL, Program of Thoughts). Read before citing.
- **Schema linking:** matching words in a question to columns and values.
- **Provenance (lineage):** tracking which input rows produced each output.
- **Grounding:** restricting claims to what retrieved or computed material supports.
- **Ablation:** removing one component to measure its contribution.
- **Wilson interval:** a confidence interval for a proportion that behaves sensibly with
  few samples or accuracy near 0% or 100%. With 12 questions, 9 correct (75%) has an
  interval of roughly 47% to 91%, so small category differences mean little.
- **Exact McNemar test:** compares two systems on the same questions using only those
  where exactly one is right. If the systems were equally good, each such question would
  be a fair coin flip between them.

## 4. Likely questions

**Why not send the CSV to the model?**
Hypothesis: arithmetic and row scanning get less reliable as tables grow, and prompt cost
grows with row count. A planner prompt depends mostly on the columns. The `direct` system
and `--sales-rows` exist to test this rather than assume it.

**Does programmatic computation improve reliability?**
Answer from your own runs. Precisely: it removes arithmetic errors *given a correct plan*,
and moves the risk into planning. Compare `wrong_value` in the direct run with the plan
labels in the planner run.

**Why a custom plan language instead of generated Pandas or SQL?**
Safety (no code execution), checkable errors, provenance, comparable plans. The cost is
expressiveness; give an example it cannot express (percentage change in total units from
2023 to 2024 in the sales table, because there is no date-part operation). SQL would be a
strong alternative and is worth comparing.

**Is the oracle's 73/73 your accuracy?**
No. It runs plans written by hand. It shows the executor agrees with independently
computed answers on the 63 questions with plans. The other 10 are refused by construction.

**How do you prevent hallucination?**
You reduce it, in three layers (see the README table). Name a case that gets through: the
model maps "profit" to a revenue column. The plan runs and the answer is confidently
wrong. Only the prompt instruction and the reader's check of the plan guard against it.

**How do you know the comparison is fair?**
Same questions, scorer, model and refusal wording; matching examples; retries and checks
off. Remaining differences: prompts differ in length and format, exact-match scoring may
suit copied cell values better than free text, and the benchmark was built alongside the
pipeline.

**What did you find hardest?** Use real bugs from your own testing. Examples from this
code base, each now covered in `tests/`:
- `0.1 + 0.2` did not tie with `0.3`.
- "NA" as a region name was read as a missing value.
- Evidence for a "share of total" answer omitted the rows in the denominator.
- A refusal caused by a broken filter was scored as a correct refusal.

Read the matching tests (`test_regressions.py`, `test_evaluation.py`) and fixes until you can explain them. Say plainly that they were found
during development with AI assistance and review, if that is how it happened.

**What would you do next?** Pick one from the README and describe the experiment, the
metric and what result would change your mind.

## 5. Hypotheses to test (not findings)

| Research question | Hypothesis | How to test |
|---|---|---|
| Where do LLMs struggle with tables? | Direct answering fails most on counts and sums over many rows | `direct` by category and by `--sales-rows` |
| Does computation help? | Yes on aggregation and numerical; little on lookup | `compare` direct vs bare planner |
| Which questions are hardest? | Multi-step and unanswerable | Category table, with intervals |
| What causes errors? | Planner: columns and filters. Direct: values | Manual labels |
| Does repair help? | It recovers invalid plans, not misread questions | `--max-repairs 0` vs default |

## 6. Resume wording

Use only after the matching work is done, and fill brackets with measured values.

> **TableMind**: question answering over CSV data (Python, Pandas, Streamlit)
> - Built a pipeline in which an LLM produces a validated query plan and Pandas executes
>   it with row-level evidence and explicit refusals.
> - Evaluated it against direct LLM answering on [N] questions across 6 categories with
>   [model]: [A]% vs [B]% accuracy (exact McNemar p = [p]).
> - Analysed [K] errors; the main failure mode was [finding].
