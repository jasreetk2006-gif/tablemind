# TableMind: LLM-Powered Reasoning Over Structured Data

Ask questions about a CSV in plain English. A planner (a language model, or an offline
keyword baseline) decides **what** to compute. Pandas **computes** it. Every answer comes
with the steps taken and the source rows used, or a refusal when the data cannot support one.

The project also asks a research question: **does separating planning from computation
make LLM answers about tables more reliable than letting the model read the table and
answer directly?** The repository contains the benchmark, both systems and the analysis
tools needed to test it. The language-model experiments have not been run yet (see
[Results](#results)).

## Example

```
$ python -m tablemind data/samples/companies.csv \
    "Which company had the highest percentage revenue growth between 2023 and 2024?"

Status: answered
Answer: company: Helio Robotics, pct_growth: 59.62

How:
1. Computed pct_growth with pct_change (pct_growth = pct_change(revenue_2023_musd, revenue_2024_musd)). Rows: 14 -> 14.
2. Selected the 1 largest by pct_growth (ranked 13 row(s) by 'pct_growth' (desc)). Rows: 14 -> 1.

Evidence:
 data_row                role           company revenue_2023_musd revenue_2024_musd
        8              result    Helio Robotics               312               498
        1 used in calculation        Aster Labs               840             1,032
        2 used in calculation   Bluepeak Energy             4,210             3,987
        ...
Warning: 'pct_growth' could not be computed for 1 row(s).
Warning: 1 row(s) with missing 'pct_growth' were excluded from the ranking.
```

This example uses the offline planner, so it needs no API key.

## How it works

```mermaid
flowchart TD
    Q[Question] --> G{Year guard}
    C[CSV] --> P[Load, clean, profile]
    P --> G
    G -- year not in data --> R[Refuse: insufficient information]
    G --> L[Schema and value linking]
    L --> PL[Planner: LLM or keyword rules]
    PL -- data cannot answer --> R
    PL --> V[Validate JSON plan]
    V --> E[Execute with Pandas, tracking source rows]
    V -- invalid --> PL
    E -- plan does not fit the table --> PL
    E -- missing value or no matching row --> R
    E --> X[Explain from the execution trace]
    X --> A[Answer, steps, evidence, warnings]
```

| Stage | Module | What it does |
|---|---|---|
| Load and profile | `tablemind/data.py` | Parses currency, percentages and thousands separators; reports lossy cleaning |
| Data identification | `tablemind/linking.py` | Finds columns and cell values named in the question |
| Question understanding | `tablemind/planner_llm.py`, `planner_rules.py` | Produces a JSON query plan |
| Plan validation | `tablemind/plan.py` | Rejects anything outside a small set of operations |
| Computation | `tablemind/executor.py` | Runs the plan deterministically and records provenance |
| Explanation | `tablemind/explain.py` | Describes the trace; optionally lets the LLM word it, with a number check |

### Design decisions

**The model writes a plan, not code.** Plans use seven operations: `filter`, `derive`,
`aggregate`, `pivot`, `difference`, `sort`, `top`. Compared with running model-written
Python, this cannot execute arbitrary code, produces checkable errors that can be fed
back for one repair attempt, and yields plans that can be compared during error analysis.
The cost is expressiveness (see [Limitations](#limitations)).

A plan for the example above:

```json
{
  "status": "ok",
  "category": "numerical",
  "steps": [
    {"op": "derive", "name": "pct_growth", "fn": "pct_change",
     "args": ["revenue_2023_musd", "revenue_2024_musd"]},
    {"op": "top", "by": "pct_growth", "order": "desc"}
  ],
  "answer_columns": ["company", "pct_growth"]
}
```

**The planner does not receive the whole table.** It gets the row count, column names and
types, missing and distinct counts, up to 5 sample values per column (every value for
text columns with 25 or fewer), and cell values named in the question. The optional
explanation step also sends up to 10 result rows.

**Refusing is a first-class outcome.** There are three layers:

| Layer | Catches | Does not catch |
|---|---|---|
| Year guard | "in 2021" when the table has no 2021 | Other wording, ranges, other missing periods |
| Planner | Missing columns, causal or forecasting questions | Depends on the model following instructions |
| Executor | Unknown names or IDs, missing cells, empty selections, division by zero | A wrong but runnable plan |

**What "evidence-grounded" means here.** Numbers in the answer come from Pandas, and the
rows behind them are shown. It does **not** guarantee that the plan matches what you
meant. Read the plan when the answer matters.

## Quick start

Developed and tested on Python 3.13 with pandas 3.0. Python 3.10 or newer should work.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt

pytest                               # no API key or network needed
streamlit run app.py                 # web interface
python -m tablemind data/samples/sales.csv "How many orders came from the West region?"
```

### Connect a language model

Settings are environment variables (see `.env.example`; the file is not loaded
automatically). In the app they can also be typed into the sidebar.

```bash
# Local and free: install Ollama, pull a model, then
export TABLEMIND_PROVIDER=openai
export TABLEMIND_BASE_URL=http://localhost:11434/v1
export TABLEMIND_MODEL=<model name shown by `ollama list`>

# Or a hosted API
export TABLEMIND_PROVIDER=anthropic          # or openai
export ANTHROPIC_API_KEY=...                 # or OPENAI_API_KEY
export TABLEMIND_MODEL=<model id>

python -m tablemind data/samples/sales.csv "Which product earned the most?" --planner llm
```

`openai` means any OpenAI-compatible `/chat/completions` server. If a model rejects the
temperature setting, set `TABLEMIND_TEMPERATURE=none`. The Anthropic format sends no
temperature, so repeated runs can differ.

The app is built for local use. Do not host it publicly with an API key in its
environment: visitors could spend it.

## Evaluation

### Benchmark

73 questions over three synthetic tables: `companies` (14 rows, wide financial data with
gaps), `sales` (150 rows, one per order) and `students` (60 rows).

| Category | Questions | Example |
|---|---|---|
| Lookup | 12 | What was Cobalt Systems' revenue in 2024? |
| Aggregation | 12 | How many orders came from the West region? |
| Comparison | 12 | Who has completed more credits, Priya Raman or Marcus Lee? |
| Numerical | 12 | What percentage of all units sold came from the Electronics category? |
| Multi-step | 12 | Among Technology companies, which had the highest net profit margin? |
| Unanswerable | 13 | Which company spent the most on research and development? |

- **Ground truth** is computed in `evaluation/benchmark.py` with plain Pandas and its own
  CSV reader, independently of the TableMind loader and executor.
- **Oracle check:** 63 questions have a hand-written reference plan. Executing them must
  reproduce the ground truth, which tests the executor at seven table sizes.
- **Synthetic data** gives exact answers and cannot have been memorised by a model.

### Scoring

The same function scores every system (`evaluation/scoring.py`).

- Numbers must be within 0.0051 (rounding to two decimals), and exactly one candidate
  number may be offered.
- Names must match exactly, ignoring case. Sets ignore order; rankings do not.
- Unanswerable questions need an explicit refusal. A refusal caused only by a faulty
  filter earns no credit.

### Experiments

```bash
python -m evaluation.run --system oracle      # executor check
python -m evaluation.run --system rules       # offline baseline

# Main comparison: the model reads the table  vs  the model only plans
python -m evaluation.run --system direct
python -m evaluation.run --system planner --bare     # no repair, linking or guard
python -m evaluation.compare results/direct-MODEL results/planner-MODEL-bare

# Ablations: what does each extra add?
python -m evaluation.run --system planner                    # full system
python -m evaluation.run --system planner --max-repairs 0
python -m evaluation.run --system planner --no-linking
python -m evaluation.run --system planner --no-guard

# Table size (repeat for 25, 50, 100, 300, 600, 1000)
python -m evaluation.run --system direct --sales-rows 600
python -m evaluation.run --system planner --bare --sales-rows 600
```

Replace `MODEL` with the folder name the run prints. Model replies are cached in
`results/llm_cache.jsonl`, so reruns are free and repeatable. For independent trials use
`--no-cache --run-name trial2`. `--limit 5` is a cheap smoke test.

The main comparison switches off the extras so that neither side gets retries or checks
the other lacks. Both prompts share the same refusal instruction and three matching
examples. They still differ in necessary ways: the planner prompt describes the plan
language, and the direct prompt allows step-by-step reasoning.

### Error analysis

Each run writes to `results/<run>/`:

| File | Content |
|---|---|
| `report.md` | Accuracy with 95% Wilson intervals by category and dataset, refusal and hallucination rates, every wrong answer |
| `errors.csv` | One row per wrong answer with the plan and empty `manual_label` and `notes` columns |
| `records.jsonl` | Full per-question records |
| `summary.json` | Aggregates used by `compare.py` |

Automatic labels (`hallucinated_answer`, `wrong_columns`, `wrong_filter`, `wrong_value`
and others, defined in `evaluation/error_analysis.py`) compare a wrong plan with the
reference plan. A different but valid approach can be mislabelled once the answer is
wrong for another reason, so confirm labels by hand before drawing conclusions.

## Results

Reports are in [`docs/results/`](docs/results/). Run on 150 sales rows.

| System | Overall | Lookup | Aggreg. | Compar. | Numer. | Multi-step | Unanswerable |
|---|---|---|---|---|---|---|---|
| Oracle (executor check, not a model) | 73/73 | 12/12 | 12/12 | 12/12 | 12/12 | 12/12 | 13/13 |
| Offline keyword rules | 23/73 | 4/12 | 9/12 | 3/12 | 1/12 | 3/12 | 3/13 |
| LLM, direct | not yet run | | | | | | |
| LLM planner + Pandas, bare | not yet run | | | | | | |
| LLM planner + Pandas, full | not yet run | | | | | | |

For the keyword baseline, the largest failure groups were questions it could not
interpret (22) and plans using the wrong columns (15). It answered 4 of 13 unanswerable
questions. Its rules were adjusted during development by someone who could see the
benchmark, so treat its score as a development score, not a measure of generalisation.

No conclusion about language models can be drawn until the LLM rows are filled in.

## Limitations

**Plan language**
- One table; no joins.
- Steps form a single chain, so two separately filtered subsets cannot be combined.
- No date-part extraction, string manipulation, correlation or standard deviation.
- OR conditions work only across values of one column.
- Yes/no questions ("Is A larger than B?") are answered with the larger item, not yes or no.

**Reliability**
- A valid plan can still answer a different question from the one asked.
- The explanation check compares numbers only. It cannot detect a wrong name, a wrong
  claim in words ("roughly double"), or a right number used wrongly.
- Cleaning is heuristic. Units such as `1.5M` and decimal commas are not parsed (a
  warning is shown for affected columns).
- Text differing only in letter case is merged in columns with 50 or fewer categories.
- Evidence row numbers count data rows and skip blank lines.

**Evaluation**
- 73 questions is small; per-category intervals are wide.
- The data is clean and synthetic, and questions are templated, with no paraphrases.
- One benchmark was used while building the system. A held-out set written afterwards,
  ideally by someone else, is needed for a fair claim.
- Exact name matching may penalise a direct answer such as "North region" for "North".
  Check these by hand.

## Possible next steps

1. A held-out and paraphrased question set, plus a real public dataset.
2. Compare the plan language with sandboxed model-written Pandas: expressiveness against
   safety and error rate.
3. Self-consistency: sample several plans and refuse when their results disagree.
4. Ask a clarifying question when a column reference is ambiguous.
5. A user study: do people catch wrong answers better when they can see the plan and evidence?

## Project layout

```
app.py               Streamlit interface
tablemind/           pipeline (load, link, plan, validate, execute, explain)
evaluation/          data generator, benchmark, systems, scoring, reports
tests/               pytest suite, including a fake model server
data/samples/        synthetic CSVs
docs/results/        committed evaluation reports
```

Dependencies: `pandas` (computation), `requests` (model API calls), `streamlit`
(interface) and `pytest` (tests).
