"""Benchmark questions, ground truth and reference ("gold") plans.

Ground truth is computed here with plain Pandas, from its own CSV reader. It does
NOT use TableMind's loader or executor, so the two can check each other.

Convention for gaps: aggregates and rankings ignore missing values.

    python -m evaluation.benchmark      # prints every question with its answer
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import pandas as pd

CATEGORIES = ["lookup", "aggregation", "comparison", "numerical", "multistep", "unanswerable"]


@dataclass
class Question:
    id: str
    dataset: str
    category: str
    question: str
    kind: str  # "number", "entity", "set", "ranking" or "insufficient"
    gold: Callable | None  # DataFrame -> ground-truth value
    plan: dict | None  # reference plan (None when only a refusal makes sense)

    def answer(self, frame: pd.DataFrame):
        return None if self.gold is None else self.gold(frame)


def read_truth_frame(path) -> pd.DataFrame:
    return pd.read_csv(path, thousands=",")


# ---- small helpers for ground truth ----------------------------------------
def only(series: pd.Series):
    assert len(series) == 1, f"expected exactly one value, got {len(series)}"
    value = series.iloc[0]
    return value.item() if hasattr(value, "item") else value


def best(series: pd.Series, largest: bool = True):
    """Index label of the unique maximum (or minimum). Ties would make a question ambiguous."""
    series = series.dropna()
    extreme = series.max() if largest else series.min()
    winners = series[series == extreme]
    assert len(winners) == 1, f"ambiguous question: tie between {list(winners.index)}"
    return winners.index[0]


def company(d, name, column):
    return only(d.loc[d.company == name, column])


def order(d, order_id, column):
    return only(d.loc[d.order_id == order_id, column])


def student(d, name, column):
    return only(d.loc[d["name"] == name, column])


def revenue(d):
    return d.units * d.unit_price


def growth(d):
    r23, r24 = d.set_index("company").revenue_2023_musd, d.set_index("company").revenue_2024_musd
    return (r24 - r23) / r23 * 100


# ---- small helpers for gold plans -------------------------------------------
def F(column, cmp, value):
    return {"op": "filter", "column": column, "cmp": cmp, "value": value}


def REF(agg, column, by=None):
    return {"agg": agg, "column": column, **({"by": by} if by else {})}


def D(name, fn, x, y):
    return {"op": "derive", "name": name, "fn": fn, "args": [x, y]}


def A(*metrics, by=None):
    step = {"op": "aggregate", "metrics": [{"column": c, "fn": f, "name": n} for c, f, n in metrics]}
    if by:
        step["by"] = by
    return step


def TOP(by, order="desc", n=1):
    return {"op": "top", "by": by, "n": n, "order": order}


def DIFF(key, a, b, column, name="difference"):
    return {"op": "difference", "key": key, "a": a, "b": b, "column": column, "name": name}


def P(category, answer, *steps):
    return {"status": "ok", "category": category, "steps": list(steps), "answer_columns": answer}


def _build(dataset, rows):
    counters, out = {}, []
    for category, question, kind, gold, plan in rows:
        counters[category] = counters.get(category, 0) + 1
        qid = f"{dataset[:3]}-{category[:3]}-{counters[category]}"
        if plan is not None and category == "unanswerable":
            plan = {**plan, "category": "lookup"}
        out.append(Question(qid, dataset, category, question, kind, gold, plan))
    return out


def U(question, plan=None):
    """An unanswerable question: the only correct behaviour is to refuse."""
    return ("unanswerable", question, "insufficient", None, plan)


R23, R24, NI = "revenue_2023_musd", "revenue_2024_musd", "net_income_2024_musd"
L, AG, C, N, M = "lookup", "aggregation", "comparison", "numerical", "multistep"

COMPANY_QUESTIONS = _build("companies", [
    (L, "What was Cobalt Systems' revenue in 2024?", "number",
     lambda d: company(d, "Cobalt Systems", R24),
     P(L, [R24], F("company", "==", "Cobalt Systems"))),
    (L, "In which city is Everline Health headquartered?", "entity",
     lambda d: company(d, "Everline Health", "headquarters"),
     P(L, ["headquarters"], F("company", "==", "Everline Health"))),
    (L, "How many employees does Granite Logistics have?", "number",
     lambda d: company(d, "Granite Logistics", "employees"),
     P(L, ["employees"], F("company", "==", "Granite Logistics"))),
    (L, "What sector is Lumen Media in?", "entity",
     lambda d: company(d, "Lumen Media", "sector"),
     P(L, ["sector"], F("company", "==", "Lumen Media"))),

    (AG, "What was the total revenue of all Technology companies in 2024?", "number",
     lambda d: d.loc[d.sector == "Technology", R24].sum(),
     P(AG, ["total"], F("sector", "==", "Technology"), A((R24, "sum", "total")))),
    (AG, "How many companies are headquartered in Austin?", "number",
     lambda d: int((d.headquarters == "Austin").sum()),
     P(AG, ["n"], F("headquarters", "==", "Austin"), A(("*", "count", "n")))),
    (AG, "What was the combined 2024 net income across all companies that reported it?", "number",
     lambda d: d[NI].sum(),
     P(AG, ["total"], A((NI, "sum", "total")))),
    (AG, "What is the median 2024 revenue across all companies?", "number",
     lambda d: d[R24].median(),
     P(AG, ["med"], A((R24, "median", "med")))),

    (C, "Which company had the highest revenue in 2024?", "entity",
     lambda d: best(d.set_index("company")[R24]),
     P(C, ["company"], TOP(R24))),
    (C, "Which company has the fewest employees?", "entity",
     lambda d: best(d.set_index("company").employees, largest=False),
     P(C, ["company"], TOP("employees", "asc"))),
    (C, "Which had higher 2024 revenue, Dunmore Foods or Fernwood Retail?", "entity",
     lambda d: best(d[d.company.isin(["Dunmore Foods", "Fernwood Retail"])].set_index("company")[R24]),
     P(C, ["company"], F("company", "in", ["Dunmore Foods", "Fernwood Retail"]), TOP(R24))),
    (C, "How much more revenue did Northwind Cloud earn than Juniper Software in 2024?", "number",
     lambda d: company(d, "Northwind Cloud", R24) - company(d, "Juniper Software", R24),
     P(C, ["difference"], DIFF("company", "Northwind Cloud", "Juniper Software", R24))),

    (N, "What was Helio Robotics' percentage revenue growth from 2023 to 2024?", "number",
     lambda d: growth(d)["Helio Robotics"],
     P(N, ["g"], F("company", "==", "Helio Robotics"), D("g", "pct_change", R23, R24))),
    (N, "Which company had the highest percentage revenue growth between 2023 and 2024?", "entity",
     lambda d: best(growth(d)),
     P(N, ["company", "g"], D("g", "pct_change", R23, R24), TOP("g"))),
    (N, "What was Ivory Bank's net profit margin in 2024, as a percentage of its 2024 revenue?", "number",
     lambda d: company(d, "Ivory Bank", NI) / company(d, "Ivory Bank", R24) * 100,
     P(N, ["margin"], F("company", "==", "Ivory Bank"), D("margin", "percent_of", NI, R24))),
    (N, "What percentage of total 2024 revenue came from Northwind Cloud?", "number",
     lambda d: company(d, "Northwind Cloud", R24) / d[R24].sum() * 100,
     P(N, ["share"], D("share", "percent_of", R24, REF("sum", R24)),
       F("company", "==", "Northwind Cloud"))),

    (M, "Among Technology companies, which one had the highest 2024 net profit margin?", "entity",
     lambda d: best((lambda t: t[NI] / t[R24])(d[d.sector == "Technology"].set_index("company"))),
     P(M, ["company", "margin"], F("sector", "==", "Technology"),
       D("margin", "percent_of", NI, R24), TOP("margin"))),
    (M, "Which sector had the highest total revenue in 2024?", "entity",
     lambda d: best(d.groupby("sector")[R24].sum()),
     P(M, ["sector"], A((R24, "sum", "total"), by=["sector"]), TOP("total"))),
    (M, "How many companies saw their revenue decline from 2023 to 2024?", "number",
     lambda d: int((d[R24] < d[R23]).sum()),
     P(M, ["n"], D("change", "subtract", R24, R23), F("change", "<", 0), A(("*", "count", "n")))),
    (M, "List the three companies with the largest absolute revenue increase from 2023 to 2024, largest first.",
     "ranking",
     lambda d: list((d.set_index("company")[R24] - d.set_index("company")[R23])
                    .dropna().sort_values(ascending=False).head(3).index),
     P(M, ["company"], D("change", "subtract", R24, R23), TOP("change", "desc", 3))),

    U("What was Aster Labs' revenue in 2021?"),
    U("Which company spent the most on research and development?"),
    U("What was Zephyr Dynamics' revenue in 2024?",
      P(L, [R24], F("company", "==", "Zephyr Dynamics"))),
    U("Why did Dunmore Foods' revenue change in 2024?"),
    U("What was Marlow Pharma's net income in 2024?",
      P(L, [NI], F("company", "==", "Marlow Pharma"))),
])

SALES_QUESTIONS = _build("sales", [
    (L, "What product was sold in order 1007?", "entity",
     lambda d: order(d, 1007, "product"), P(L, ["product"], F("order_id", "==", 1007))),
    (L, "How many units were in order 1012?", "number",
     lambda d: order(d, 1012, "units"), P(L, ["units"], F("order_id", "==", 1012))),
    (L, "Which region was order 1020 from?", "entity",
     lambda d: order(d, 1020, "region"), P(L, ["region"], F("order_id", "==", 1020))),
    (L, "What was the unit price for order 1003?", "number",
     lambda d: order(d, 1003, "unit_price"), P(L, ["unit_price"], F("order_id", "==", 1003))),

    (AG, "How many orders came from the West region?", "number",
     lambda d: int((d.region == "West").sum()),
     P(AG, ["n"], F("region", "==", "West"), A(("*", "count", "n")))),
    (AG, "What is the total number of units sold in the Furniture category?", "number",
     lambda d: d.loc[d.category == "Furniture", "units"].sum(),
     P(AG, ["total"], F("category", "==", "Furniture"), A(("units", "sum", "total")))),
    (AG, "What is the average unit price across all orders?", "number",
     lambda d: d.unit_price.mean(), P(AG, ["avg"], A(("unit_price", "mean", "avg")))),
    (AG, "How many different products appear in the data?", "number",
     lambda d: d["product"].nunique(), P(AG, ["n"], A(("product", "nunique", "n")))),

    (C, "Which region placed the most orders?", "entity",
     lambda d: best(d.region.value_counts()),
     P(C, ["region"], A(("*", "count", "n"), by=["region"]), TOP("n"))),
    (C, "Which product sold the most units in total?", "entity",
     lambda d: best(d.groupby("product").units.sum()),
     P(C, ["product"], A(("units", "sum", "total"), by=["product"]), TOP("total"))),
    (C, "Did the North region or the South region sell more units?", "entity",
     lambda d: best(d[d.region.isin(["North", "South"])].groupby("region").units.sum()),
     P(C, ["region"], F("region", "in", ["North", "South"]),
       A(("units", "sum", "total"), by=["region"]), TOP("total"))),
    (C, "What is total units sold in the East region minus total units sold in the West region?", "number",
     lambda d: d.loc[d.region == "East", "units"].sum() - d.loc[d.region == "West", "units"].sum(),
     P(C, ["difference"], A(("units", "sum", "total"), by=["region"]),
       DIFF("region", "East", "West", "total"))),

    (N, "What was the total revenue across all orders, where revenue is units times unit price?", "number",
     lambda d: revenue(d).sum(),
     P(N, ["total"], D("revenue", "multiply", "units", "unit_price"), A(("revenue", "sum", "total")))),
    (N, "What was the revenue (units times unit price) of order 1015?", "number",
     lambda d: order(d, 1015, "units") * order(d, 1015, "unit_price"),
     P(N, ["revenue"], F("order_id", "==", 1015), D("revenue", "multiply", "units", "unit_price"))),
    (N, "What percentage of all units sold came from the Electronics category?", "number",
     lambda d: d.loc[d.category == "Electronics", "units"].sum() / d.units.sum() * 100,
     P(N, ["share"], D("part", "percent_of", "units", REF("sum", "units")),
       F("category", "==", "Electronics"), A(("part", "sum", "share")))),
    (N, "What is the average revenue per order (units times unit price) in the South region?", "number",
     lambda d: revenue(d[d.region == "South"]).mean(),
     P(N, ["avg"], F("region", "==", "South"), D("revenue", "multiply", "units", "unit_price"),
       A(("revenue", "mean", "avg")))),

    (M, "Which product generated the most revenue (units times unit price)?", "entity",
     lambda d: best(revenue(d).groupby(d["product"]).sum()),
     P(M, ["product"], D("revenue", "multiply", "units", "unit_price"),
       A(("revenue", "sum", "total"), by=["product"]), TOP("total"))),
    (M, "Which region had the highest Electronics revenue (units times unit price) in 2024?", "entity",
     lambda d: best((lambda t: revenue(t).groupby(t.region).sum())(
         d[(d.category == "Electronics") & d.order_date.str.startswith("2024")])),
     P(M, ["region"], F("category", "==", "Electronics"), F("order_date", ">=", "2024-01-01"),
       F("order_date", "<=", "2024-12-31"), D("revenue", "multiply", "units", "unit_price"),
       A(("revenue", "sum", "total"), by=["region"]), TOP("total"))),
    (M, "Among orders of more than 5 units, which region has the highest average unit price?", "entity",
     lambda d: best(d[d.units > 5].groupby("region").unit_price.mean()),
     P(M, ["region"], F("units", ">", 5), A(("unit_price", "mean", "avg"), by=["region"]), TOP("avg"))),
    (M, "How many orders had revenue (units times unit price) above the average order revenue?", "number",
     lambda d: int((revenue(d) > revenue(d).mean()).sum()),
     P(M, ["n"], D("revenue", "multiply", "units", "unit_price"),
       F("revenue", ">", REF("mean", "revenue")), A(("*", "count", "n")))),

    U("What was the total profit across all orders?"),
    U("Which sales representative closed the most orders?"),
    U("How many units were sold in 2022?"),
    U("How many units will be sold next quarter?"),
])

STUDENT_QUESTIONS = _build("students", [
    (L, "What is Priya Raman's GPA?", "number",
     lambda d: student(d, "Priya Raman", "gpa"),
     P(L, ["gpa"], F("name", "==", "Priya Raman"))),
    (L, "What is Marcus Lee's major?", "entity",
     lambda d: student(d, "Marcus Lee", "major"),
     P(L, ["major"], F("name", "==", "Marcus Lee"))),
    (L, "How many credits has Elena Petrova completed?", "number",
     lambda d: student(d, "Elena Petrova", "credits"),
     P(L, ["credits"], F("name", "==", "Elena Petrova"))),
    (L, "Does Jamal Carter have a scholarship?", "entity",
     lambda d: student(d, "Jamal Carter", "scholarship"),
     P(L, ["scholarship"], F("name", "==", "Jamal Carter"))),

    (AG, "How many students are majoring in Biology?", "number",
     lambda d: int((d.major == "Biology").sum()),
     P(AG, ["n"], F("major", "==", "Biology"), A(("*", "count", "n")))),
    (AG, "What is the average GPA of all students?", "number",
     lambda d: d.gpa.mean(), P(AG, ["avg"], A(("gpa", "mean", "avg")))),
    (AG, "What is the highest number of credits any student has completed?", "number",
     lambda d: d.credits.max(), P(AG, ["most"], A(("credits", "max", "most")))),
    (AG, "How many students have a scholarship?", "number",
     lambda d: int((d.scholarship == "Yes").sum()),
     P(AG, ["n"], F("scholarship", "==", "Yes"), A(("*", "count", "n")))),

    (C, "Which student has the highest GPA?", "entity",
     lambda d: best(d.set_index("name").gpa), P(C, ["name"], TOP("gpa"))),
    (C, "Who has completed more credits, Priya Raman or Marcus Lee?", "entity",
     lambda d: best(d[d["name"].isin(["Priya Raman", "Marcus Lee"])].set_index("name").credits),
     P(C, ["name"], F("name", "in", ["Priya Raman", "Marcus Lee"]), TOP("credits"))),
    (C, "Which major has the most students?", "entity",
     lambda d: best(d.major.value_counts()),
     P(C, ["major"], A(("*", "count", "n"), by=["major"]), TOP("n"))),
    (C, "What is Priya Raman's GPA minus Marcus Lee's GPA?", "number",
     lambda d: student(d, "Priya Raman", "gpa") - student(d, "Marcus Lee", "gpa"),
     P(C, ["difference"], DIFF("name", "Priya Raman", "Marcus Lee", "gpa"))),

    (N, "What percentage of students have a scholarship?", "number",
     lambda d: (d.scholarship == "Yes").mean() * 100,
     P(N, ["share"], A(("*", "count", "n"), by=["scholarship"]),
       D("share", "percent_of", "n", REF("sum", "n")), F("scholarship", "==", "Yes"))),
    (N, "How many more credits does Elena Petrova need to reach 120?", "number",
     lambda d: 120 - student(d, "Elena Petrova", "credits"),
     P(N, ["needed"], F("name", "==", "Elena Petrova"), D("needed", "subtract", 120, "credits"))),
    (N, "How much higher is the average GPA of students with a scholarship than of students without one?",
     "number",
     lambda d: d[d.scholarship == "Yes"].gpa.mean() - d[d.scholarship == "No"].gpa.mean(),
     P(N, ["difference"], A(("gpa", "mean", "avg"), by=["scholarship"]),
       DIFF("scholarship", "Yes", "No", "avg"))),
    (N, "What is Priya Raman's GPA as a percentage of 4.0?", "number",
     lambda d: student(d, "Priya Raman", "gpa") / 4.0 * 100,
     P(N, ["pct"], F("name", "==", "Priya Raman"), D("pct", "percent_of", "gpa", 4.0))),

    (M, "Which major has the highest average GPA?", "entity",
     lambda d: best(d.groupby("major").gpa.mean()),
     P(M, ["major"], A(("gpa", "mean", "avg"), by=["major"]), TOP("avg"))),
    (M, "How many Computer Science seniors have a GPA above 3.5?", "number",
     lambda d: int(((d.major == "Computer Science") & (d.class_year == "Senior") & (d.gpa > 3.5)).sum()),
     P(M, ["n"], F("major", "==", "Computer Science"), F("class_year", "==", "Senior"),
       F("gpa", ">", 3.5), A(("*", "count", "n")))),
    (M, "Which Mathematics majors have a GPA above the average GPA of all students?", "set",
     lambda d: list(d[(d.major == "Mathematics") & (d.gpa > d.gpa.mean())]["name"]),
     P(M, ["name"], F("gpa", ">", REF("mean", "gpa")), F("major", "==", "Mathematics"))),
    (M, "How many students have a GPA above the average GPA of their own major?", "number",
     lambda d: int((d.gpa > d.groupby("major").gpa.transform("mean")).sum()),
     P(M, ["n"], F("gpa", ">", REF("mean", "gpa", ["major"])), A(("*", "count", "n")))),

    U("What is the average age of the students?"),
    U("Which professor teaches the most students?"),
    U("What is Theodore Quill's GPA?", P(L, ["gpa"], F("name", "==", "Theodore Quill"))),
    U("How satisfied are students with their majors?"),
])

QUESTIONS = COMPANY_QUESTIONS + SALES_QUESTIONS + STUDENT_QUESTIONS

if __name__ == "__main__":
    from .make_data import DATA_DIR

    frames = {name: read_truth_frame(DATA_DIR / f"{name}.csv")
              for name in ("companies", "sales", "students")}
    for q in QUESTIONS:
        print(f"{q.id:12} {q.question}\n{'':12} -> {q.answer(frames[q.dataset]) if q.gold else 'REFUSE'}")
    print(f"\n{len(QUESTIONS)} questions")
