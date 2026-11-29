"""TableMind web interface.   streamlit run app.py"""

import io
import json
import re
from pathlib import Path

import streamlit as st

from tablemind import TableMind, load_table
from tablemind.errors import LLMError
from tablemind.llm import LLMClient
from tablemind.planner_llm import LLMPlanner
from tablemind.planner_rules import RuleBasedPlanner

SAMPLES = Path(__file__).parent / "data" / "samples"
EXAMPLES = {
    "companies.csv": "Which company had the highest percentage revenue growth between 2023 and 2024?",
    "sales.csv": "How many orders came from the West region?",
    "students.csv": "Which major has the highest average gpa?",
}
MAX_ROWS_SHOWN = 200

st.set_page_config(page_title="TableMind", layout="wide")
st.title("TableMind")
st.caption("Ask questions about a CSV. A planner decides what to compute; Pandas does the math.")


@st.cache_data(show_spinner=False)
def read(content: bytes, name: str):
    return load_table(io.BytesIO(content), name=name)


def literal(text: str) -> str:
    """Escape Markdown so file contents cannot render as links or formatting."""
    return re.sub(r"([\\`*_{}\[\]()<>#+\-.!|$~:])", r"\\\1", str(text))


def spreadsheet_safe(frame):
    """Stop spreadsheet programs from running cells that look like formulas."""
    def safe(value):
        text = str(value)
        formula = text.startswith(("=", "+", "-", "@", "\t", "\r"))
        return "'" + text if formula and not re.match(r"^[+-]?[\d.,]+%?$", text) else value

    return frame.apply(lambda column: column.map(safe))


with st.sidebar:
    st.header("Data")
    uploaded = st.file_uploader("Upload a CSV", type=["csv"])
    sample = st.selectbox("...or use a sample", list(EXAMPLES), disabled=uploaded is not None)

    st.header("Question understanding")
    mode = st.radio("Planner", ["Offline rules (limited)", "Language model"])
    planner_settings, explain_with_llm = {}, False
    if mode == "Language model":
        provider = st.selectbox(
            "API format", ["openai", "anthropic"],
            help="'openai' also covers compatible servers such as a local Ollama.")
        planner_settings = {
            "provider": provider,
            "model": st.text_input("Model name", help="Blank uses TABLEMIND_MODEL."),
            "base_url": st.text_input("Base URL (optional)",
                                      help="Ollama: http://localhost:11434/v1"),
            "api_key": st.text_input("API key", type="password",
                                     help="Blank uses the environment variable, unless you typed a "
                                           "base URL above. Never saved."),
        }
        explain_with_llm = st.checkbox(
            "Let the model word the explanation",
            help="Sends up to 10 result rows. Rejected if it introduces unknown numbers.")
        st.caption("The planner receives column names, types, sample values and any cell "
                   "values named in your question, not the whole file.")

try:
    if uploaded is not None:
        table = read(uploaded.getvalue(), uploaded.name)
    else:
        table = read((SAMPLES / sample).read_bytes(), sample)
except (OSError, ValueError) as exc:
    st.error(literal(exc))
    st.stop()

st.subheader(literal(f"{table.name}: {len(table.df):,} rows, {len(table.columns)} columns"))
st.dataframe(table.raw.head(MAX_ROWS_SHOWN), hide_index=True)
with st.expander("Detected schema and data warnings"):
    st.dataframe(
        [{"column": c.name, "type": c.kind, "missing": c.missing, "unique": c.unique}
         for c in table.columns.values()], hide_index=True)
    for warning in table.warnings:
        st.warning(literal(warning))

with st.form("ask"):
    question = st.text_input(
        "Question", placeholder=EXAMPLES.get(table.name, "e.g. What is the average of ...?"))
    submitted = st.form_submit_button("Ask", type="primary")

if submitted:
    try:
        client = LLMClient.from_env(**planner_settings) if mode == "Language model" else None
    except (LLMError, ValueError) as exc:
        st.error(str(exc))
        st.stop()
    planner = LLMPlanner(client) if client else RuleBasedPlanner()
    mind = TableMind(planner, explainer_client=client if explain_with_llm else None)
    with st.spinner("Working..."):
        response = mind.ask(question, table)

    # st.text and st.code show model- and file-derived strings literally, not as Markdown.
    st.subheader("Answer")
    if response.status == "answered":
        st.success("Computed from your data")
    elif response.status == "insufficient_data":
        st.warning("Not enough information")
    elif response.status == "unsupported":
        st.info("This planner cannot interpret the question. Try the language model planner.")
    else:
        st.error("The question could not be processed")
    st.text(response.answer)

    for message in response.warnings:
        st.warning(literal(message))
    if client is None and response.status == "answered":
        st.info("The offline planner matches keywords and can ignore parts of a question. "
                "Check the query plan below before trusting this answer.")

    if response.result is not None:
        st.subheader("How it was obtained")
        st.text(response.explanation)
        st.dataframe(response.result.table.head(MAX_ROWS_SHOWN), hide_index=True)

        st.subheader("Supporting evidence")
        used = ", ".join(response.result.columns_used) or "none"
        st.text(f"Columns used: {used}\n"
                f"Source rows behind the result: {len(response.result.row_ids)}\n"
                f"Other rows used in the calculation: {len(response.result.context_row_ids)}")
        st.dataframe(response.evidence.head(MAX_ROWS_SHOWN), hide_index=True)
        st.download_button("Download all evidence rows", spreadsheet_safe(response.evidence).to_csv(index=False),
                           file_name="evidence.csv", mime="text/csv")

        with st.expander("Execution trace (including ranked candidates and reference values)"):
            st.code(json.dumps(response.result.trace, indent=2, default=str), language="json")
    if response.plan is not None:
        with st.expander("Query plan"):
            st.code(json.dumps(response.plan, indent=2, default=str), language="json")
            st.caption(f"Plan repair attempts used: {response.repairs}. A plan can run "
                       "correctly and still misread the question, so check it matches your intent.")
