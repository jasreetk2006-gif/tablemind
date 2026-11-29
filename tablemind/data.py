"""Stage 0: load a CSV, clean it conservatively, and profile its schema.

Everything is first read as text. A column is converted to numbers only when
(almost) all of its non-empty cells look numeric, and every conversion that
loses information is reported to the user as a warning.
"""

from __future__ import annotations

import csv
import io
import re
from warnings import catch_warnings, simplefilter
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

# Always treated as missing.
MISSING_TOKENS = {"", "n/a", "nan", "null"}
# Missing only inside numeric columns: in text, "NA" or "None" can be real categories.
NUMERIC_MISSING_TOKENS = MISSING_TOKENS | {"na", "none", "-", "--", "?"}
MAX_CATEGORIES = 50  # case variants are merged only in columns with at most this many values
NUMERIC_THRESHOLD = 0.9  # share of non-missing cells that must parse as numbers
# Accepts 1234, -12.5, 1,234,567, $1,200, -$3.5, 45%, 1e6
_ACCOUNTING = re.compile(r"^\(([$€£]?[\d,.]+%?)\)$")  # (1,200) means -1200
_NUMBER = re.compile(
    r"^(?:[+-]?[$€£]?|[$€£][+-])"  # sign before or after the currency symbol, once
    r"(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d*)?|\.\d+)"
    r"(?:[eE][+-]?\d+)?%?$"
)
ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


@dataclass
class ColumnProfile:
    name: str
    kind: str  # "number", "date" or "text"
    missing: int
    unique: int
    samples: list = field(default_factory=list)


@dataclass
class Table:
    df: pd.DataFrame  # cleaned values, index = 0..n-1
    raw: pd.DataFrame  # original strings, used to show evidence exactly as uploaded
    columns: dict[str, ColumnProfile]
    warnings: list[str]
    name: str = "table"
    # Cleaning decisions that can change an answer; repeated next to answers using the column.
    notes: dict[str, list[str]] = field(default_factory=dict)

    def schema(self) -> list[dict]:
        """Compact description of the table. This, not the full CSV, goes to the planner."""
        return [
            {
                "name": c.name,
                "type": c.kind,
                "missing": c.missing,
                "unique": c.unique,
                "sample_values": c.samples,
            }
            for c in self.columns.values()
        ]


def _parse_number(text: str) -> float | None:
    text = text.strip()
    negative = _ACCOUNTING.match(text)
    if negative:
        text = "-" + negative.group(1)
    if not _NUMBER.match(text):
        return None
    return float(re.sub(r"[$€£,%]", "", text))


def _has_leading_zero(text: str) -> bool:
    """IDs and ZIP codes such as 00123 must stay text."""
    digits = text.strip().lstrip("+-")
    return len(digits) > 1 and digits[0] == "0" and digits[1].isdigit()


def _read_text(source) -> str:
    content = source.read() if hasattr(source, "read") else Path(source).read_bytes()
    return content.decode("utf-8-sig") if isinstance(content, bytes) else content


def _check_shape(text: str) -> None:
    """Reject files that Pandas would silently misalign or rename."""
    reader = csv.reader(io.StringIO(text), skipinitialspace=True)
    header = next((row for row in reader if any(cell.strip() for cell in row)), [])
    header = [h.strip() for h in header]
    if len(set(header)) != len(header):
        raise ValueError("Column names must be unique.")
    for row in reader:
        if any(cell.strip() for cell in row[len(header):]):
            raise ValueError(
                f"Line {reader.line_num} has more fields than the header. "
                "Check for unquoted commas.")


def load_table(source, name: str = "table", max_samples: int = 5) -> Table:
    """Load a CSV from a path or file-like object."""
    try:
        text = _read_text(source)
        _check_shape(text)
        with catch_warnings():
            # _check_shape already proved that any surplus fields are empty.
            simplefilter("ignore", pd.errors.ParserWarning)
            raw = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False,
                              skipinitialspace=True, index_col=False)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError, csv.Error) as exc:
        raise ValueError(f"Could not read this file as a UTF-8 CSV: {exc}") from exc
    raw.columns = [str(c).strip() for c in raw.columns]
    if raw.empty:
        raise ValueError("The CSV has a header but no data rows.")
    if "__rows__" in raw.columns:
        raise ValueError("'__rows__' is a reserved column name.")
    raw = raw.reset_index(drop=True)

    df = pd.DataFrame(index=raw.index)
    columns: dict[str, ColumnProfile] = {}
    warnings: list[str] = []
    notes: dict[str, list[str]] = {}

    def note(column: str, message: str) -> None:
        notes.setdefault(column, []).append(message)
        warnings.append(message)

    for col in raw.columns:
        text = raw[col].fillna("").astype(str).str.strip()
        present = text[~text.str.lower().isin(NUMERIC_MISSING_TOKENS)]
        parsed = present.map(_parse_number)
        share = parsed.notna().mean() if len(present) else 0.0
        numeric = (len(present) > 0 and share >= NUMERIC_THRESHOLD
                   and not present.map(_has_leading_zero).any())
        symbols = {ch for v in present for ch in v if ch in "$€£"}
        if numeric and len(symbols) > 1:
            numeric = False
            note(col, f"Column '{col}' mixes currencies, so it is kept as text (no conversion).")

        if numeric:
            kind = "number"
            values = pd.Series(float("nan"), index=raw.index, dtype="float64")
            values.loc[present.index] = pd.to_numeric(parsed, errors="coerce")
            bad = present[parsed.isna()]
            if len(bad):
                note(col, f"Column '{col}': {len(bad)} non-numeric value(s) such as "
                          f"'{bad.iloc[0]}' are treated as missing.")
            percent = present.str.rstrip(")").str.endswith("%")
            if percent.any() and not percent.all():
                note(col, f"Column '{col}' mixes percentages and plain numbers.")
            df[col] = values
        else:
            missing_mask = text.str.lower().isin(MISSING_TOKENS)
            present = text[~missing_mask]
            kind = "date" if len(present) and present.str.match(ISO_DATE).all() else "text"
            cleaned = text.where(~missing_mask, None)
            folded = present.str.casefold()
            if folded.nunique() <= MAX_CATEGORIES and present.nunique() > folded.nunique():
                spelling = present.groupby(folded).first()  # first spelling seen
                cleaned.loc[present.index] = folded.map(spelling)
                note(col, f"Column '{col}': values differing only in letter case were merged.")
            df[col] = cleaned

        distinct = df[col].dropna().unique()
        # Low-cardinality text columns are listed in full so filters use real values.
        limit = 25 if kind == "text" and len(distinct) <= 25 else max_samples
        samples = [v.item() if hasattr(v, "item") else v for v in distinct[:limit]]
        missing = int(df[col].isna().sum())
        if missing:
            warnings.append(f"Column '{col}' has {missing} missing value(s).")
        columns[col] = ColumnProfile(col, kind, missing, len(distinct), samples)

    return Table(df=df, raw=raw, columns=columns, warnings=warnings, name=name, notes=notes)
