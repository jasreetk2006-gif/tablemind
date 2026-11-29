import io

import pytest

from tablemind import load_table
from tablemind.linking import link, missing_years


def test_currency_percent_and_missing_values_are_cleaned(table):
    assert table.df["revenue_2023"].tolist()[:3] == [1000.0, 2000.0, 500.0]
    assert table.df["margin"].tolist()[:3] == [10.0, 25.0, 5.0]
    assert table.columns["revenue_2023"].missing == 1
    assert table.columns["margin"].kind == "number"
    assert table.raw["revenue_2024"][0] == "$1,500"  # evidence keeps the original text


def test_ids_with_leading_zeros_stay_text():
    t = load_table(io.StringIO("zip,n\n00123,1\n98001,2\n"))
    assert t.columns["zip"].kind == "text"
    assert t.df["zip"].tolist() == ["00123", "98001"]


def test_mostly_numeric_column_reports_discarded_values():
    rows = "\n".join(["v"] + [str(i) for i in range(19)] + ["oops"])
    t = load_table(io.StringIO(rows))
    assert t.columns["v"].kind == "number"
    assert any("oops" in w for w in t.warnings)


def test_mostly_text_column_is_not_converted():
    t = load_table(io.StringIO("code\nA1\n22\nB3\n"))
    assert t.columns["code"].kind == "text"


@pytest.mark.parametrize("content", ["", "a,b\n"])
def test_unusable_files_are_rejected(content):
    with pytest.raises(ValueError):
        load_table(io.StringIO(content))


@pytest.mark.parametrize("value", ["+-5", "e5", "1,00", "(-5)", "1.2.3"])
def test_odd_strings_stay_text(value):
    t = load_table(io.StringIO(f'v\n"{value}"\n'))
    assert t.columns["v"].kind == "text" and t.df["v"][0] == value


@pytest.mark.parametrize("content", ["a,b\n1,2,3\n", "a,a\n1,2\n", "a,a \n1,2\n"])
def test_files_that_would_be_misread_are_rejected(content):
    with pytest.raises(ValueError):
        load_table(io.StringIO(content))


def test_trailing_delimiters_do_not_shift_columns():
    t = load_table(io.StringIO("a,b\n1,2,\n3,4,\n"))
    assert t.df.to_dict("list") == {"a": [1.0, 3.0], "b": [2.0, 4.0]}


def test_linking_finds_columns_and_values(table):
    links = link("What was the 2024 revenue of Acme?", table)
    assert links.columns[0] == "revenue_2024"
    assert ("company", "Acme") in links.values


def test_year_guard(table):
    assert missing_years("What was Acme revenue in 2021?", table) == ["2021"]
    assert missing_years("What was Acme revenue in 2024?", table) == []
    assert missing_years("Which companies earned more than 2000?", table) == []
    assert missing_years("Which companies earned $1999?", table) == []


def test_year_guard_ignores_tables_without_years():
    t = load_table(io.StringIO("item,price\nx,1\n"))
    assert missing_years("price in 2022", t) == []
