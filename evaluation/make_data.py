"""Generate the synthetic benchmark tables (seeded, so everyone gets the same files).

All companies and people are fictional. Synthetic data gives exact ground truth
and means a language model cannot answer from memorised facts.

    python -m evaluation.make_data
"""

import csv
import random
from datetime import date, timedelta
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "samples"

COMPANY_HEADER = ["company", "sector", "headquarters", "revenue_2023_musd",
                  "revenue_2024_musd", "net_income_2024_musd", "employees"]
# Empty cells are intentional: real data has gaps.
COMPANIES = [
    ["Aster Labs", "Technology", "Austin", 840, 1032, 121, 3200],
    ["Bluepeak Energy", "Energy", "Denver", 4210, 3987, 402, 8900],
    ["Cobalt Systems", "Technology", "Seattle", 2150, 2467, 389, 7400],
    ["Dunmore Foods", "Consumer", "Chicago", 3120, 3274, 188, 15200],
    ["Everline Health", "Health", "Boston", 1875, 2090, 143, 6100],
    ["Fernwood Retail", "Consumer", "Portland", 2980, 2845, -64, 21800],
    ["Granite Logistics", "Industrial", "Dallas", 1640, 1712, 97, 5600],
    ["Helio Robotics", "Technology", "Austin", 312, 498, -41, 1150],
    ["Ivory Bank", "Finance", "New York", 5230, 5611, 1204, 12400],
    ["Juniper Software", "Technology", "Raleigh", 1480, 1599, 312, 4300],
    ["Kestrel Motors", "Consumer", "Detroit", 6120, 6388, 255, ""],
    ["Lumen Media", "Media", "Los Angeles", "", 720, 38, 1900],
    ["Marlow Pharma", "Health", "San Diego", 2410, 2298, "", 5300],
    ["Northwind Cloud", "Technology", "Austin", 2760, 3541, 467, 8100],
]

PRODUCTS = [  # product, category, unit price, popularity weight
    ("Laptop", "Electronics", 949.0, 10), ("Monitor", "Electronics", 229.5, 14),
    ("Headphones", "Electronics", 79.99, 22), ("Desk", "Furniture", 315.0, 9),
    ("Office Chair", "Furniture", 189.0, 16), ("Notebook Pack", "Supplies", 12.5, 18),
    ("Printer Paper", "Supplies", 8.75, 11),
]
REGIONS = ["North", "South", "East", "West"]
REGION_WEIGHTS = [38, 27, 22, 13]

NAMED_STUDENTS = [
    ["Priya Raman", "Computer Science", "Senior", 3.82, 104, "Yes"],
    ["Marcus Lee", "Mathematics", "Junior", 3.41, 77, "No"],
    ["Elena Petrova", "Biology", "Sophomore", 3.67, 48, "Yes"],
    ["Jamal Carter", "Economics", "Senior", 3.12, 98, "No"],
    ["Noor Haddad", "Mathematics", "Senior", 4.00, 112, "Yes"],
]
FIRST = ["Ava", "Ben", "Carmen", "Diego", "Emi", "Farid", "Grace", "Hugo", "Isla", "Jonah",
         "Kira", "Liam", "Mina", "Nico", "Omar", "Pia", "Quinn", "Rosa", "Sami", "Tessa"]
LAST = ["Alvarez", "Brooks", "Chen", "Dubois", "Evans", "Fischer", "Gupta", "Haines", "Ito", "Jensen"]
MAJORS = ["Computer Science", "Biology", "Mathematics", "Economics", "Psychology"]
MAJOR_WEIGHTS = [44, 18, 12, 16, 10]
YEARS = [("Freshman", 0, 29), ("Sophomore", 30, 59), ("Junior", 60, 89), ("Senior", 90, 118)]


def company_rows():
    def fmt(v):  # thousands separators exercise the loader's cleaning step
        return f"{v:,}" if isinstance(v, int) else v

    return [row[:3] + [fmt(v) for v in row[3:]] for row in COMPANIES]


def sales_rows(n: int = 150, seed: int = 7):
    """The first k rows are identical for every n >= k, which allows size experiments."""
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        product, category, price, _ = rng.choices(PRODUCTS, weights=[p[3] for p in PRODUCTS])[0]
        region = rng.choices(REGIONS, weights=REGION_WEIGHTS)[0]
        day = date(2023, 1, 1) + timedelta(days=rng.randrange(731))
        units = rng.randint(1, 12)
        if i % 47 == 30:
            units = ""
        rows.append([1001 + i, day.isoformat(), region, product, category, units, f"{price:.2f}"])
    return rows


def student_rows(n: int = 60, seed: int = 11):
    rng = random.Random(seed)
    pool = [f"{f} {l}" for f in FIRST for l in LAST]
    rng.shuffle(pool)
    people = [list(row) for row in NAMED_STUDENTS]
    for i in range(n - len(people)):
        year, low, high = rng.choice(YEARS)
        gpa = round(min(3.97, max(2.0, rng.gauss(3.2, 0.42))), 2)
        major = rng.choices(MAJORS, weights=MAJOR_WEIGHTS)[0]
        credits = rng.randint(low, high)
        scholarship = "Yes" if rng.random() < 0.32 else "No"
        people.append([pool[i], major, year, "" if i % 23 == 9 else gpa, credits, scholarship])
    return [[f"S{i + 1:03d}"] + row for i, row in enumerate(people)]


def write(path: Path, header: list, rows: list) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)
    return path


def generate(directory: Path = DATA_DIR, n_sales: int = 150) -> dict[str, Path]:
    directory = Path(directory)
    return {
        "companies": write(directory / "companies.csv", COMPANY_HEADER, company_rows()),
        "sales": write(directory / "sales.csv",
                       ["order_id", "order_date", "region", "product", "category", "units", "unit_price"],
                       sales_rows(n_sales)),
        "students": write(directory / "students.csv",
                          ["student_id", "name", "major", "class_year", "gpa", "credits", "scholarship"],
                          student_rows()),
    }


if __name__ == "__main__":
    for path in generate().values():
        print(path)
