import io

import pytest

from tablemind import load_table
from evaluation.make_data import generate

CSV = """company,sector,revenue_2023,revenue_2024,margin
Acme,Tech,"$1,000","$1,500",10%
Bolt,Tech,"$2,000","$2,200",25%
Cask,Food,$500,$500,5%
Dyno,Food,,$900,N/A
"""


@pytest.fixture
def table():
    return load_table(io.StringIO(CSV))


@pytest.fixture(scope="session")
def sample_paths(tmp_path_factory):
    return generate(tmp_path_factory.mktemp("data"))


class ScriptedPlanner:
    """Returns the given plans one after another and records the feedback it received."""

    def __init__(self, *plans):
        self.plans, self.feedback = list(plans), []

    def plan(self, question, table, links, feedback=""):
        self.feedback.append(feedback)
        return self.plans.pop(0)


class ScriptedClient:
    def __init__(self, *replies):
        self.replies, self.prompts = list(replies), []

    def complete(self, system, user):
        self.prompts.append((system, user))
        return self.replies.pop(0)
