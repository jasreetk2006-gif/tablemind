"""Command line: python -m tablemind data.csv "question" [--planner rules|llm]"""

import argparse
import json
import sys

from . import TableMind, load_table
from .errors import LLMError
from .llm import LLMClient
from .planner_llm import LLMPlanner
from .planner_rules import RuleBasedPlanner


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="tablemind", description=__doc__)
    parser.add_argument("csv")
    parser.add_argument("question")
    parser.add_argument("--planner", choices=["rules", "llm"], default="rules")
    parser.add_argument("--show-plan", action="store_true")
    args = parser.parse_args(argv)
    try:
        table = load_table(args.csv)
        planner = RuleBasedPlanner() if args.planner == "rules" else LLMPlanner(LLMClient.from_env())
    except (OSError, ValueError, LLMError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    response = TableMind(planner).ask(args.question, table)
    print(f"Status: {response.status}\nAnswer: {response.answer}")
    if response.explanation:
        print(f"\nHow:\n{response.explanation}")
    if response.evidence is not None:
        print(f"\nEvidence:\n{response.evidence.head(20).to_string(index=False)}")
    for warning in response.warnings:
        print(f"Warning: {warning}")
    if args.planner == "rules" and response.status == "answered":
        print("Note: the offline planner can ignore parts of a question. Check the plan (--show-plan).")
    if args.show_plan and response.plan:
        print(json.dumps(response.plan, indent=2))
    return 0 if response.status != "error" else 1


if __name__ == "__main__":
    sys.exit(main())
