"""Built-in solvers for the Mercury benchmark."""

import re


PROMPT = """\
Solve the following LeetCode-style problem in Python.

Problem slug: {slug}
Difficulty: {difficulty}

You must define a class `Solution` with a method `{entry_point}`.
Return ONLY the Python code block — no explanation, no markdown fences.

Problem description (inferred from slug): {slug}

Example test inputs/outputs (first case):
{example}
"""


def extract_code(text: str) -> str:
    """Strip markdown fences if the model wraps its output."""
    text = text.strip()
    match = re.search(r"```(?:python)?\n(.*?)```", text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return text


def make_example(test_cases: list[dict]) -> str:
    if not test_cases:
        return "N/A"
    tc = test_cases[0]
    return f"Input: {tc['input']}\nExpected: {tc['expected']}"


def format_prompt(problem: dict, test_cases: list[dict]) -> str:
    return PROMPT.format(
        slug=problem["slug_name"],
        difficulty=problem.get("difficulty", "unknown"),
        entry_point=problem["entry_point"],
        example=make_example(test_cases),
    )
