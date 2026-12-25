"""Built-in solvers for the Mercury benchmark."""

import re

PROMPT = """\
Solve the following LeetCode-style problem in Python.

Problem slug: {slug}
Difficulty: {difficulty}

You must define a class `Solution` with a method `{entry_point}`.
Return ONLY the Python code block — no explanation, no markdown fences.

Problem description:
{description}

Starter code (keep the exact signature):
{starter}
"""


def extract_code(text: str) -> str:
    """Strip markdown fences if the model wraps its output."""
    text = text.strip()
    match = re.search(r"```(?:python3?|py)?\s*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return text


def format_prompt(problem: dict, test_cases=None) -> str:
    """Use the public task only. The old test_cases argument is accepted but never shown."""
    description = problem.get("pretty_content") or problem.get("question_content") or problem.get("content")
    if isinstance(description, list):
        description = description[0]
    if not description:
        raise ValueError(f"Missing problem description for {problem['slug_name']}")
    return PROMPT.format(
        slug=problem["slug_name"],
        difficulty=problem.get("difficulty", "unknown"),
        entry_point=problem["entry_point"],
        description=description,
        starter=problem.get("prompt") or problem.get("code_prompt") or problem["entry_point"],
    )
