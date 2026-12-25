"""
OpenAI solution generator for the Mercury benchmark.

Requires an OPENAI_API_KEY environment variable (or .env file).
Optionally set OPENAI_MODEL (default: gpt-4.1).

    from mercury_eval.solvers.openai import solve_with_openai
    results = evaluate(solution_fn=solve_with_openai, limit=10)
"""

import os
import time

import openai

from mercury_eval.solvers import extract_code, format_prompt

_client = None
DEFAULT_MODEL = "gpt-4.1"
_MAX_RETRIES = 5


def _get_client() -> openai.OpenAI:
    global _client
    if _client is None:
        _client = openai.OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    return _client


def solve_with_openai(problem: dict, model: str = DEFAULT_MODEL, *, temperature: float | None = 0.2) -> str:
    """
    Given a Mercury problem dict, ask OpenAI to produce a Solution class.
    Returns the raw Python code string.
    """
    client = _get_client()
    prompt = format_prompt(problem)

    for attempt in range(_MAX_RETRIES):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {
                        "role": "system",
                        "content": "You are an expert competitive programmer. Return only Python code, no explanation.",
                    },
                    {"role": "user", "content": prompt},
                ],
                **({"temperature": temperature} if temperature is not None else {}),
            )
            return extract_code(response.choices[0].message.content)
        except (openai.RateLimitError, openai.APIStatusError) as e:
            if e.status_code not in (408, 409, 429) and e.status_code < 500:
                raise
            if attempt == _MAX_RETRIES - 1:
                raise
            wait = 2**attempt
            print(f"\n  [openai] {type(e).__name__}, retrying in {wait}s...")
            time.sleep(wait)
