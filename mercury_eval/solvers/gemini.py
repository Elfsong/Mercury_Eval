"""
Gemini solution generator for the Mercury benchmark.

Requires a GEMINI_API_KEY environment variable (or .env file).

    from mercury_eval.solvers.gemini import solve_with_gemini
    results = evaluate(solution_fn=solve_with_gemini, limit=10)
"""

import os
import time

from google import genai
from google.genai import errors as genai_errors

from mercury_eval.solvers import extract_code, format_prompt

_client = None
DEFAULT_MODEL = "gemini-3.1-pro-preview"

_RETRYABLE = (503, 429, 500)
_MAX_RETRIES = 5


def _get_client() -> genai.Client:
    global _client
    if _client is None:
        _client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    return _client


def solve_with_gemini(problem: dict, model: str = DEFAULT_MODEL, *, temperature: float | None = 0.2) -> str:
    """
    Given a Mercury problem dict, ask Gemini to produce a Solution class.
    Returns the raw Python code string.
    """
    client = _get_client()
    prompt = format_prompt(problem)

    for attempt in range(_MAX_RETRIES):
        try:
            response = client.models.generate_content(
                model=model,
                contents=prompt,
                config={"temperature": temperature} if temperature is not None else None,
            )
            return extract_code(response.text)
        except (genai_errors.ServerError, genai_errors.ClientError) as e:
            if e.code not in _RETRYABLE or attempt == _MAX_RETRIES - 1:
                raise
            wait = 2**attempt
            print(f"\n  [gemini] {e.code} error, retrying in {wait}s...")
            time.sleep(wait)
