"""
Hugging Face Inference API solution generator for the Mercury benchmark.

Requires an HF_TOKEN environment variable (or .env file).
Optionally set HF_MODEL (default: Qwen/Qwen2.5-Coder-32B-Instruct).

    from mercury_eval.solvers.huggingface import solve_with_huggingface
    results = evaluate(solution_fn=solve_with_huggingface, limit=10)
"""

import os
import time

from huggingface_hub import InferenceClient

from mercury_eval.solvers import extract_code, format_prompt

_client = None
DEFAULT_MODEL = "Qwen/Qwen2.5-Coder-32B-Instruct"
_MAX_RETRIES = 5


def _get_client() -> InferenceClient:
    global _client
    if _client is None:
        _client = InferenceClient(token=os.environ["HF_TOKEN"])
    return _client


def solve_with_huggingface(
    problem: dict, model: str = DEFAULT_MODEL, *, temperature: float | None = 0.2
) -> str:
    """
    Given a Mercury problem dict, ask a Hugging Face model to produce a Solution class.
    Returns the raw Python code string.
    """
    client = _get_client()
    prompt = format_prompt(problem)

    for attempt in range(_MAX_RETRIES):
        try:
            response = client.chat_completion(
                model=model,
                messages=[
                    {
                        "role": "system",
                        "content": "You are an expert competitive programmer. Return only Python code, no explanation.",
                    },
                    {"role": "user", "content": prompt},
                ],
                max_tokens=2048,
                **({"temperature": temperature} if temperature is not None else {}),
            )
            return extract_code(response.choices[0].message.content)
        except Exception as e:
            if attempt == _MAX_RETRIES - 1:
                raise
            wait = 2**attempt
            print(f"\n  [huggingface] {type(e).__name__}, retrying in {wait}s...")
            time.sleep(wait)
