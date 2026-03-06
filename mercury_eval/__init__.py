"""
mercury-eval — Evaluate code efficiency on the Mercury benchmark.

Quick start:

    from mercury_eval import evaluate

    # Evaluate reference solutions
    results = evaluate(split="eval", limit=10)
    print(f"Pass@1: {results['pass_at_1']:.4f}")
    print(f"Beyond@1: {results['beyond_at_1']:.4f}")

    # Evaluate a custom solver
    def my_solver(problem: dict) -> str:
        return problem["solutions"][0]["solution"]  # placeholder

    results = evaluate(solution_fn=my_solver, verbose=True)
"""

from mercury_eval.evaluator import beyond_score, collect_ref_runtimes, evaluate
from mercury_eval.sandbox import Sandbox

__all__ = [
    "evaluate",
    "beyond_score",
    "collect_ref_runtimes",
    "Sandbox",
]
