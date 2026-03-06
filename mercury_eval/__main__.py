"""CLI entry point: python -m mercury_eval"""

import argparse
import json
import re
from functools import partial
from pathlib import Path


_OPENAI_PREFIXES = ("gpt-", "o1-", "o3-", "o4-", "chatgpt-")


def _detect_backend(model: str) -> str:
    """Auto-detect which backend to use based on model name."""
    if model.startswith("gemini"):
        return "gemini"
    if model.startswith(_OPENAI_PREFIXES):
        return "openai"
    if "/" in model:
        return "huggingface"
    raise ValueError(
        f"Cannot detect backend for model '{model}'. "
        "Use a model name like 'gemini-...', 'gpt-...', or 'org/model'."
    )


def _sanitize_filename(name: str) -> str:
    """Turn a model identifier into a safe filename component."""
    return re.sub(r"[^\w\-.]", "_", name)


def main():
    parser = argparse.ArgumentParser(
        prog="mercury-eval",
        description="Evaluate code solutions on the Mercury benchmark.",
    )
    parser.add_argument(
        "model",
        nargs="?",
        default=None,
        help="Model name (e.g. 'gemini-2.5-pro', 'gpt-4.1', 'Qwen/Qwen2.5-Coder-32B-Instruct'). "
             "Backend is auto-detected. Omit to use reference solutions.",
    )
    parser.add_argument(
        "--split",
        default="eval",
        choices=["train", "eval"],
        help="Dataset split (default: eval)",
    )
    parser.add_argument("--limit", type=int, default=None, help="Max problems to run")
    parser.add_argument("--verbose", action="store_true", help="Print per-problem details")
    parser.add_argument("--timeout", type=int, default=30, help="Subprocess timeout in seconds (default: 30)")
    parser.add_argument(
        "--recollect",
        action="store_true",
        help="Ignore cache and re-run reference solutions",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output file for results (default: results_<model_name>.json)",
    )
    args = parser.parse_args()

    # Optional .env loading
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass

    if args.recollect:
        Path("ref_runtimes_cache.json").unlink(missing_ok=True)

    solution_fn = None
    model_name = "reference"

    if args.model is not None:
        model_name = args.model
        backend = _detect_backend(model_name)

        if backend == "gemini":
            from mercury_eval.solvers.gemini import solve_with_gemini
            solution_fn = partial(solve_with_gemini, model=model_name)
        elif backend == "openai":
            from mercury_eval.solvers.openai import solve_with_openai
            solution_fn = partial(solve_with_openai, model=model_name)
        elif backend == "huggingface":
            from mercury_eval.solvers.huggingface import solve_with_huggingface
            solution_fn = partial(solve_with_huggingface, model=model_name)

    safe_name = _sanitize_filename(model_name)
    output_path = args.output or f"results_{safe_name}.json"
    checkpoint_path = f"results_{safe_name}_checkpoint.json"

    from mercury_eval import evaluate

    results = evaluate(
        split=args.split,
        limit=args.limit,
        solution_fn=solution_fn,
        verbose=args.verbose,
        timeout=args.timeout,
        checkpoint_path=checkpoint_path,
    )

    print("\n" + "=" * 50)
    print(f"  Model      : {model_name}")
    print(f"  Split      : {args.split}")
    print(f"  Problems   : {results['n_problems']}")
    print(f"  Passed     : {results['n_passed']}")
    print(f"  Pass@1     : {results['pass_at_1']:.4f}")
    print(f"  Beyond@1   : {results['beyond_at_1']:.4f}")
    print("=" * 50)

    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Full results saved to {output_path}")


if __name__ == "__main__":
    main()
