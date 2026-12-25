"""CLI entry point: python -m mercury_eval"""

import argparse
import math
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
    parser.add_argument(
        "--samples", type=int, default=1, help="Separate generations per problem (5 for thesis Beyond)"
    )
    parser.add_argument("--revision", help="Mercury dataset commit")
    parser.add_argument("--temperature", type=float, default=0.2, help="Solver temperature (default: 0.2)")
    parser.add_argument(
        "--provider-temperature", action="store_true", help="Omit temperature for models with a fixed setting"
    )
    parser.add_argument("--ref-cache", type=Path, help="Versioned reference runtime cache")
    parser.add_argument("--checkpoint", type=Path, help="Per-sample JSONL recovery journal")
    parser.add_argument("--timeout", type=int, default=60, help="Subprocess timeout in seconds (default: 60)")
    parser.add_argument(
        "--recollect",
        action="store_true",
        help="Ignore cache and re-run reference solutions",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="New JSON file for results (default: results_<model>_<split>_k<K>_v2.json)",
    )
    args = parser.parse_args()

    # Optional .env loading
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass

    if args.samples < 1 or args.timeout < 1 or (args.limit is not None and args.limit < 1):
        parser.error("samples, timeout and limit must be positive")
    if not math.isfinite(args.temperature) or args.temperature < 0:
        parser.error("temperature must be finite and nonnegative")
    temperature = None if args.provider_temperature or args.model is None else args.temperature

    solution_fn = None
    model_name = "reference"

    if args.model is not None:
        model_name = args.model
        backend = _detect_backend(model_name)

        if backend == "gemini":
            from mercury_eval.solvers.gemini import solve_with_gemini

            solution_fn = partial(solve_with_gemini, model=model_name, temperature=temperature)
        elif backend == "openai":
            from mercury_eval.solvers.openai import solve_with_openai

            solution_fn = partial(solve_with_openai, model=model_name, temperature=temperature)
        elif backend == "huggingface":
            from mercury_eval.solvers.huggingface import solve_with_huggingface

            solution_fn = partial(solve_with_huggingface, model=model_name, temperature=temperature)

    safe_name = _sanitize_filename(model_name)
    scope = args.split if args.limit is None else f"{args.split}_{args.limit}"
    output_path = Path(args.output or f"results_{safe_name}_{scope}_k{args.samples}_v2.json")
    checkpoint_path = args.checkpoint or output_path.with_suffix(".checkpoint.jsonl")
    if output_path.exists():
        parser.error(f"{output_path} exists; choose a new --output")

    from mercury_eval import evaluate

    results = evaluate(
        split=args.split,
        limit=args.limit,
        solution_fn=solution_fn,
        timeout=args.timeout,
        checkpoint_path=checkpoint_path,
        ref_cache_path=args.ref_cache or f"ref_runtimes_cache_v2_{scope}.json",
        recollect=args.recollect,
        model_name=model_name,
        samples_per_task=args.samples,
        revision=args.revision,
        output_path=output_path,
        temperature=temperature,
    )

    from rich.console import Console

    if results["macro"]:
        Console().print("Difficulty macro:", results["macro"])
    Console().print(f"\n[dim]Full results saved to [bold]{output_path}[/bold][/]")


if __name__ == "__main__":
    main()
