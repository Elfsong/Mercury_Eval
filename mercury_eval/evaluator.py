"""
Mercury benchmark evaluation pipeline.

Metrics
-------
Pass@1  -- fraction of problems where the solution passes all test cases.
Beyond@1 -- efficiency score in [0, 1]:
             (max_ref_runtime - solution_runtime) / (max_ref_runtime - min_ref_runtime)
           Measures how far above the worst reference solution the submission is.
           1.0 = matches the fastest reference; 0.0 = at or slower than the slowest.
"""

import json
import statistics
from pathlib import Path
from typing import Callable

from datasets import load_dataset
from tqdm import tqdm

from mercury_eval.sandbox import Sandbox


# ---------------------------------------------------------------------------
# Beyond@1 helper
# ---------------------------------------------------------------------------
def beyond_score(solution_ms: float, ref_runtimes_ms: list[float]) -> float:
    """
    Normalised efficiency score for a single problem.
    Returns a value in [0.0, 1.0].
    """
    if not ref_runtimes_ms:
        return 0.0
    lo = min(ref_runtimes_ms)
    hi = max(ref_runtimes_ms)
    if hi == lo:
        return 1.0 if solution_ms <= lo else 0.0
    score = (hi - solution_ms) / (hi - lo)
    return max(0.0, min(1.0, score))


# ---------------------------------------------------------------------------
# Phase 1: pre-collect all reference runtimes locally
# ---------------------------------------------------------------------------
def collect_ref_runtimes(
    dataset,
    sandbox: Sandbox,
    cache_path: Path | str | None = "ref_runtimes_cache.json",
) -> dict[str, list[float]]:
    """
    Run every reference solution for every problem and record median runtimes.

    Parameters
    ----------
    dataset     : Mercury HuggingFace dataset split.
    sandbox     : Sandbox instance used for execution.
    cache_path  : Path to cache file. Set to None to disable caching.

    Returns
    -------
    dict mapping slug_name -> [median_runtime_ms, ...].
    """
    if cache_path is not None:
        cache_path = Path(cache_path)
        if cache_path.exists():
            print(f"Loading ref runtimes from cache ({cache_path})")
            return json.loads(cache_path.read_text())

    ref_runtimes: dict[str, list[float]] = {}

    bar = tqdm(dataset, desc="Collecting ref runtimes", unit="problem")
    for problem in bar:
        slug = problem["slug_name"]
        test_cases = json.loads(problem["test_cases"])
        runtimes = []

        for ref in problem["solutions"]:
            out = sandbox.run(
                solution_code=ref["solution"],
                test_cases=test_cases,
                entry_point=problem["entry_point"],
                convert_offline=problem["convert_offline"],
                evaluate_offline=problem["evaluate_offline"],
            )
            if out["error"]:
                continue
            case_rts = [
                r["runtime_ms"]
                for r in out["results"]
                if r["passed"] and r["runtime_ms"] is not None
            ]
            if len(case_rts) == len(out["results"]) and case_rts:
                runtimes.append(statistics.median(case_rts))

        ref_runtimes[slug] = runtimes
        bar.set_postfix(slug=slug, n_refs=len(runtimes))

    if cache_path is not None:
        cache_path.write_text(json.dumps(ref_runtimes, indent=2))
        print(f"Ref runtimes cached to {cache_path}")

    return ref_runtimes


# ---------------------------------------------------------------------------
# Phase 2: evaluate candidate solutions
# ---------------------------------------------------------------------------
def evaluate(
    split: str = "eval",
    limit: int | None = None,
    solution_fn: Callable[[dict], str] | None = None,
    verbose: bool = False,
    timeout: int = 30,
    ref_cache_path: str | Path | None = "ref_runtimes_cache.json",
    checkpoint_path: str | Path | None = "results_checkpoint.json",
) -> dict:
    """
    Run the Mercury benchmark evaluation.

    Parameters
    ----------
    split           : Dataset split — "train" or "eval".
    limit           : Max number of problems to evaluate.
    solution_fn     : callable(problem_dict) -> solution_code_str.
                      If None, uses the first reference solution per problem.
    verbose         : Print per-problem results.
    timeout         : Subprocess timeout in seconds per solution.
    ref_cache_path  : Path to cache reference runtimes. None to disable.
    checkpoint_path : Path to save progress checkpoints. None to disable.

    Returns
    -------
    dict with keys:
        pass_at_1   : float — fraction of problems passing all test cases
        beyond_at_1 : float — mean efficiency score over passing problems
        n_problems  : int
        n_passed    : int
        details     : list of per-problem result dicts
    """
    dataset = load_dataset("Elfsong/Mercury", split=split)
    if limit:
        dataset = dataset.select(range(min(limit, len(dataset))))

    sb = Sandbox(timeout=timeout)

    # ---- Phase 1: collect reference runtimes on this machine ----
    ref_runtimes = collect_ref_runtimes(dataset, sb, cache_path=ref_cache_path)

    # ---- Phase 2: run candidate solutions ----
    cp = Path(checkpoint_path) if checkpoint_path else None
    details: list[dict] = []
    if cp and cp.exists():
        details = json.loads(cp.read_text())
        print(f"Resuming from checkpoint: {len(details)} problems already done")
    done_slugs = {d["slug"] for d in details}

    passed_count = sum(1 for d in details if d.get("passed"))
    beyond_scores = [d["beyond"] for d in details if d.get("passed") and d.get("beyond", 0) > 0]

    bar = tqdm(dataset, desc=f"Evaluating ({split})", unit="problem")
    for problem in bar:
        slug = problem["slug_name"]
        if slug in done_slugs:
            continue

        test_cases = json.loads(problem["test_cases"])

        if solution_fn is not None:
            candidate_code = solution_fn(problem)
        else:
            candidate_code = problem["solutions"][0]["solution"]

        out = sb.run(
            solution_code=candidate_code,
            test_cases=test_cases,
            entry_point=problem["entry_point"],
            convert_offline=problem["convert_offline"],
            evaluate_offline=problem["evaluate_offline"],
        )

        if out["error"]:
            detail = {
                "slug": slug,
                "passed": False,
                "runtime_ms": None,
                "beyond": 0.0,
                "error": out["error"][:200],
            }
            details.append(detail)
            if verbose:
                print(f"  FAIL [{slug}] {detail['error']}")
            continue

        all_passed = all(r["passed"] for r in out["results"])
        valid = [
            r for r in out["results"]
            if r["passed"] and r["runtime_ms"] is not None
        ]
        candidate_rt = statistics.median([r["runtime_ms"] for r in valid]) if valid else None
        ci95_lo = statistics.median([r["ci95_lo"] for r in valid]) if valid else None
        ci95_hi = statistics.median([r["ci95_hi"] for r in valid]) if valid else None

        b_score = 0.0
        if all_passed and candidate_rt is not None:
            passed_count += 1
            ref_rts = ref_runtimes.get(slug, [])
            if ref_rts:
                b_score = beyond_score(candidate_rt, ref_rts)
            beyond_scores.append(b_score)

        detail = {
            "slug": slug,
            "difficulty": problem["difficulty"],
            "passed": all_passed,
            "runtime_ms": candidate_rt,
            "ci95_lo": ci95_lo,
            "ci95_hi": ci95_hi,
            "beyond": b_score,
            "n_cases": len(out["results"]),
            "n_passed_cases": sum(r["passed"] for r in out["results"]),
        }
        details.append(detail)
        if cp:
            cp.write_text(json.dumps(details))

        if verbose:
            status = "PASS" if all_passed else "FAIL"
            if candidate_rt is not None:
                rt_str = f"{candidate_rt:.3f}ms [{ci95_lo:.3f}, {ci95_hi:.3f}]"
            else:
                rt_str = "n/a"
            print(f"  {status} [{slug}]  rt={rt_str}  beyond={b_score:.3f}")

        bar.set_postfix(
            pass_rate=f"{passed_count}/{len(details)}",
            beyond=f"{statistics.mean(beyond_scores):.3f}" if beyond_scores else "n/a",
        )

    if cp:
        cp.unlink(missing_ok=True)

    n = len(details)
    return {
        "pass_at_1": passed_count / n if n else 0.0,
        "beyond_at_1": statistics.mean(beyond_scores) if beyond_scores else 0.0,
        "n_problems": n,
        "n_passed": passed_count,
        "details": details,
    }
