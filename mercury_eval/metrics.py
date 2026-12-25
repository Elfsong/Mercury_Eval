"""Mercury's range-normalized Beyond. Use the same runtime unit for both inputs."""

import math
from collections import defaultdict
from statistics import fmean


def beyond_score(solution_ms, ref_runtimes_ms):
    if not ref_runtimes_ms or any(not math.isfinite(r) or r < 0 for r in ref_runtimes_ms):
        raise ValueError("A valid reference runtime distribution is required")
    if solution_ms is None or solution_ms == math.inf:
        return 0.0
    if not math.isfinite(solution_ms) or solution_ms < 0:
        raise ValueError("Invalid candidate runtime")
    lo, hi = min(ref_runtimes_ms), max(ref_runtimes_ms)
    if lo == hi:
        return float(solution_ms <= lo)
    return (hi - min(max(solution_ms, lo), hi)) / (hi - lo)


def summarize(details, slugs, samples_per_task):
    """Each of the N*K slots contributes exactly once, including every failure and zero."""
    if samples_per_task < 1 or not slugs or len(set(slugs)) != len(slugs):
        raise ValueError("Expected unique problems and positive sample count")
    remaining = {(slug, i) for slug in slugs for i in range(samples_per_task)}
    strata = defaultdict(list)
    for row in details:
        slot = (row["slug"], row["sample_index"])
        if slot not in remaining:
            raise ValueError(f"Unexpected or duplicate sample {slot}")
        remaining.remove(slot)
        if type(row["passed"]) is not bool or not 0 <= row["beyond"] <= int(row["passed"]):
            raise ValueError(f"Invalid pass or Beyond score for {slot}")
        strata[str(row.get("difficulty") or "unknown").lower()].append(row)
    if remaining:
        raise ValueError(f"Missing {len(remaining)} sample(s); refusing to shrink the denominator")

    def scores(rows):
        passed = sum(r["passed"] for r in rows)
        beyond = fmean(r["beyond"] for r in rows)
        return {
            "n_samples": len(rows),
            "n_passed": passed,
            "pass_sample": passed / len(rows),
            "beyond": beyond,
            "gap": passed / len(rows) - beyond,
        }

    result = scores(details)
    groups = {label: scores(rows) for label, rows in strata.items()}
    macro = None
    if set(groups) == {"easy", "medium", "hard"}:
        macro = {k: fmean(group[k] for group in groups.values()) for k in ("pass_sample", "beyond", "gap")}
    return {
        **result,
        "n_problems": len(slugs),
        "samples_per_task": samples_per_task,
        "pass_at_1": result["pass_sample"] if samples_per_task == 1 else None,
        "beyond_at_1": result["beyond"] if samples_per_task == 1 else None,
        "by_difficulty": groups,
        "macro": macro,
        "details": details,
    }
