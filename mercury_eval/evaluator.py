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
from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.progress import Progress, BarColumn, TextColumn, MofNCompleteColumn, TimeElapsedColumn, TimeRemainingColumn
from rich.table import Table
from rich.text import Text

from mercury_eval.sandbox import Sandbox

console = Console()

# Difficulty label styles
_DIFF_STYLE = {"easy": "green", "medium": "yellow", "hard": "red"}


# ---------------------------------------------------------------------------
# Beyond@1 helper
# ---------------------------------------------------------------------------
def beyond_score(solution_ms: float, ref_runtimes_ms: list[float]) -> float:
    if not ref_runtimes_ms:
        return 0.0
    lo = min(ref_runtimes_ms)
    hi = max(ref_runtimes_ms)
    if hi == lo:
        return 1.0 if solution_ms <= lo else 0.0
    score = (hi - solution_ms) / (hi - lo)
    return max(0.0, min(1.0, score))


def percentile_rank(solution_rt: float, ref_rts: list[float]) -> int:
    """What % of reference solutions are slower (higher rt) than this one."""
    if not ref_rts:
        return 0
    slower = sum(1 for r in ref_rts if r > solution_rt)
    equal = sum(1 for r in ref_rts if r == solution_rt)
    return int(100 * (slower + 0.5 * equal) / len(ref_rts))


def _pctl_style(p: int) -> str:
    if p >= 90:
        return "bold green"
    if p >= 70:
        return "green"
    if p >= 50:
        return "yellow"
    if p >= 30:
        return "red"
    return "bold red"


def _beyond_style(b: float) -> str:
    if b >= 0.9:
        return "bold green"
    if b >= 0.7:
        return "green"
    if b >= 0.5:
        return "yellow"
    if b >= 0.3:
        return "red"
    return "bold red"


def _rt_str(rt_ms: float | None) -> str:
    if rt_ms is None:
        return "-"
    if rt_ms < 0.01:
        return f"{rt_ms * 1000:.1f}µs"
    if rt_ms < 1:
        return f"{rt_ms:.3f}ms"
    return f"{rt_ms:.2f}ms"


def _make_results_table(details: list[dict]) -> Table:
    table = Table(show_header=True, header_style="bold cyan", padding=(0, 1), expand=True)
    table.add_column("#", style="dim", width=3, justify="right")
    table.add_column("Problem", ratio=1, no_wrap=True, overflow="ellipsis")
    table.add_column("Diff", width=4, justify="center")
    table.add_column("STATUS", width=6, justify="center")
    table.add_column("CPU Time", width=8, justify="right")
    table.add_column("CI 95%", width=20, justify="center", no_wrap=True)
    table.add_column("Pctl", width=4, justify="right")
    table.add_column("B@1", width=5, justify="right")

    for i, d in enumerate(details, 1):
        diff = d.get("difficulty", "?").lower()
        diff_short = {"easy": "E", "medium": "M", "hard": "H"}.get(diff, "?")
        diff_text = Text(diff_short, style=_DIFF_STYLE.get(diff, ""))

        if d["passed"]:
            status = Text(" OK ", style="bold green")
        elif d.get("error", "").startswith("Timed out"):
            status = Text(" TLE", style="bold yellow")
        else:
            status = Text("FAIL", style="bold red")

        rt = _rt_str(d.get("runtime_ms"))

        ci_lo = d.get("ci95_lo")
        ci_hi = d.get("ci95_hi")
        if ci_lo is not None and ci_hi is not None:
            ci = Text(f"[{_rt_str(ci_lo)}, {_rt_str(ci_hi)}]", no_wrap=True, style="dim")
        else:
            ci = Text("-", style="dim")

        pctl = d.get("percentile")
        if pctl is not None:
            pctl_text = Text(f"P{pctl}", style=_pctl_style(pctl))
        else:
            pctl_text = Text("-", style="dim")

        beyond = d.get("beyond", 0.0)
        if d["passed"] and d.get("runtime_ms") is not None:
            beyond_text = Text(f"{beyond:.3f}", style=_beyond_style(beyond))
        else:
            beyond_text = Text("-", style="dim")

        table.add_row(str(i), d["slug"], diff_text, status, rt, ci, pctl_text, beyond_text)

    return table


def _make_summary_panel(
    model_name: str,
    split: str,
    n_done: int,
    n_total: int,
    passed_count: int,
    beyond_scores: list[float],
) -> Panel:
    pass_rate = passed_count / n_done if n_done else 0.0
    beyond_avg = statistics.mean(beyond_scores) if beyond_scores else 0.0

    parts = [
        f"[bold]{model_name}[/]",
        f"  Split: [cyan]{split}[/]",
        f"  Progress: [cyan]{n_done}[/]/{n_total}",
        f"  Pass@1: [{'green' if pass_rate >= 0.8 else 'yellow' if pass_rate >= 0.5 else 'red'}]{pass_rate:.3f}[/]",
        f"  Beyond@1: [{'green' if beyond_avg >= 0.7 else 'yellow' if beyond_avg >= 0.4 else 'red'}]{beyond_avg:.3f}[/]",
    ]
    return Panel(
        "  ".join(parts),
        title="[bold]Mercury Eval[/]",
        border_style="blue",
    )


def _build_display(
    model_name: str,
    split: str,
    n_total: int,
    details: list[dict],
    passed_count: int,
    beyond_scores: list[float],
    progress: Progress,
) -> Table:
    """Compose the full live display: summary panel + results table + progress."""
    layout = Table.grid(expand=True)
    layout.add_row(
        _make_summary_panel(model_name, split, len(details), n_total, passed_count, beyond_scores)
    )
    if details:
        layout.add_row(_make_results_table(details))
    layout.add_row(Panel(progress, border_style="dim"))
    return layout


# ---------------------------------------------------------------------------
# Phase 1: pre-collect all reference runtimes locally
# ---------------------------------------------------------------------------
def collect_ref_runtimes(
    dataset,
    sandbox: Sandbox,
    cache_path: Path | str | None = "ref_runtimes_cache.json",
) -> dict[str, list[float]]:
    if cache_path is not None:
        cache_path = Path(cache_path)
        if cache_path.exists():
            console.print(f"[dim]Loading ref runtimes from cache ({cache_path})[/]")
            return json.loads(cache_path.read_text())

    ref_runtimes: dict[str, list[float]] = {}

    n_problems = len(dataset)
    n_solutions = sum(len(p["solutions"]) for p in dataset)
    console.print(Panel(
        f"[bold yellow]This will be slow![/] Running [bold]{n_solutions}[/] reference solutions "
        f"across [bold]{n_problems}[/] problems, each with 128 timed iterations.\n"
        f"Results are cached to [cyan]{cache_path}[/] — subsequent runs skip this step.\n"
        f"Use [bold]--recollect[/] to force a re-run.",
        title="[bold yellow]Collecting Reference Runtimes[/]",
        border_style="yellow",
    ))

    progress = Progress(
        TextColumn("[bold blue]Collecting ref runtimes"),
        BarColumn(bar_width=40),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        TextColumn("ETA"),
        TimeRemainingColumn(),
        console=console,
    )
    with progress:
        task = progress.add_task("refs", total=n_solutions)
        for problem in dataset:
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
                    progress.update(task, advance=1)
                    continue
                case_rts = [
                    r["runtime_ms"]
                    for r in out["results"]
                    if r["passed"] and r["runtime_ms"] is not None
                ]
                if len(case_rts) == len(out["results"]) and case_rts:
                    runtimes.append(statistics.median(case_rts))
                progress.update(task, advance=1)

            ref_runtimes[slug] = runtimes
            progress.update(task, description=f"[bold blue]{slug}")

    if cache_path is not None:
        cache_path.write_text(json.dumps(ref_runtimes, indent=2))
        console.print(f"[dim]Ref runtimes cached to {cache_path}[/]")

    return ref_runtimes


# ---------------------------------------------------------------------------
# Phase 2: evaluate candidate solutions
# ---------------------------------------------------------------------------
def evaluate(
    split: str = "eval",
    limit: int | None = None,
    solution_fn: Callable[[dict], str] | None = None,
    timeout: int = 30,
    ref_cache_path: str | Path | None = "ref_runtimes_cache.json",
    checkpoint_path: str | Path | None = "results_checkpoint.json",
    model_name: str = "reference",
) -> dict:
    dataset = load_dataset("Elfsong/Mercury", split=split)
    if limit:
        dataset = dataset.select(range(min(limit, len(dataset))))

    n_total = len(dataset)
    sb = Sandbox(timeout=timeout)

    # ---- Phase 1: collect reference runtimes on this machine ----
    ref_runtimes = collect_ref_runtimes(dataset, sb, cache_path=ref_cache_path)

    # ---- Phase 2: run candidate solutions ----
    cp = Path(checkpoint_path) if checkpoint_path else None
    details: list[dict] = []
    if cp and cp.exists():
        details = json.loads(cp.read_text())
        console.print(f"[dim]Resuming from checkpoint: {len(details)} problems already done[/]")
    done_slugs = {d["slug"] for d in details}

    passed_count = sum(1 for d in details if d.get("passed"))
    beyond_scores = [d["beyond"] for d in details if d.get("passed") and d.get("beyond", 0) > 0]

    progress = Progress(
        TextColumn("[bold blue]Evaluating"),
        BarColumn(bar_width=40),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        TextColumn("ETA"),
        TimeRemainingColumn(),
    )
    eval_task = progress.add_task("eval", total=n_total)

    with Live(_build_display(model_name, split, n_total, details, passed_count, beyond_scores, progress),
              console=console, refresh_per_second=4) as live:
        for problem in dataset:
            slug = problem["slug_name"]
            if slug in done_slugs:
                progress.update(eval_task, advance=1)
                live.update(_build_display(model_name, split, n_total, details, passed_count, beyond_scores, progress))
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
                    "difficulty": problem.get("difficulty", "?"),
                    "passed": False,
                    "runtime_ms": None,
                    "ci95_lo": None,
                    "ci95_hi": None,
                    "beyond": 0.0,
                    "percentile": None,
                    "error": out["error"][:200],
                }
                details.append(detail)
                progress.update(eval_task, advance=1)
                live.update(_build_display(model_name, split, n_total, details, passed_count, beyond_scores, progress))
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
            pctl = None
            ref_rts = ref_runtimes.get(slug, [])
            if all_passed and candidate_rt is not None:
                passed_count += 1
                if ref_rts:
                    b_score = beyond_score(candidate_rt, ref_rts)
                    pctl = percentile_rank(candidate_rt, ref_rts)
                beyond_scores.append(b_score)

            detail = {
                "slug": slug,
                "difficulty": problem.get("difficulty", "?"),
                "passed": all_passed,
                "runtime_ms": candidate_rt,
                "ci95_lo": ci95_lo,
                "ci95_hi": ci95_hi,
                "beyond": b_score,
                "percentile": pctl,
                "n_cases": len(out["results"]),
                "n_passed_cases": sum(r["passed"] for r in out["results"]),
            }
            details.append(detail)
            if cp:
                cp.write_text(json.dumps(details))

            progress.update(eval_task, advance=1)
            live.update(_build_display(model_name, split, n_total, details, passed_count, beyond_scores, progress))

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
