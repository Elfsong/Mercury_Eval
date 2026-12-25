"""Mercury: one timing distribution per problem, one score per generated sample."""

import hashlib
import json
import math
import platform
import statistics
import tempfile
from collections.abc import Callable
from pathlib import Path

from datasets import load_dataset
from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.table import Table
from rich.text import Text

from mercury_eval.metrics import beyond_score, summarize
from mercury_eval.sandbox import TIMING_VERSION, Sandbox

console = Console()
DEFAULT_REF_CACHE = "ref_runtimes_cache_v2.json"

# Difficulty label styles
_DIFF_STYLE = {"easy": "green", "medium": "yellow", "hard": "red"}


def percentile_rank(solution_rt: float, ref_rts: list[float]) -> int:
    """Diagnostic midrank, distinct from range-normalized Beyond."""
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
    table.add_column("Beyond", width=6, justify="right")

    for i, d in enumerate(details, 1):
        diff = str(d.get("difficulty") or "?").lower()
        diff_short = {"easy": "E", "medium": "M", "hard": "H"}.get(diff, "?")
        diff_text = Text(diff_short, style=_DIFF_STYLE.get(diff, ""))

        if d["passed"]:
            status = Text(" OK ", style="bold green")
        elif (d.get("error") or "").startswith("Timed out"):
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

        beyond = d["beyond"]
        beyond_text = Text(f"{beyond:.3f}", style=_beyond_style(beyond))
        table.add_row(
            str(i), f"{d['slug']} #{d['sample_index'] + 1}", diff_text, status, rt, ci, pctl_text, beyond_text
        )

    return table


def _make_summary_panel(
    model_name: str,
    split: str,
    n_done: int,
    n_total: int,
    passed_count: int,
    beyond_scores: list[float],
    samples_per_task: int,
) -> Panel:
    pass_rate = passed_count / n_done if n_done else 0.0
    beyond_avg = statistics.mean(beyond_scores) if beyond_scores else 0.0

    pass_label = "Pass@1" if samples_per_task == 1 else "Pass-sample"
    parts = [
        f"[bold]{model_name}[/]",
        f"  Split: [cyan]{split}[/]",
        f"  Progress: [cyan]{n_done}[/]/{n_total}",
        f"  {pass_label}: [{'green' if pass_rate >= 0.8 else 'yellow' if pass_rate >= 0.5 else 'red'}]{pass_rate:.3f}[/]",
        f"  Beyond (K={samples_per_task}): [{'green' if beyond_avg >= 0.7 else 'yellow' if beyond_avg >= 0.4 else 'red'}]{beyond_avg:.3f}[/]",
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
    samples_per_task: int,
) -> Table:
    """Compose the full live display: summary panel + results table + progress."""
    layout = Table.grid(expand=True)
    layout.add_row(
        _make_summary_panel(
            model_name, split, len(details), n_total, passed_count, beyond_scores, samples_per_task
        )
    )
    if details:
        layout.add_row(_make_results_table(details[-15:]))
    layout.add_row(Panel(progress, border_style="dim"))
    return layout


def _save(path, data):
    """Do not destroy the previous checkpoint if serialization or a write fails."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as stream:
        tmp = Path(stream.name)
        try:
            json.dump(data, stream, allow_nan=False)
            stream.write("\n")
            stream.flush()
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    tmp.replace(path)


def _identity(dataset, sandbox):
    fingerprint = getattr(dataset, "_fingerprint", None)
    if not fingerprint:
        digest = hashlib.sha256()
        for problem in dataset:
            digest.update(json.dumps(problem, sort_keys=True).encode())
        fingerprint = digest.hexdigest()
    return {
        "timing": TIMING_VERSION,
        "dataset": fingerprint,
        "timeout": sandbox.timeout,
        "host": hashlib.sha256(platform.node().encode()).hexdigest(),
        "python": platform.python_version(),
    }


def _check_references(references, slugs):
    if set(references) != set(slugs):
        raise ValueError("Reference runtimes do not match the requested problems")
    for slug, values in references.items():
        if not values or any(not math.isfinite(t) or t < 0 for t in values):
            raise ValueError(f"{slug}: no valid passing reference distribution")


def _runtime(out, case_count):
    """Only a complete, correct suite with usable measurements has a runtime."""
    rows = out["results"]
    if out["error"] or not case_count or len(rows) != case_count or not all(r["passed"] for r in rows):
        return None
    if any(r.get("runtime_ms") is None for r in rows):
        return None
    # Adapters exposing only per-case timings must still account for the whole suite.
    value = out["runtime_ms"] if "runtime_ms" in out else math.fsum(r["runtime_ms"] for r in rows)
    if value is None or not math.isfinite(value) or value < 0:
        raise ValueError("Invalid CPU measurement")
    return value


# ---------------------------------------------------------------------------
# Phase 1: pre-collect all reference runtimes locally
# ---------------------------------------------------------------------------
def collect_ref_runtimes(
    dataset,
    sandbox: Sandbox,
    cache_path: Path | str | None = DEFAULT_REF_CACHE,
    *,
    recollect: bool = False,
) -> dict[str, list[float]]:
    identity = _identity(dataset, sandbox)
    slugs = [p["slug_name"] for p in dataset]
    if cache_path is not None:
        cache_path = Path(cache_path)
        if cache_path.exists() and not recollect:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if not isinstance(cached, dict) or cached.get("identity") != identity:
                raise ValueError("Incompatible reference cache: use a fresh --ref-cache or --recollect")
            _check_references(cached["runtimes"], slugs)
            console.print(f"[dim]Loading ref runtimes from cache ({cache_path})[/]")
            return cached["runtimes"]

    ref_runtimes: dict[str, list[float]] = {}

    n_problems = len(dataset)
    n_solutions = sum(len(p["solutions"]) for p in dataset)
    console.print(
        Panel(
            f"[bold yellow]This will be slow![/] Running [bold]{n_solutions}[/] reference solutions "
            f"across [bold]{n_problems}[/] problems, each with 128 timed iterations.\n"
            f"Results are cached to [cyan]{cache_path}[/] — subsequent runs skip this step.\n"
            f"Use [bold]--recollect[/] to force a re-run.",
            title="[bold yellow]Collecting Reference Runtimes[/]",
            border_style="yellow",
        )
    )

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
                runtime = _runtime(out, len(test_cases))
                if runtime is not None:
                    runtimes.append(runtime)
                progress.update(task, advance=1)

            if not runtimes:
                raise ValueError(f"{slug}: no passing reference solutions")
            ref_runtimes[slug] = runtimes
            progress.update(task, description=f"[bold blue]{slug}")

    if cache_path is not None:
        _save(cache_path, {"identity": identity, "runtimes": ref_runtimes})
        console.print(f"[dim]Ref runtimes cached to {cache_path}[/]")

    return ref_runtimes


# ---------------------------------------------------------------------------
# Phase 2: evaluate candidate solutions
# ---------------------------------------------------------------------------
def _resume(path, identity, slugs, k):
    """The first line pins the run and its references. Each following line commits one slot."""
    with path.open("rb+") as stream:
        header = json.loads(stream.readline())
        if not isinstance(header, dict) or header.get("identity") != identity:
            raise ValueError("Checkpoint has a different model, split, sample count or timing protocol")
        refs = header["runtimes"]
        _check_references(refs, slugs)
        details = []
        remaining = {(slug, j) for slug in slugs for j in range(k)}
        while True:
            offset = stream.tell()
            line = stream.readline()
            if not line:
                break
            if not line.endswith(b"\n"):
                # A crash during the last append cannot invalidate earlier committed slots.
                stream.truncate(offset)
                break
            row = json.loads(line)
            slot = (row["slug"], row["sample_index"])
            if slot not in remaining or type(row["passed"]) is not bool:
                raise ValueError(f"Invalid checkpoint sample: {slot}")
            remaining.remove(slot)
            if row["passed"] and row.get("runtime_ms") is None:
                raise ValueError(f"Missing timing for passed sample: {slot}")
            expected = beyond_score(row["runtime_ms"], refs[row["slug"]]) if row["passed"] else 0.0
            if row["beyond"] != expected:
                raise ValueError(f"Inconsistent checkpoint score: {slot}")
            details.append(row)
    return refs, details


def _evaluate_sample(problem, index, code, tests, sandbox, refs):
    out = sandbox.run(
        solution_code=code,
        test_cases=tests,
        entry_point=problem["entry_point"],
        convert_offline=problem["convert_offline"],
        evaluate_offline=problem["evaluate_offline"],
    )
    runtime = _runtime(out, len(tests))
    passed = runtime is not None
    return {
        "slug": problem["slug_name"],
        "sample_index": index,
        "difficulty": problem.get("difficulty", "?"),
        "solution": code,
        "passed": passed,
        "runtime_ms": runtime,
        "ci95_lo": out.get("ci95_lo") if passed else None,
        "ci95_hi": out.get("ci95_hi") if passed else None,
        "beyond": beyond_score(runtime, refs),
        "percentile": percentile_rank(runtime, refs) if passed else None,
        "n_cases": len(tests),
        "n_passed_cases": sum(bool(r["passed"]) for r in out["results"]),
        "error": (out["error"] or "")[:200],
    }


def evaluate(
    split: str = "eval",
    limit: int | None = None,
    solution_fn: Callable[[dict], str] | None = None,
    timeout: int = 30,
    ref_cache_path: str | Path | None = DEFAULT_REF_CACHE,
    checkpoint_path: str | Path | None = "results_checkpoint_v2.jsonl",
    model_name: str = "reference",
    *,
    samples_per_task: int = 1,
    revision: str | None = None,
    recollect: bool = False,
    output_path: str | Path | None = None,
    temperature: float | None = None,
) -> dict:
    """Generate K separate samples per problem, never count timing repeats as generations."""
    if type(samples_per_task) is not int or samples_per_task < 1 or (limit is not None and limit < 1):
        raise ValueError("samples_per_task and limit must be positive")
    paths = [Path(p).resolve() for p in (ref_cache_path, checkpoint_path, output_path) if p is not None]
    if len(paths) != len(set(paths)):
        raise ValueError("Cache, checkpoint and output paths must be distinct")
    if output_path and Path(output_path).exists():
        raise FileExistsError("Choose a new result path to preserve previous runs")
    dataset = load_dataset("Elfsong/Mercury", split=split, revision=revision)
    if limit is not None:
        dataset = dataset.select(range(min(limit, len(dataset))))

    slugs = [problem["slug_name"] for problem in dataset]
    if not slugs or len(slugs) != len(set(slugs)):
        raise ValueError("Expected a nonempty Mercury split with unique slugs")
    if solution_fn is None and any(len(problem["solutions"]) < samples_per_task for problem in dataset):
        raise ValueError("Fewer reference solutions than requested samples; provide a solver or reduce K")
    n_total = len(slugs) * samples_per_task
    sb = Sandbox(timeout=timeout)
    identity = {
        **_identity(dataset, sb),
        "model": model_name,
        "split": split,
        "revision": revision,
        "k": samples_per_task,
        "reference_solver": solution_fn is None,
        "temperature": temperature,
    }
    cp = Path(checkpoint_path) if checkpoint_path else None
    details: list[dict] = []
    if cp and cp.exists():
        if recollect:
            raise ValueError("Choose a new checkpoint before recollecting references")
        ref_runtimes, details = _resume(cp, identity, slugs, samples_per_task)
        console.print(f"[dim]Resuming from checkpoint: {len(details)} samples already done[/]")
    else:
        ref_runtimes = collect_ref_runtimes(dataset, sb, cache_path=ref_cache_path, recollect=recollect)
        _check_references(ref_runtimes, slugs)
        if cp:
            _save(cp, {"identity": identity, "runtimes": ref_runtimes})

    done = {(d["slug"], d["sample_index"]) for d in details}
    passed_count = sum(d["passed"] for d in details)
    beyond_scores = [d["beyond"] for d in details]

    progress = Progress(
        TextColumn("[bold blue]Evaluating"),
        BarColumn(bar_width=40),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        TextColumn("ETA"),
        TimeRemainingColumn(),
    )
    eval_task = progress.add_task("eval", total=n_total, completed=len(details))

    def display():
        return _build_display(
            model_name, split, n_total, details, passed_count, beyond_scores, progress, samples_per_task
        )

    with Live(display(), console=console, refresh_per_second=4) as live:
        for problem in dataset:
            slug = problem["slug_name"]
            test_cases = json.loads(problem["test_cases"])
            if not test_cases:
                raise ValueError(f"{slug}: empty test suite")
            for index in range(samples_per_task):
                if (slug, index) in done:
                    continue
                code = (
                    solution_fn(problem)
                    if solution_fn is not None
                    else problem["solutions"][index]["solution"]
                )
                detail = _evaluate_sample(problem, index, code, test_cases, sb, ref_runtimes[slug])
                if cp:
                    with cp.open("a", encoding="utf-8") as stream:
                        stream.write(json.dumps(detail, allow_nan=False) + "\n")
                details.append(detail)
                passed_count += detail["passed"]
                beyond_scores.append(detail["beyond"])
                progress.update(eval_task, advance=1)
                live.update(display())

    result = summarize(details, slugs, samples_per_task)
    result.update(identity=identity, reference_runtimes_ms=ref_runtimes)
    if output_path:
        _save(Path(output_path), result)
    if cp:
        cp.unlink(missing_ok=True)
    return result
