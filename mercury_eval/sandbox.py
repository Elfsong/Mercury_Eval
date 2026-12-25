"""
Sandbox for executing Mercury dataset solutions in a subprocess.

Each solution runs isolated with a timeout. The execution harness:
  1. Injects standard LeetCode imports
  2. Embeds convert_offline / evaluate_offline helpers from the problem
  3. Repeats the complete test suite with a fresh solution and inputs
  4. Returns CPU timings for the whole suite and per-case diagnostics (ms)
"""

import json
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Execution template injected into every subprocess
# ---------------------------------------------------------------------------
_HARNESS = r"""
import copy
import json
import statistics
import sys
import time
import traceback
from math import *
from collections import *
from functools import *
from itertools import *
from typing import *
import bisect
import heapq
import string
import lctk
from lctk.lctk import TreeNode, ListNode, GraphNode, binaryTree, linkedList, graph

# ---- convert / evaluate helpers (injected per-problem) ----
{convert_offline}

{evaluate_offline}

# ---- solution code ----
{solution_code}

# ---- test runner ----
def _stats(times):
    mean = statistics.fmean(times)
    margin = 1.96 * statistics.stdev(times) / len(times) ** 0.5
    return {{"runtime_ms": mean, "ci95_lo": max(0, mean-margin), "ci95_hi": mean+margin}}

def _run():
    test_cases = json.loads({test_cases_json})
    entry_point = {entry_point_repr}
    results = [{{"passed": False, "runtime_ms": None, "error": None}} for _ in test_cases]
    case_times = [[] for _ in test_cases]
    suite_times = []
    for repeat in range(129):  # One warm-up followed by 128 measured executions.
        cases = copy.deepcopy(test_cases)
        index = 0
        try:
            start = time.process_time_ns()
            method = getattr(Solution(), entry_point)
            for index, tc in enumerate(cases):
                before = time.process_time_ns()
                converted, expected = convert_offline((tc["input"], tc["expected"]))
                outputs = method(*converted)
                ok = bool(evaluate_offline(converted, outputs, expected))
                results[index]["passed"] = ok
                if not ok:
                    return {{"results": results, "error": None}}
                if repeat:
                    case_times[index].append((time.process_time_ns() - before) / 1e6)
            if repeat:
                suite_times.append((time.process_time_ns() - start) / 1e6)
        except Exception:
            results[index].update(passed=False, error=traceback.format_exc())
            return {{"results": results, "error": None}}
    for result, timings in zip(results, case_times):
        result.update(_stats(timings))
    return {{"results": results, "error": None, **_stats(suite_times)}}

print(json.dumps(_run(), allow_nan=False))
"""

DEFAULT_TIMEOUT = 30
TIMING_VERSION = "whole_suite_cpu_ms_128_v2"


class Sandbox:
    """Runs a Mercury problem solution in an isolated subprocess.

    Parameters
    ----------
    timeout : int
        Maximum execution time in seconds per solution (default: 30).
    """

    def __init__(self, timeout: int = DEFAULT_TIMEOUT):
        if timeout <= 0:
            raise ValueError("Timeout must be positive")
        self.timeout = timeout

    def run(
        self,
        solution_code: str,
        test_cases: list[dict],
        entry_point: str,
        convert_offline: str,
        evaluate_offline: str,
    ) -> dict[str, Any]:
        """
        Execute *solution_code* against *test_cases*.

        Returns
        -------
        dict with keys:
            results : list of {"passed": bool, "runtime_ms": float|None, "error": str|None}
            error   : str | None  (top-level error: compile / timeout)
            runtime_ms, ci95_lo, ci95_hi : whole-suite CPU statistics for passing programs
        """
        if not test_cases:
            raise ValueError("An empty test suite is not a valid Mercury problem")
        script = _HARNESS.format(
            convert_offline=textwrap.dedent(convert_offline),
            evaluate_offline=textwrap.dedent(evaluate_offline),
            solution_code=textwrap.dedent(solution_code),
            test_cases_json=json.dumps(json.dumps(test_cases)),
            entry_point_repr=repr(entry_point),
        )

        with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False, encoding="utf-8") as f:
            f.write(script)
            tmp_path = f.name

        try:
            proc = subprocess.run(
                [sys.executable, tmp_path],
                cwd=Path(tmp_path).parent,
                env={"PYTHONIOENCODING": "utf-8", "PYTHONDONTWRITEBYTECODE": "1"},
                capture_output=True,
                text=True,
                errors="replace",
                check=False,
                timeout=self.timeout,
            )
        except subprocess.TimeoutExpired:
            return {"results": [], "error": f"Timed out after {self.timeout}s"}
        finally:
            Path(tmp_path).unlink(missing_ok=True)

        if proc.returncode != 0:
            return {"results": [], "error": proc.stderr.strip() or f"Process exited {proc.returncode}"}

        # Take the last non-empty line — solutions may print debug output first
        last_line = ""
        for line in reversed(proc.stdout.splitlines()):
            line = line.strip()
            if line:
                last_line = line
                break

        try:
            output = json.loads(last_line)
        except json.JSONDecodeError:
            return {"results": [], "error": f"Bad output: {proc.stdout[:200]}"}

        if not isinstance(output, dict) or not isinstance(output.get("results"), list):
            return {"results": [], "error": "Invalid execution result"}
        return output
