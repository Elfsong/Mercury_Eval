"""
Sandbox for executing Mercury dataset solutions in a subprocess.

Each solution runs isolated with a timeout. The execution harness:
  1. Injects standard LeetCode imports
  2. Embeds convert_offline / evaluate_offline helpers from the problem
  3. Runs every test case, timing each one individually
  4. Returns JSON with pass/fail counts and per-case runtimes (ms)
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
import resource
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
def _run():
    test_cases = json.loads({test_cases_json})
    entry_point = {entry_point_repr}

    results = []
    for tc in test_cases:
        raw_inputs = tc["input"]
        expected   = tc["expected"]

        try:
            # convert_offline signatures vary across problems:
            #   simple:  convert_offline(inputs)          -> inputs  (passthrough)
            #   complex: convert_offline((inputs,expected))-> (converted_inputs, expected)
            # Unified call: always pass (inputs, expected) and unpack the 2-tuple.
            result = convert_offline((raw_inputs, expected))
            converted, expected = result

            sol    = Solution()
            method = getattr(sol, entry_point)

            # Warm-up run (also captures the output for correctness)
            outputs = method(*copy.deepcopy(converted))

            # Pre-copy all inputs to exclude deepcopy cost from timing
            all_args = [copy.deepcopy(converted) for _ in range(128)]

            # Benchmark: 128 iterations, CPU time via getrusage + wall time per iteration
            timings = []
            r0 = resource.getrusage(resource.RUSAGE_SELF)
            for args in all_args:
                t0 = time.perf_counter()
                method(*args)
                timings.append((time.perf_counter() - t0) * 1000)
            r1 = resource.getrusage(resource.RUSAGE_SELF)

            cpu_ms = ((r1.ru_utime - r0.ru_utime) + (r1.ru_stime - r0.ru_stime)) * 1000
            cpu_per_iter = cpu_ms / 128

            timings.sort()
            n = len(timings)
            lo = timings[int(n * 0.025)]
            hi = timings[int(n * 0.975)]

            ok = evaluate_offline(converted, outputs, expected)
            results.append({{"passed": ok, "runtime_ms": cpu_per_iter, "ci95_lo": lo, "ci95_hi": hi, "error": None}})

        except Exception:
            results.append({{"passed": False, "runtime_ms": None, "error": traceback.format_exc()}})

    print(json.dumps(results))

_run()
"""

DEFAULT_TIMEOUT = 30


class Sandbox:
    """Runs a Mercury problem solution in an isolated subprocess.

    Parameters
    ----------
    timeout : int
        Maximum execution time in seconds per solution (default: 30).
    """

    def __init__(self, timeout: int = DEFAULT_TIMEOUT):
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
        """
        script = _HARNESS.format(
            convert_offline=textwrap.dedent(convert_offline),
            evaluate_offline=textwrap.dedent(evaluate_offline),
            solution_code=textwrap.dedent(solution_code),
            test_cases_json=json.dumps(json.dumps(test_cases)),
            entry_point_repr=repr(entry_point),
        )

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".py", delete=False, encoding="utf-8"
        ) as f:
            f.write(script)
            tmp_path = f.name

        try:
            proc = subprocess.run(
                [sys.executable, tmp_path],
                capture_output=True,
                text=True,
                timeout=self.timeout,
            )
        except subprocess.TimeoutExpired:
            return {"results": [], "error": f"Timed out after {self.timeout}s"}
        finally:
            Path(tmp_path).unlink(missing_ok=True)

        if proc.returncode != 0:
            return {"results": [], "error": proc.stderr.strip()}

        # Take the last non-empty line — solutions may print debug output first
        last_line = ""
        for line in reversed(proc.stdout.splitlines()):
            line = line.strip()
            if line:
                last_line = line
                break

        try:
            results = json.loads(last_line)
        except json.JSONDecodeError:
            return {"results": [], "error": f"Bad output: {proc.stdout[:200]}"}

        return {"results": results, "error": None}
