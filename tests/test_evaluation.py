import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from rich.console import Console

from mercury_eval import Sandbox, beyond_score, evaluate
from mercury_eval import evaluator as ev
from mercury_eval.solvers import format_prompt


def problem(slug):
    return {
        "slug_name": slug,
        "pretty_content": ["Return the incremented number."],
        "prompt": "class Solution:\n    def increment(self, n):",
        "difficulty": "Easy",
        "entry_point": "increment",
        "solutions": [{"solution": "reference1"}, {"solution": "reference2"}],
        "test_cases": json.dumps([{"input": [5], "expected": 6}, {"input": [7], "expected": 8}]),
        "convert_offline": "def convert_offline(pair): return pair",
        "evaluate_offline": "def evaluate_offline(args, output, expected): return output == expected",
    }


def run(solution_code, **_kwargs):
    if solution_code == "timeout":
        return {"error": "Timed out", "results": []}
    if solution_code == "empty":
        return {"error": None, "results": []}
    if solution_code == "partial":
        return {"error": None, "results": [{"passed": True, "runtime_ms": 1}]}
    if solution_code == "wrong":
        return {"error": None, "results": [{"passed": True, "runtime_ms": 1}, {"passed": False}]}
    time = {"reference1": 2, "reference2": 12, "correct": 4, "slow": 12}[solution_code]
    return {
        "error": None,
        "runtime_ms": time,
        "ci95_lo": time - 1,
        "ci95_hi": time + 1,
        "results": [{"passed": True, "runtime_ms": time / 3}] * 2,
    }


class EvaluationTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)
        self.cache = self.directory / "refs.json"
        self.cp = self.directory / "run.jsonl"
        self.output = self.directory / "result.json"
        self.stream = io.StringIO()
        self.rows = [problem("a"), problem("b")]
        self.enterContext(patch.object(ev, "load_dataset", return_value=self.rows))
        self.enterContext(patch.object(ev, "console", Console(file=self.stream, width=180)))
        self.run_code = self.enterContext(patch.object(Sandbox, "run", side_effect=run))

    def score(self, solver, **kwargs):
        return evaluate(solution_fn=solver, checkpoint_path=self.cp, ref_cache_path=self.cache, **kwargs)

    def test_failure_counts_zero_in_both_live_and_final_results(self):
        for failure in ("timeout", "empty", "partial", "wrong"):
            with self.subTest(failure=failure):
                result = self.score(Mock(side_effect=["correct", failure]))
                self.assertEqual(result["pass_at_1"], 0.5)
                self.assertEqual(result["beyond_at_1"], 0.4)
                self.assertEqual([d["beyond"] for d in result["details"]], [0.8, 0.0])
                self.assertEqual(result["reference_runtimes_ms"]["a"], [2, 12])
                self.assertIn("0.400", self.stream.getvalue())
                self.assertFalse(self.cp.exists())

    def test_crash_after_timeout_and_passing_zero_preserves_both_on_resume(self):
        sequence = ["correct", "slow", "timeout", "wrong", "correct"] * 2
        solver = Mock(side_effect=sequence[:3] + [RuntimeError("inference unavailable")])
        with self.assertRaisesRegex(RuntimeError, "unavailable"):
            self.score(solver, samples_per_task=5)
        saved = self.cp.read_text().splitlines()
        self.assertEqual(len(saved), 4)
        self.assertEqual(json.loads(saved[3])["error"], "Timed out")
        with self.cp.open("a") as stream:
            stream.write('{"partially_written"')
        with self.assertRaisesRegex(ValueError, "Checkpoint"):
            self.score(solver, samples_per_task=1)
        with self.assertRaisesRegex(ValueError, "Checkpoint"):
            self.score(solver, samples_per_task=5, model_name="other")
        resumed_solver = Mock(side_effect=sequence[3:])
        resumed = self.score(resumed_solver, samples_per_task=5, output_path=self.output)
        self.assertEqual(resumed_solver.call_count, 7)
        self.assertIsNone(resumed["pass_at_1"])
        self.assertIsNone(resumed["beyond_at_1"])
        self.assertEqual(resumed["n_problems"], 2)
        self.assertEqual(resumed["n_samples"], 10)
        self.assertAlmostEqual(resumed["pass_sample"], 0.6)
        self.assertAlmostEqual(resumed["beyond"], 0.32)
        self.assertEqual(json.loads(self.output.read_text()), resumed)
        self.assertEqual(self.score(Mock(side_effect=sequence), samples_per_task=5), resumed)
        with self.assertRaises(FileExistsError):
            self.score(resumed_solver, samples_per_task=5, output_path=self.output)

    def test_reject_changed_cache_and_unversioned_checkpoints_without_overwriting(self):
        self.score(lambda _: "correct")
        self.rows[0]["test_cases"] = '[{"input":[1],"expected":2}]'
        with self.assertRaisesRegex(ValueError, "cache"):
            self.score(lambda _: "correct")
        self.cp.write_text('[{"slug":"a","passed":true,"beyond":0.0}]')
        old = self.cp.read_bytes()
        with self.assertRaisesRegex(ValueError, "Checkpoint"):
            self.score(lambda _: "correct")
        self.assertEqual(self.cp.read_bytes(), old)

    def test_reference_failures_are_not_valid_zero_cost_measurements(self):
        self.run_code.side_effect = None
        self.run_code.return_value = {"error": None, "results": []}
        with self.assertRaisesRegex(ValueError, "reference"):
            self.score(lambda _: "correct")
        self.assertFalse(self.cache.exists())
        self.assertFalse(self.cp.exists())
        for bad in (0, -2):
            with self.assertRaises(ValueError):
                self.score(lambda _: "correct", samples_per_task=bad)

    def test_degenerate_reference_range_and_clamping(self):
        self.assertEqual(beyond_score(0, [2, 12]), 1)
        self.assertEqual(beyond_score(4, [2, 12]), 0.8)
        self.assertEqual(beyond_score(15, [2, 12]), 0)
        self.assertEqual(beyond_score(2, [2, 2]), 1)
        self.assertEqual(beyond_score(3, [2, 2]), 0)
        self.assertEqual(beyond_score(None, [2, 2]), 0)
        with self.assertRaises(ValueError):
            beyond_score(float("nan"), [2, 12])

    def test_prompt_uses_problem_and_signature_not_private_tests(self):
        task = self.rows[0]
        prompt = format_prompt(task, [{"input": [99], "expected": "PRIVATE_ANSWER"}])
        self.assertIn(task["pretty_content"][0], prompt)
        self.assertIn(task["prompt"], prompt)
        self.assertNotIn("PRIVATE_ANSWER", prompt)
        self.assertNotIn("reference1", prompt)


class ActualRunnerTest(unittest.TestCase):
    def test_whole_suite_uses_fresh_objects_and_checks_timed_repetitions(self):
        task = problem("trusted")
        kwargs = {key: task[key] for key in ("entry_point", "convert_offline", "evaluate_offline")}
        kwargs["test_cases"] = json.loads(task["test_cases"])
        code = """class Solution:
    def __init__(self):
        self.calls = 0
    def increment(self, n):
        self.calls += 1
        return n + 1 if self.calls <= 2 else 0
"""
        sandbox = Sandbox(timeout=10)
        out = sandbox.run(code, **kwargs)
        self.assertIsNone(out["error"])
        self.assertTrue(all(r["passed"] for r in out["results"]))
        self.assertGreater(out["runtime_ms"], 0)
        self.assertLessEqual(out["ci95_lo"], out["runtime_ms"])
        self.assertGreaterEqual(out["ci95_hi"], out["runtime_ms"])
        flaky = """class Solution:
    calls = 0
    def increment(self, n):
        Solution.calls += 1
        return n + 1 if Solution.calls <= 2 else 0
"""
        self.assertIsNone(ev._runtime(sandbox.run(flaky, **kwargs), 2))
        self.assertTrue(sandbox.run("invalid python", **kwargs)["error"])
