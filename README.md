# mercury-eval

Evaluate code efficiency on the [Mercury benchmark](https://huggingface.co/datasets/Elfsong/Mercury) — 1,889 LeetCode-style Python problems with runtime-based scoring.

## Metrics

| Metric | Description |
|---|---|
| **Pass@1** | Fraction of problems where the solution passes all test cases |
| **Beyond@1** | Efficiency score in [0, 1] — how close to the fastest reference solution |

Beyond@1 formula per problem:

```
score = (max_ref_runtime - solution_runtime) / (max_ref_runtime - min_ref_runtime)
```

Clamped to [0, 1]. A score of 1.0 means the solution matches the fastest reference; 0.0 means it's at or slower than the slowest.

## Installation

```bash
# With uv
uv add mercury-eval

# With pip
pip install mercury-eval
```

Or install from source:

```bash
git clone https://github.com/user/mercury-eval.git
cd mercury-eval
uv sync
```

### Optional dependencies

```bash
# Individual solver extras
uv sync --extra openai
uv sync --extra gemini
uv sync --extra huggingface

# Everything
uv sync --extra all

# .env file loading
uv sync --extra dotenv
```

## Quick start

### Command line

```bash
# Evaluate reference solutions on the eval split
mercury-eval

# Limit to 20 problems with verbose output
mercury-eval --limit 20 --verbose

# Use a built-in solver (gemini | openai | huggingface)
mercury-eval --solver openai --limit 10
mercury-eval --solver gemini --limit 10
mercury-eval --solver huggingface --limit 10

# Train split, custom timeout, custom output file
mercury-eval --split train --limit 50 --timeout 60 --output my_results.json

# Re-collect reference runtimes (ignores cache)
mercury-eval --recollect
```

Or via `python -m`:

```bash
python -m mercury_eval --limit 10 --verbose
```

### Python API

```python
from mercury_eval import evaluate

# Evaluate reference solutions
results = evaluate(split="eval", limit=10)
print(f"Pass@1:   {results['pass_at_1']:.4f}")
print(f"Beyond@1: {results['beyond_at_1']:.4f}")
```

#### Custom solver

Write a function that takes a problem dict and returns Python source code defining a `class Solution`:

```python
from mercury_eval import evaluate

def my_solver(problem: dict) -> str:
    """
    problem keys:
        slug_name, difficulty, entry_point,
        test_cases (JSON string), solutions,
        convert_offline, evaluate_offline
    """
    # Your logic here — call an LLM, look up a cache, etc.
    return '''
class Solution:
    def twoSum(self, nums, target):
        seen = {}
        for i, n in enumerate(nums):
            if target - n in seen:
                return [seen[target - n], i]
            seen[n] = i
'''

results = evaluate(solution_fn=my_solver, split="eval", limit=50, verbose=True)
```

#### Built-in solvers

Three solvers are included. Each requires an API key via environment variable (or `.env`):

| Solver | Env vars | Default model |
|---|---|---|
| `openai` | `OPENAI_API_KEY`, optional `OPENAI_MODEL` | `gpt-4.1` |
| `gemini` | `GEMINI_API_KEY` | `gemini-3.1-pro-preview` |
| `huggingface` | `HF_TOKEN`, optional `HF_MODEL` | `Qwen/Qwen2.5-Coder-32B-Instruct` |

```python
import os
os.environ["OPENAI_API_KEY"] = "sk-..."

from mercury_eval import evaluate
from mercury_eval.solvers.openai import solve_with_openai

results = evaluate(solution_fn=solve_with_openai, limit=10, verbose=True)
```

```python
from mercury_eval.solvers.gemini import solve_with_gemini
from mercury_eval.solvers.huggingface import solve_with_huggingface
# Same pattern — pass as solution_fn
```

#### Low-level sandbox usage

Run a single solution against test cases directly:

```python
import json
from datasets import load_dataset
from mercury_eval import Sandbox

ds = load_dataset("Elfsong/Mercury", split="eval")
problem = ds[0]

sandbox = Sandbox(timeout=30)
output = sandbox.run(
    solution_code=problem["solutions"][0]["solution"],
    test_cases=json.loads(problem["test_cases"]),
    entry_point=problem["entry_point"],
    convert_offline=problem["convert_offline"],
    evaluate_offline=problem["evaluate_offline"],
)

for case in output["results"]:
    status = "PASS" if case["passed"] else "FAIL"
    print(f"  {status}  {case['runtime_ms']:.2f}ms")
```

## API reference

### `evaluate()`

```python
evaluate(
    split="eval",           # "train" or "eval"
    limit=None,             # max problems to evaluate
    solution_fn=None,       # callable(problem) -> code string
    verbose=False,          # print per-problem results
    timeout=30,             # subprocess timeout (seconds)
    ref_cache_path="ref_runtimes_cache.json",   # None to disable
    checkpoint_path="results_checkpoint.json",  # None to disable
) -> dict
```

Returns:

```python
{
    "pass_at_1": 0.95,
    "beyond_at_1": 0.72,
    "n_problems": 256,
    "n_passed": 243,
    "details": [
        {
            "slug": "two-sum",
            "difficulty": "Easy",
            "passed": True,
            "runtime_ms": 0.42,
            "beyond": 0.85,
            "n_cases": 5,
            "n_passed_cases": 5,
        },
        ...
    ],
}
```

### `Sandbox(timeout=30)`

- `sandbox.run(solution_code, test_cases, entry_point, convert_offline, evaluate_offline)` — execute a solution in an isolated subprocess.

### `beyond_score(solution_ms, ref_runtimes_ms)`

Compute the normalized efficiency score for a single problem.

### `collect_ref_runtimes(dataset, sandbox, cache_path=...)`

Run all reference solutions and collect median runtimes. Results are cached to disk.

## How it works

1. **Reference collection** — Each reference solution in the dataset is executed and its median runtime recorded. Cached to `ref_runtimes_cache.json` so this only runs once per machine.
2. **Candidate evaluation** — Your solver function is called for each problem. The returned code is executed in an isolated subprocess with the dataset's test cases.
3. **Scoring** — Pass@1 counts correct solutions. Beyond@1 compares your solution's runtime against the reference runtime distribution.

The subprocess sandbox injects LeetCode-standard imports (`TreeNode`, `ListNode`, math, collections, etc.) so solutions don't need boilerplate imports.

## Dataset

The [Mercury dataset](https://huggingface.co/datasets/Elfsong/Mercury) contains:
- **1,889 problems** (train: 1,633 / eval: 256)
- Multiple reference solutions per problem with recorded runtimes
- Test cases with input/output pairs
- `convert_offline` / `evaluate_offline` functions for type conversion and custom evaluation

## License

MIT
