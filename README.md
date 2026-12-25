# mercury-eval

Evaluate code efficiency on the [Mercury benchmark](https://huggingface.co/datasets/Elfsong/Mercury).

![Mercury Eval](./example.png)

## Metrics

| Metric | Description |
|---|---|
| **Pass@1** | Single-sample run only: fraction of solved problems |
| **Pass-sample** | Fraction of correct programs over all N × K samples |
| **Beyond** | Range-normalized efficiency, averaged over the same N × K samples |
| **Percentile** | Diagnostic runtime midrank (half weight for ties), not Beyond |

### Beyond@1

```
score = (max_ref_runtime − solution_runtime) / (max_ref_runtime − min_ref_runtime)
```

Clamped to \[0, 1\]. **1.0** = matches or beats the fastest reference; **0.0** = at or slower than the slowest.
If all passing references tie, only an equally fast or faster program earns one.
A missing reference distribution invalidates the run. Failures, timeouts and
correct programs earning zero **all count in the denominator**, including on resume.
`by_difficulty` reports each stratum. `macro` is the unweighted mean across
Easy/Medium/Hard when all three are represented; `gap = pass_sample - beyond`.

### Runtime Measurement

Each solution is benchmarked with:
- One warm-up and **128 timed executions** of the complete suite. Each uses fresh
  inputs and a fresh solution instance. All executions must pass. These repeats
  are not independent generations.
- **CPU time** via `process_time_ns`, from solution instantiation through the
  complete suite. Report the mean in ms; the approximate 95% interval uses
  the standard error across the 128 CPU timings, not wall-clock quantiles.
- Protocol `whole_suite_cpu_ms_128_v2` is incompatible with the previous
  median of per-case averages. Old caches and checkpoints are left alone.

## Installation

```bash
git clone https://github.com/Elfsong/Mercury_Eval.git
cd Mercury_Eval
uv sync --extra all
```

### Optional dependencies

```bash
# Individual solver backends
uv sync --extra openai
uv sync --extra gemini
uv sync --extra huggingface

# Everything (all solvers + .env support)
uv sync --extra all
```

### API keys

Create a `.env` file in the project root:

```
OPENAI_API_KEY=sk-...
GEMINI_API_KEY=AI...
HF_TOKEN=hf_...
```

## Quick Start

```bash
# Evaluate reference solutions
mercury-eval

# Evaluate with a specific model (backend auto-detected)
mercury-eval gpt-4.1 --limit 20
mercury-eval gpt-4.1 --samples 5 --temperature 0.2 --output results_five.json
mercury-eval gemini-2.5-pro --limit 20
mercury-eval Qwen/Qwen2.5-Coder-32B-Instruct --limit 20

# Train split, custom timeout
mercury-eval gpt-4.1 --split train --limit 50 --timeout 120

# Re-collect reference runtimes and use a new output path
mercury-eval --recollect --output results_new.json
```

`--samples` defaults to 1; K=5 makes five separate solver calls per problem.
Without a solver, the first K reference programs are used for a diagnostic run.
Built-in solvers receive the public description and starter code, never hidden
test answers. Use `--provider-temperature` for models with a fixed setting.
Pin the Hub dataset with `--revision COMMIT`.

The CLI refuses to overwrite results. `--ref-cache` and `--checkpoint` select
separate files. The JSONL checkpoint binds the model, dataset, K, temperature,
host and timing protocol to frozen references. Rerun the same command after
interruption to resume by `(slug, sample_index)`; change paths for a new run.
For a custom solver, give distinct runs distinct `model_name` values and paths.
Do not reuse legacy unversioned files with this timing protocol.

Backend auto-detection:

| Model prefix | Backend |
|---|---|
| `gemini*` | Google Gemini |
| `gpt-*`, `o1-*`, `o3-*`, `o4-*` | OpenAI |
| `org/model` (contains `/`) | HuggingFace Inference |

### Terminal UI

The evaluation displays a live-updating rich terminal UI:

```
╭──────────────────────── Mercury Eval ────────────────────────╮
│ gpt-4.1  Split: eval  Progress: 15/20  Pass@1: 0.867        │
│ Beyond@1: 0.732                                              │
╰──────────────────────────────────────────────────────────────╯
┏━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━┳━━━━━━┳━━━━━━━━┳━━━━━━┳━━━━━┓
┃ # ┃ Problem                     ┃Diff┃STATUS┃CPU Time┃ Pctl ┃ B@1 ┃
┡━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━╇━━━━━━╇━━━━━━━━╇━━━━━━╇━━━━━┩
│ 1 │ spiral-matrix               │ M  │  OK  │  1.0µs │  P92 │0.986│
│ 2 │ summary-ranges              │ E  │  OK  │  2.3µs │  P43 │0.449│
│ 3 │ distinct-subsequences       │ H  │  OK  │0.020ms │  P96 │0.991│
│ 4 │ expression-add-operators    │ H  │ FAIL │      - │    - │   - │
│ 5 │ burst-balloons              │ H  │  TLE │      - │    - │   - │
└───┴─────────────────────────────┴────┴──────┴────────┴──────┴─────┘
╭──────────────────────────────────────────────────────────────╮
│ Evaluating ━━━━━━━━━━━━━━━━━━━━━━━━━ 15/20 0:01:23 ETA 0:28 │
╰──────────────────────────────────────────────────────────────╯
```

## Python API

```python
from mercury_eval import evaluate

# Evaluate reference solutions
results = evaluate(split="eval", limit=10)
print(f"Pass@1:   {results['pass_at_1']:.4f}")
print(f"Beyond@1: {results['beyond_at_1']:.4f}")

# In a separate five-sample run use results["pass_sample"] and results["beyond"].
# The single-run fields are None for K > 1.
```

### Custom solver

Write a function that takes a problem dict and returns Python source code with a `class Solution`:

```python
from mercury_eval import evaluate

def my_solver(problem: dict) -> str:
    # Call an LLM, look up a cache, etc.
    return '''
class Solution:
    def twoSum(self, nums, target):
        seen = {}
        for i, n in enumerate(nums):
            if target - n in seen:
                return [seen[target - n], i]
            seen[n] = i
'''

results = evaluate(solution_fn=my_solver, split="eval", limit=50)
```

### Built-in solvers

```python
from functools import partial
from mercury_eval import evaluate
from mercury_eval.solvers.openai import solve_with_openai

results = evaluate(
    solution_fn=partial(solve_with_openai, model="gpt-4.1"),
    limit=10,
)
```

### Sandbox (low-level)

Run a single solution against test cases:

```python
import json
from datasets import load_dataset
from mercury_eval import Sandbox

ds = load_dataset("Elfsong/Mercury", split="eval")
problem = ds[0]

sandbox = Sandbox(timeout=60)
output = sandbox.run(
    solution_code=problem["solutions"][0]["solution"],
    test_cases=json.loads(problem["test_cases"]),
    entry_point=problem["entry_point"],
    convert_offline=problem["convert_offline"],
    evaluate_offline=problem["evaluate_offline"],
)

for case in output["results"]:
    status = "PASS" if case["passed"] else "FAIL"
    print(status, case.get("runtime_ms"), case.get("error"))
```

## How It Works

1. **Reference collection** — Record whole-suite CPU times of passing reference programs. The CLI uses a versioned, split-specific cache.

2. **Candidate evaluation** — Call your solver K times per task. Benchmark each program using the same protocol and journal its outcome.

3. **Scoring** — Compute Beyond per program, including zeros, and verify complete N × K coverage. Save the reference runtimes and individual outcomes with the scores.

The subprocess injects LeetCode-standard imports and does not inherit solver API
keys. It is **not** a security boundary: use an isolated environment for untrusted
solutions. Run `python -m unittest discover -s tests` for offline regression tests.

## Dataset

The [Mercury dataset](https://huggingface.co/datasets/Elfsong/Mercury) contains:
- **1,889 problems** (train: 1,633 / eval: 256)
- Multiple reference solutions per problem with recorded runtimes
- Test cases with input/output pairs
- `convert_offline` / `evaluate_offline` for type conversion and custom evaluation

## License

MIT
