# Frozen generated-answer task suites

A suite compares the original checkpoint with the **same initial workspace
overlay on every declared task**. It measures actual greedy completions, retains
individual answers and regressions, and summarizes the fixed tasks with equal
weights. It never chooses, applies, or recommends a winning edit.

Use this when an intervention should be checked on several different answer
tasks under one frozen protocol. A suite complements the
[single-dataset evaluator](evaluation.md),
[multiple-choice evaluator](multiple-choice.md), and
[campaign replication runner](replication.md). These protocols answer different
questions; generated-answer matching and conditional choice likelihoods are
separate measurements.

## Run a suite

In the web application, open **Compare effects**, select **Task suite**, and
validate the supplied JSON before starting the comparison. Validation checks
the schema and literal prompt separation without loading a model. Starting a
job additionally checks the actual tokenizer, selected templates, resource
bounds, and every task's token budget before reading any scientific score.

The CLI uses the same implementation:

```bash
nwl validate-suite examples/evaluation-suite-demo.json
nwl evaluate-suite --model /path/to/model \
  --suite examples/evaluation-suite-demo.json \
  --output /path/to/new-report.json
```

An optional `--patch /path/to/patch.json` defines the initial current overlay.
`--bootstrap-samples` accepts 100–5,000 resamples, default 1,000; `--seed` accepts
an integer in `[0, 2**32)`, default 1729. These settings control uncertainty
estimation. Greedy generation does not sample tokens.

The [demo suite](../examples/evaluation-suite-demo.json) uses disclosed synthetic
training examples and explicitly stops at a newline. It is a software exercise,
not an independent test of language or arithmetic ability. The report retains
known literal overlap with the demo's training corpus even when rows carry the
`holdout` label.

Python callers can retain incomplete observations:

```python
from neural_weight_lab.evaluation_suites import (
    SuiteCancelled,
    SuiteError,
    compare_suite,
    parse_suite,
)

frozen = parse_suite(plan)
try:
    report = compare_suite(runtime, frozen, bootstrap_samples=1000, seed=1729)
except (SuiteCancelled, SuiteError) as exc:
    partial_report = exc.partial_result
    assert partial_report["aggregate"] is None
    raise
```

Serialize all access to the runtime and workspace. The executable model must
agree with its workspace overlay before calling the runner. Apply a patch
through the workspace; do not call this comparison from an untracked temporary
weight intervention and label that intervention a source checkpoint. The
runner does not independently rehash every loaded model value.

## Input contract

The schema is `nwl-evaluation-suite-v1`. Every task includes a complete existing
[generation dataset](evaluation.md), including explicit split labels and any
prespecified alternative answers.

```json
{
  "schema": "nwl-evaluation-suite-v1",
  "name": "Two fixed answer tasks",
  "tasks": [
    {
      "id": "task-a",
      "name": "First task",
      "dataset": {
        "name": "Declared questions",
        "examples": [
          {
            "id": "question-1",
            "prompt": "Return the word blue.",
            "target": "blue",
            "answers": ["blue", "Blue"],
            "group": "color",
            "split": "holdout"
          }
        ]
      },
      "split": "holdout",
      "max_new_tokens": 16,
      "stop": [],
      "prompt_format": {"mode": "raw"}
    }
  ]
}
```

The illustrative object contains one task; add other tasks with distinct
prompts before running it. A one-question task cannot estimate between-question
uncertainty, so this example produces no suite interval.

| Field | Meaning and bounds |
|---|---|
| `name` | Suite name, 1–160 characters; defaults to `Frozen generated-answer comparison` |
| `tasks` | 1–8 fixed tasks |
| Task `id` | Unique 1–64 character ASCII identifier using letters, digits, `_`, `-`, or `.` |
| Task `name` | 1–160 characters; defaults to the task ID |
| Task `dataset` | Existing generation dataset object, list, or JSON/JSONL string |
| Task `split` | `holdout` by default; `edit` or `validation` is allowed and labeled as a tuning evaluation |
| Task `max_new_tokens` | 1–128, default 16; no target-length truncation |
| Task `stop` | Up to 16 unique nonempty strings, each at most 128 characters; default `[]` |
| Task `prompt_format` | Explicit [raw/chat format](prompt-formats.md); defaults to raw |

`stop: []` means no textual stop strings. The model's effective EOS token IDs
still terminate generation, and the report records those IDs and their
selection precedence. `stop: null` is rejected so that a missing or ambiguous
choice cannot silently select another decoding protocol.

Across the suite, at most 256 selected examples and 1,024 total declared rows
are accepted. Both raw JSON text and the canonical suite payload have a 2 MiB
limit. Existing dataset limits also apply. `suite_sha256`, counts, and leakage
metadata are regenerated; caller-supplied derived metadata cannot redefine the
experiment. Parsing makes fresh structures, so later mutation of the caller's
input cannot change an already started run.

## What freezes before the first score

The runner prepares every task before evaluating the first task. That includes
all declared rows, including rows outside the selected split. It captures the
initial workspace revision, patch digest, checkpoint identity, runtime metadata,
and bounded state snapshots before preparation begins.

1. Validate every dataset, split, answer list, format, and generation setting.
2. Reject normalized original prompt overlap across tasks and splits. Task IDs
   namespace local example IDs; changing a name does not create a new question.
3. Load the explicit local runtime, select the native chat template when
   requested, and freeze rendered strings and actual token IDs. Raw prompts
   remain raw. Chat inputs are never rendered again between source and current
   conditions.
4. Reject original token aliases, rendered token aliases, and rendered
   normalized-text collisions across all declared rows. Two different strings
   that become the same unknown-token sequence cannot count as independent
   observations. Distinct raw prompts that a template maps to the same rendered
   input also fail.
5. Check every declared prompt-plus-target budget and every selected
   prompt-plus-generation budget. The runner does not truncate or replace
   rejected rows.
6. Check the prepared report's known size before spending inference on a
   protocol whose existing evidence already exceeds the report budget.

The prompt manifest includes the original and effective dataset digests, the
canonical format, selected template digest, original/rendered text and token
identities, exact rendered prompts, and runtime provenance. Native formatting
parity confirms which inputs were used; it does not establish answer quality or
that a model was trained with that particular template.

Literal and token separation cover the supplied suite only. They do not detect
semantic paraphrases, unrecorded previous experiments, unknown pretraining
overlap, or correlation between question families. Reusing these results to
choose later edits introduces a new adaptive selection process; the runner
does not implement a reusable-holdout guarantee. Choosing several labels does
not prove that the tasks measure independent abilities.

## Scores and uncertainty

The primary outcome is normalized exact match of the **entire generated
completion** to a declared reference. Normalization uses Unicode NFKC,
casefolding, and whitespace collapse. Punctuation and articles remain. The
runner does not extract a favorable label from an explanation, strip reasoning
tags, infer answer semantics, or execute generated code. If labels or aliases
are appropriate, declare their permitted complete strings in `answers` before
measurement. The existing exact match and whitespace-token F1 remain visible.

Target log probability measures the declared `target`, encoded separately from
the prompt. It is a distinct descriptive metric: increased target likelihood
does not imply that greedy generation produces that answer. Task-level reports
retain its values and regressions separately from generated-answer accuracy.

Let `T` be the fixed number of tasks, `n_t` the number of selected questions in
task `t`, and `a_ti` the binary normalized match of question `i`. The primary
change is:

$$
d_{ti}=a^{\mathrm{current}}_{ti}-a^{\mathrm{source}}_{ti},\qquad
\widehat\Delta_t=\frac{1}{n_t}\sum_{i=1}^{n_t}d_{ti},\qquad
\widehat\Delta=\frac{1}{T}\sum_{t=1}^{T}\widehat\Delta_t.
$$

Each declared task has weight `1/T`. A task with 100 questions receives the
same weight as a task with 10 questions. This describes this particular fixed
task collection. It is not a measure of universal ability or a population
average over all possible tasks, models, or editing methods.

The primary 95% percentile interval resamples question indices **within each
task**, preserving source/current pairs, task membership, and equal task
weights. It does not resample the tasks themselves. It assumes representative
independent question units within tasks and independence between task samples;
the text/token checks do not establish those assumptions. If any task contains
only one example, no suite interval is reported. Small tasks and degenerate
observed bootstrap distributions receive explicit warnings. A zero-width
interval does not establish zero uncertainty in the population.

The report also lists every task's source/current score, change, worst example
change, and improved/regressed counts, plus the worst task and worst example
over the suite. Per-task/group intervals and secondary scores are descriptive.
They do not have simultaneous-error correction and do not justify selecting a
winner after inspecting many outcomes.

## Restoration, failures, and evidence

For each task, the source baseline temporarily restores only the active
workspace patch coordinates to their original checkpoint values. The initial
current overlay is restored before measuring current answers. No edit or
transaction is committed by the suite.

State checks cover edited coordinate values, existing dense gradient buffers,
gradient flags, module evaluation mode, absent forward hooks, executable and
tokenizer identity, effective EOS IDs, source signatures, workspace overlay,
revision, and history. Snapshot
storage is bounded to 64 MiB; the known-buffer estimate reserves two
snapshot-sized buffers under `NWL_MEMORY_BUDGET_MB`. Arbitrary unedited model
values are not cloned. These limits do not predict peak activation or allocator
memory. Pre-existing sparse gradients, training mode, and forward hooks are
rejected before scoring; caller-owned hooks are not removed.

Python, NumPy, Torch CPU, and already initialized CUDA RNG scopes are restored.
The runner does not initialize additional accelerator devices to claim that
their global state was preserved.

Successful reports use schema `nwl-evaluation-suite-report-v1`, with
`status: completed`, task-level `comparison` objects, and an `aggregate`.
`SuiteError` and `SuiteCancelled` carry `partial_result` with `status: failed`
or `cancelled` and **`aggregate: null`**. Completed tasks retain their measured
outputs. A later task can retain its complete source baseline even if current
measurement fails. A partially measured condition does not receive a fabricated
score, and an unfinished task is not silently omitted or assigned zero change.

Cancellation is cooperative: temporary baseline values unwind before the job
ends. Cancellation arriving after all scientific observations have completed
does not erase the completed report. API/CLI persistence failures preserve
available evidence and disclose that saving was unconfirmed, avoiding an
unnecessary rerun of already observed inputs.

Complete report data has an 8 MiB compact JSON envelope, with 64 KiB reserved
for API/CLI persistence annotations. Known input and manifest overflow fails
before scoring. If detailed output evidence exceeds that budget, an
explicitly truncated partial report retains available completed
task statistics without producing a suite aggregate. A source or workspace
change during execution is reported as a restoration-verification failure; the
runner does not undo another caller's workspace transaction to conceal drift.

The [tests](../tests/test_evaluation_suites.py) exercise actual synthetic-model
interventions, native local Transformers chat inputs, collision and budget
preflight, fixed-task uncertainty, cancellation, late failure, and source/state
restoration. These are software correctness checks, not demonstrations that an
edit improves general intelligence or preserves every unmeasured capability.
