# v0.6.0 validation record

Validated on **2026-12-08**. This record separates software execution, public
pretrained integration and the fixed generated-answer editing study. Historical
records retain their original source identities.

## Software verification

The complete local optional environment passed **614 Python tests with no
skips**, including actual TransformerLens and evaluation-harness execution:

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
WANDB_MODE=disabled python -m pytest -o addopts='' -q
python -m ruff check .
```

The measured final Python run took 102.59 seconds. Its one warning concerns the
upstream Starlette/httpx test-client transition; it is not a skipped test. The
environment uses Python 3.12, Transformers 4.57.6 and TransformerLens 2.16.1.
Reference execution uses a separately recorded PyArrow/NumPy environment;
each scientific record lists the exact package versions actually used.

Coverage added for v0.6 includes:

- Actual source/current evaluation on a cumulative overlay, all-task preflight,
  all-split prompt and token collisions, unequal task sizes, paired uncertainty,
  insufficient samples, failures after a completed task, cancellation and exact
  restoration of the state the protocol owns.
- Actual native fast-tokenizer and tiny GPT-2 execution: native template/string
  token parity, named-template export/reopen, system messages, thinking options,
  dynamic template inputs and generation-config-only EOS termination.
- Real fast BPE dropout and slow GPTSw3/SentencePiece sampling configuration,
  with explicit rejection of known stochastic settings. Optional SentencePiece
  cases can skip in an environment without that dependency; they executed in
  the complete local environment.
- Model-free suite validation; authenticated, revision-bound API execution;
  bounded progress; CLI reports; partial/completed evidence surviving journal
  or output failures; and an actionable unsupported-chat CLI error.
- Frozen reference source bytes, prior-data exclusion, outcome-independent
  selection, original answer labels, representable controls, unmodified
  provenance hash schemes, redaction and retained failed-attempt artifacts.

These are meaningful behavioral checks, not claims that random tiny models are
capable language models.

## Large evidence and journal consistency

An actual native-model suite with 1,024 declared rows, one selected holdout and
prompts under 512 tokens exposed a persistence error: its indented journal was
larger than the reader's 16 MiB limit even though the compact result satisfied
the suite limit. The writer reported success, while Saved results omitted it.

Journals now use compact UTF-8 JSON and check the complete record against the
same 16 MiB limit as the reader before writing a new snapshot or journal. The
regression executes the valid suite, demonstrates the old size expansion and
verifies exact retrieval after saving. Existing indented journals and snapshot
hash/byte conventions remain supported.

The suite and job boundary also use matching compact byte accounting, with
64 KiB inside the suite's 8 MiB envelope reserved for persistence annotations.
A near-limit partial report retains its measured tasks after journal fields
are attached. A rejected persistence attempt is explicitly unconfirmed and
does not erase the measured result returned by a completed job.

## UI verification

The [UI record](ui-workflows.md) documents **46 actual-backend DOM groups**,
including all 38 prior groups. New groups cover accepted-answer/target editing,
raw input manifests, structured/imported suites, equal-task weighting, actual
preflight failure, actual cancellation after a completed task, native named chat
templates and mixed raw/chat tasks. Downloads preserve the exact job envelope.

The test harness verifies that documented transient metadata lock conflicts
resolve through successful polling. It does not retry mutations or treat an
unresolved refresh/error as a pass. Browser capture remains unavailable under
the previously observed browser URL policy. No screenshot, CSS/mobile visual
audit, screen-reader test or accessibility-compliance claim is made.

## Current-source pretrained integration

The immutable v0.5 authored protocol was repeated under the v0.6 implementation.
Every execution archived its exact source bytes before inference. The current
[three-model evidence](evidence/v0.6.0-multimodel-summary.json) retains exact
model revisions, source-file hashes, source-code hashes and restoration checks.

| Pinned model | CPU elapsed seconds | Process peak RSS bytes | Load, generate, sensitivity, edit and undo |
|---|---:|---:|---|
| GPT-2 | 8.942711 | 1,663,184,896 | Passed |
| SmolLM2-135M-Instruct | 8.238873 | 1,351,159,808 | Passed |
| Qwen2.5-0.5B-Instruct | 23.895983 | 3,643,285,504 | Passed |

All model values, gradient flags/buffers and measured scores return to their
initial state after the declared edit and undo. The arbitrary +0.02 requested
norm-coordinate intervention lowers the two-example mean target score for all
three models. Dtype rounding changes its effective magnitude. These are
engineering fixtures; this repeat is not a new independent sample of ability.
CPU timings and peak RSS depend on the local execution conditions.

## Generated-answer study

The [generation-suite validation](generation-suite-reference-validation.md)
reports both pretrained models, all three fixed editing conditions, two fixed
tasks, actual correctness, paired uncertainty, failures if any, restoration and
cost. Its choices were fixed in the [scientific predeclaration](evidence/v0.6.0-scientific-predeclaration.json)
before public-model scores. The protocol preserves raw source strings and exact
rendered token inputs outside the repository, with public hashes and source IDs.

This study is not interchangeable with the v0.5 conditional-choice ARC study:
the inputs, task count, chat protocol and primary scoring rule differ. It cannot
establish global preservation, general intelligence improvement, or universal
meanings for weights.

## Distribution gates

The existing release workflow runs Linux and Windows core verification, actual
optional harness execution, independent-framework verification, DOM integration
and package checks before a main-branch release. `prepare_release.py` verifies
the wheel/source bytes against the checkout and requires the new reproduction
code, contracts and public evidence. Model weights and raw benchmark datasets
are excluded. GitHub assets include wheel, source archive and SHA-256 manifest;
this workflow does not publish to PyPI.
