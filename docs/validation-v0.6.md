# v0.6.0 validation record

Validated on **2026-12-09**. This record separates software execution, public
pretrained integration and the fixed generated-answer editing study. Historical
records retain their original source identities.

## Software verification

The corrected complete local optional environment passed **773 Python tests with no
skips**, including actual TransformerLens and evaluation-harness execution:

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
WANDB_MODE=disabled python -m pytest -o addopts='' -q
python -m ruff check .
```

The measured Python run took 54.49 seconds. Its one warning concerns the
upstream Starlette/httpx test-client transition; it is not a skipped test. The
environment uses Python 3.12, Transformers 4.57.6 and TransformerLens 2.16.1.
Reference execution uses a separately recorded PyArrow/NumPy environment;
each scientific record lists the exact package versions actually used.

Cross-platform CI exposed a CRLF mismatch in the new raw-archive helper: the
prepared Windows version marker was rejected by an LF-only byte comparison.
The helper now accepts only the exact version followed by LF or CRLF. Actual
CRLF-byte regressions preserve the original checksum prefix and all source and
embedded ZIP bytes; malformed markers still fail. All 79 focused archive tests
pass locally. This packaging correction leaves all 17 scientific source
identities and measured reference records unchanged.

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

## Windows correction and disclosed recovery

The earlier local run passed 614 tests, but the first PR CI additionally exposed
a Windows named-template identity defect. On Windows, cached `DirEntry.stat()`
reports zero file/device identifiers; these could not equal the actual open
descriptor identity. Fresh non-following `os.stat()` metadata fixes the mismatch
while retaining all regular-file, symlink, size and mutation checks. A regression
reproduces the original failure on Linux and verifies actual edited checkpoint
export after correction. The [Python documentation](https://docs.python.org/3.11/library/os.html#os.DirEntry.stat)
describes this platform difference. Actual Windows CI remains a separate gate.

The original generated-answer record was not uploaded before the execution
workspace disconnected, and the reconnected workspace lacked that attempt.
The [immutable recovery declaration](evidence/v0.6.0-recovery-declaration.json)
preserves its reported outcomes and unavailable artifact identity. Local
recovery-attempt02 completed SmolLM2 but ended with an external Qwen exit 137;
its [incomplete evidence](evidence/v0.6.0-generation-recovery-attempt02-partial.json)
remains unchanged. Separately declared **hosted recovery-attempt03 completed**
both generation workers and all three integration workers in
[run 48209898104](https://github.com/DAWNCR0W/neural-weight-lab/actions/runs/48209898104),
using source commit `901d7f7fbca4fcd449569fba24307d5eac7af77a`.
The scientific choices are unchanged. Repeated observations are not a fresh
independent cohort; the original missing raw record cannot be reconstructed or
independently audited. The intact prior integration record is
[preserved separately](evidence/v0.6.0-multimodel-attempt01-summary.json).

The completed public recovery record is losslessly split into 14 bounded JSON
parts and reconstructs to 851,006 canonical JSON bytes. Its verifier requires
25 files, including both recovery declarations and every preserved incomplete
attempt02 part. Tests
reject incomplete, changed or symbolic-link parts, unsafe references, malformed
reconstruction records, incorrect summaries and unredacted scientific fields.
The release gate verifies the complete bundle and its exact source-archive
members. See [recovery provenance and reconstruction](v0.6-recovery.md).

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

## Pretrained integration: preserved attempt01 and completed attempt03

### Historical attempt01

The immutable v0.5 authored protocol was repeated under the earlier v0.6 draft.
Its intact [attempt01 evidence](evidence/v0.6.0-multimodel-attempt01-summary.json) retains exact
model revisions, source-file hashes, source-code hashes and restoration checks.
The following costs describe that preserved earlier source, before the Windows
correction. They are not relabeled as the current hosted execution. The file's
SHA-256 remains
`e20587b5a0887f9c0db99c6ed3b74a5e66e7f5b3dfe8e04d967bf3335d977905`.

| Pinned model | CPU elapsed seconds | Process peak RSS bytes | Load, generate, sensitivity, edit and undo |
|---|---:|---:|---|
| GPT-2 | 8.942711 | 1,663,184,896 | Passed |
| SmolLM2-135M-Instruct | 8.238873 | 1,351,159,808 | Passed |
| Qwen2.5-0.5B-Instruct | 23.895983 | 3,643,285,504 | Passed |

### Current hosted recovery-attempt03

The [current three-model evidence](evidence/v0.6.0-multimodel-summary.json)
records the same authored protocol under the corrected source in run
`48209898104`. All eight recorded checks pass for each model: finite generation,
nonzero sensitivity, effective edit propagation, the edit/undo revision sequence,
temporary-analysis restoration, loaded-value/gradient-state restoration, exact
score restoration and an empty final overlay.

| Pinned model | CPU elapsed seconds | Process peak RSS bytes | Recorded checks | Mean target-score change |
|---|---:|---:|---:|---:|
| GPT-2 | 4.954153507 | 1,639,841,792 | 8/8 passed | -0.0000284910 |
| SmolLM2-135M-Instruct | 4.281674861 | 1,336,836,096 | 8/8 passed | -0.0001379251 |
| Qwen2.5-0.5B-Instruct | 14.792696449 | 3,553,546,240 | 8/8 passed | -0.0000303984 |

The shared generation freeze archives **all 17 scientific files before any
hosted model forward pass**. Each integration record's 11 bound source files
are an exact verified subset of that archive. Integration jobs run the same
triggering commit after the generation workers succeed; they do not create
separate scientific source archives for each integration job. The current
summary binds this shared provenance, the original raw integration results and
the workflow/job identities.

All model values, gradient flags/buffers and measured scores return to their
initial state after the declared edit and undo. The arbitrary +0.02 requested
norm-coordinate intervention lowers the two-example mean target score for all
three models. Dtype rounding changes its effective magnitude. These are
engineering fixtures; repeating them does not create an independent ability
sample. The current and historical timing/RSS tables describe different hosts
and executions and do not establish a speed or memory improvement.

## Generated-answer study

The completed [attempt03 generation-suite validation](generation-suite-reference-validation.md#completed-hosted-recovery-attempt03)
reports both pretrained models, all three fixed editing conditions, two fixed
tasks, actual correctness, paired uncertainty, restoration and cost. Its frozen
plan has canonical SHA-256
`c7f854cc45484af91aa14a882ed3da690792d2aeefc19f276c393828f20e3e8d`.
The accepted policy changes strict complete-answer matches from **1/32 to
0/32** for SmolLM2 and leaves Qwen2.5 at **11/32**. The policy intervals are
[-12.5, 0] and [0, 0] percentage points, respectively. Both controls retain the
source match counts; every Qwen completion is identical to its source
completion in all three conditions. Loaded weights, gradient flags/buffers,
hooks, source files, per-condition RNG and the final empty overlay pass the
declared restoration checks.

The choices were fixed in the [scientific predeclaration](evidence/v0.6.0-scientific-predeclaration.json)
before public-model scores. The protocol preserves raw source strings and exact
rendered token inputs in attributed evidence artifacts outside the repository,
with public hashes and source IDs in the redacted numerical bundle. Attempt03
retains the earlier unavailable and incomplete attempts; it is not a new
independent holdout or evidence of improved generated-answer accuracy.

This study is not interchangeable with the v0.5 conditional-choice ARC study:
the inputs, task count, chat protocol and primary scoring rule differ. It cannot
establish global preservation, general intelligence improvement, or universal
meanings for weights.

## Distribution gates

The release workflow runs Linux and Windows core verification, actual
optional harness execution, independent-framework verification, DOM integration
and package checks before a main-branch release. `prepare_release.py` verifies
the wheel/source bytes against the checkout and requires the new reproduction
code, contracts and the complete redacted public evidence, including retained
failure dependencies. Wheel and source distributions exclude model weights and
raw benchmark datasets.

The four release assets are the wheel, source archive, `SHA256SUMS.txt` and
`neural_weight_lab-0.6.0-reference-evidence.zip`. The evidence ZIP preserves the
six original hosted artifact ZIPs byte-for-byte, the exact
[workflow artifact manifest](evidence/v0.6.0-workflow-artifacts.json), member
digests and attribution. It includes licensed evaluation excerpts and recorded
outputs under the artifact notices, and excludes pretrained weights/caches.
Original Actions copies have 30-day retention; the release copy keeps these
records available beyond that expiration. Verify the downloaded release files
with `sha256sum --check SHA256SUMS.txt`; the included manifest binds each original
ZIP's size and SHA-256. This workflow does not publish to PyPI.
