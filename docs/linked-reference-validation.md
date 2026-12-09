# Fixed-instruction linked-case reference protocol

This v0.7 protocol measures a previously constructed sparse edit on **20 BoolQ
source cases under two fixed instruction wordings**, excluding recorded prior
IDs, normalized passages and rendered token contexts. The original question
and passage remain unchanged. These wordings are authored instruction variants;
they are not independently human-validated paraphrases of the question, entity
portability probes or unrestricted knowledge tests.

The [immutable scientific predeclaration](evidence/v0.7.0-scientific-predeclaration.json)
was written before linked-reference model scoring. Its SHA-256 is
`47679a129cd9c22edeb9bf52d76d1e309f89601d7f40f34795346147c12dc114`.
The [driver](../scripts/validate_linked_reference.py) freezes both models' inputs,
the exact imported policies, the prior experiment identities, source assets,
execution environment and implementation bytes before any linked outcome.

The original declaration named `recovery-attempt02` as the policy source. Its
Qwen process subsequently terminated with observed exit code 137 before a
completed comparison; the cause and forward count are unknown. The immutable
[source recovery amendment](evidence/v0.7.0-source-recovery-amendment.json),
SHA-256 `95339f0a3c7c95c040db0b8227c2bb76e1916f86374e471ea6ba145dba53edac`,
selects completed `recovery-attempt03` instead. It was written before any linked
model scoring and changes only the infrastructure recovery source. The original
predeclaration remains unchanged, the incomplete attempt02 record remains
archived, and none of the selection, fitting, scoring or inference rules change.

## Completed linked-reference-attempt01

Both model workers completed in successful
[run 48216061983](https://github.com/DAWNCR0W/neural-weight-lab/actions/runs/48216061983),
initial workflow attempt, at source commit
`5542110614e9341b81a54082b099c4e58cfd242a`. There was no retry, new fitting,
replacement case or outcome-based selection. The original shared zero-forward
freeze is byte-identical to the local preflight plan; both workers retain that
same plan, all **32 source/provenance identities** and **79 imported prior
records**. The primary results are:

| Model | Source strict matches | Imported policy strict matches | Change, percentage points | 95% joint-case interval, percentage points |
|---|---:|---:|---:|---:|
| SmolLM2-135M-Instruct | 15/40 (37.5%) | 14/40 (35.0%) | -2.5 | [-7.5, 0] |
| Qwen2.5-0.5B-Instruct | 25/40 (62.5%) | 25/40 (62.5%) | 0 | [0, 0] |

There are **20 case sampling units**, with two fixed answers per case and 40
answers per condition/model. The interval resamples complete cases, not 40
independent answers. Qwen's interval is explicitly marked degenerate: unchanged
outcomes in this sample do not imply zero population uncertainty. Neither model
demonstrates an accuracy gain.

| Model | Original instruction, source to policy | Alternative instruction, source to policy |
|---|---:|---:|
| SmolLM2 | 5/20 to 4/20 | 10/20 to 10/20 |
| Qwen2.5 | 14/20 to 14/20 | 11/20 to 11/20 |

SmolLM2 changes only `boolq-validation-02293-original`. Its previously complete
`Yes` stops at EOS after two generated tokens. The policy begins `Yes,`, adds
explanation and reaches the eight-token limit. That complete string fails the
fixed short-answer rule. This is a measured format/termination regression; it
does not establish that the underlying factual answer vanished. Qwen preserves
all **40 complete strings byte-for-byte**, with no offsetting gains and losses.
The wording-specific rows are descriptive; no favorable wording is selected.

| Model | All-correct cases, source to policy | Correctness-consistent cases, source to policy | Cases with any regression | Cases with any improvement | Changed completions |
|---|---:|---:|---:|---:|---:|
| SmolLM2 | 2 to 1 | 9 to 8 | 1 | 0 | 1/40 |
| Qwen2.5 | 10 to 10 | 15 to 15 | 0 | 0 | 0/40 |

Correctness consistency includes all-wrong cases: seven for SmolLM2 and five
for Qwen, unchanged under the edit. It is not a truth or semantic-agreement
metric. SmolLM2's worst case changes by -0.5 because one of its two answers
regresses; Qwen's worst-case change is zero. Mean target-token log probability
increases by **0.0017060161** and **0.0002242446**, respectively, while strict
accuracy falls or stays unchanged.

| Model | Unchanged imported coordinates | Effective L2 | Complete reference seconds | Process peak RSS bytes |
|---|---:|---:|---:|---:|
| SmolLM2 | 16 | 0.034053897996411515 | 194.616028633 | 1,543,131,136 |
| Qwen2.5 | 2 | 0.031354966306575534 | 417.261481275 | 3,970,027,520 |

Both policies have the exact candidate identities recorded by prior
recovery-attempt03. The costs include model loading, input verification,
source/current comparison and restoration on separate hosted CPU workers;
they are not latency or memory guarantees for another machine. Both drivers
verify full loaded-weight hashes, gradient flags/buffers, hooks/training state,
empty final overlays and explicit application/undo history. Final workspace
revision is two for each model. The suite preserves its own initial edited
state and Python/NumPy/Torch CPU RNG scopes, and source assets, implementation
and imported evidence remain unchanged.

Independent read-only checks recomputed every strict match from the original
complete strings and frozen accepted answers, then recomputed case totals.
Raw-result hashes and comparison sidecars match the published redacted
summaries. No model was rescored to perform this audit. These two-form BoolQ
scores use different inputs and aggregation from v0.6's ARC/BoolQ study and are
not a direct cross-study capability comparison.

The [completed numerical bundle](evidence/v0.7.0-linked-reference-summary.json)
contains **eight parts**, reconstructing to **544,948 canonical JSON bytes**;
the largest part is 94,472 bytes. Its verifier requires **23 relative paths**.
Release verification separately requires the complete retained v0.6 generation
bundle and its dependencies as well.

| Identity | SHA-256 |
|---|---|
| Frozen plan, canonical JSON | `72b7875c0a460ae695d56fdb3942fd81fc0729ae4173747443a7ba58a95d09c1` |
| Linked bundle manifest file | `5032c50d22249ed193c864f1edf87dc1a26a17fde47d88385205be04b7ab6b7f` |
| Reconstructed redacted payload, canonical JSON | `d8c2a102bc4551e75993f63330b42e6b520eb85df61014066cbd359d27be6275` |

## Source models and data

| Source | Pinned revision | Terms |
|---|---|---|
| SmolLM2-135M-Instruct | `12fd25f77366fa6b3b4b768ec3050bf629380bac` | Apache-2.0 |
| Qwen2.5-0.5B-Instruct | `7ae557604adf67be50417f59c2c2f167def9a775` | Apache-2.0 |
| Google BoolQ | `35b264d03638db9f4ce671b711558bf7ff0f80d5` | CC-BY-SA-3.0 |

BoolQ attribution is to Clark et al. (2019), with the
[official dataset description](https://github.com/google-research-datasets/boolean-questions).
Source identity uses the pinned split and zero-based Parquet row index. This is
a small custom fixed subset, not the full official benchmark. Raw source text,
complete generated strings and numeric weight changes remain outside the
repository. Public records contain source IDs, hashes, numerical task/case
outcomes and explicitly bounded interpretations.

## Import the existing policy without fitting

Both model outputs from `recovery-attempt03` must be complete. The importer
checks the prior frozen plan, recovery declaration, archived implementation,
raw-result hashes, public redaction, candidate files, campaign records and
restoration/RNG evidence. Repeated source-baseline records across the three
prior conditions must agree exactly.

The assembled prior retains the original shared zero-forward freeze and both
independent hosted worker observations. Exact common plan, declaration and
source-manifest bytes, all archived scientific source files, the workflow run,
source commit, repository and ref must agree. Each worker must bind the exact
shared observation hash. The actual driver freeze stdout is preserved and must
report zero forwards with the same frozen plan. A self-authored success flag or
two unrelated completed model outputs cannot satisfy this import contract.
Shared and worker job observations must also bind the same execution and report
successful Python, dependency and scientific steps, plus the worker's shared
artifact download. These exact job records are archived and hashed with the
imported prior evidence.

Only `accepted_policy_or_baseline` is imported. Its sparse coordinates must equal
the accepted campaign output exactly. If the prior campaign rejected, its policy
remains empty and the new comparison is source against unchanged source. The
reference does not fit another edit, tune a hyperparameter, select a control or
choose a winner. New linked outcomes do not retroactively change the prior
policy's approval.

The new frozen record identifies the prior plan, summaries, raw outputs and
candidate files by their hashes, and archives the imported files. Those hashes
describe their actual serialization; no new hash is relabeled as an old record.
Both declarations, the source amendment and every sidecar of the retained
incomplete attempt02 bundle are also included in the executed source archive.

## Select cases before measuring outcomes

The driver excludes every BoolQ training and validation ID in the v0.6 recovery
freeze, including targets used for preservation/audit and final validation. It
resolves those IDs against the pinned Parquet files and excludes every matching
normalized passage as well. Normalization is Unicode NFKC, case folding and
whitespace collapse, with punctuation retained.

Every remaining validation row is rendered under both fixed instruction forms
with both pinned native tokenizers. All four rendered inputs must be at most
8,192 characters and fit 512 tokens including the eight-token generation
allowance. No truncation or answer-balance filtering is performed.

Eligible rows are ranked by SHA-256 of
`7029:boolq:validation:{source_id}`, then source ID. The first 20 rows with
distinct normalized passages are selected. The freeze reports source counts,
each exclusion reason, tokenizer/form context failures, eligible distinct
passages, duplicate-passage counts, selected IDs and passage hashes. It rejects
current/prior token-context overlap without replacing a selected observation.

This checks known literal identities, normalized passages and rendered tokens.
It cannot establish semantic independence between different passages or absence
of pretraining contamination or usage missing from the retained records.

The executed shared freeze records the following selection. Counts for later
exclusions apply after earlier filters, so they are not double-counted.

| Selection stage | Count |
|---|---:|
| BoolQ validation source rows | 3,270 |
| Excluded recorded prior source IDs | 16 |
| Further excluded recorded prior normalized passages | 10 |
| Excluded for context length under at least one model/form | 22 |
| Eligible rows | 3,222 |
| Eligible distinct normalized passages | 2,900 |
| Eligible duplicate-passage rows | 322 |
| Selected linked cases | 20 |

The exclusion record contains 24 prior IDs across training and validation and
24 normalized prior passages. Selected source-ID, normalized-passage and
both models' rendered-token overlaps are zero. All four model/form input
combinations satisfy the declared character/context limits; these literal
checks do not certify semantic independence.

## Two fixed forms, one linked sampling unit

The task IDs are `original_instruction` and `alternative_instruction`. A case
such as `boolq-validation-00017` links exactly one explicitly named example in
each task. Each model receives the same 20 cases and both wordings.

The original instruction requests only yes or no after reading the passage.
The alternative explicitly asks the model to use the passage and make its entire
response yes or no. Exact instruction strings are in the predeclaration; the
original question and passage are preserved verbatim in both forms.

Both use the local native chat template, one user message, no system text and
no thinking override. Native rendered strings and exact token IDs are frozen
and compared with the product formatter before scores. Decoding is greedy with
eight generated tokens, an empty explicit stop list and the runtime's native
generation-config EOS handling. Accepted complete answers are `yes`/`yes.` or
`no`/`no.` according to the source boolean. There is no substring extraction.

The primary estimate is the model-specific mean of 20 case differences. Each
case equally averages the two fixed wordings' normalized exact-match changes.
The 95% percentile interval uses 1,000 paired resamples of **complete cases** with
seed 1729, keeping both wordings and the source/current pairing together. Case
order is explicit and stable. There are 20 declared sampling units and 40 answer
observations per condition, or 80 generated completions across source/current.

Per-wording metrics, all-wordings-correct cases, cases with any regression,
correctness consistency, normalized output changes, worst case, target
likelihood and cost are descriptive. Correctness consistency includes cases
where both answers are wrong. It does not establish truth or semantic agreement.
The two models share cases and are reported separately; they are not additional
independent samples. Fixed wordings and selected cases do not support general
prompt-, task- or model-population inference.

## Execution, restoration and failed observations

The imported policy is applied through the actual workspace proposal API. The
driver verifies that its effective values reach the executable parameters. The
v2 suite compares source and the same initial current overlay for both tasks,
while preserving that suite's initial state and RNG scopes.

After comparison, explicit undo must restore every loaded weight, gradient
flag/buffer and hook/training state and empty the overlay. One real application
and undo advance the fresh workspace revision to two and leave one inactive
transaction; an empty policy leaves revision/history unchanged. Source assets,
current and archived implementation, imported evidence and frozen plan are
rechecked after execution.

Completed task rows and available partial comparisons survive failure. A failed
reference has no successful aggregate or selected winner. Existing model-attempt
directories cannot be overwritten. Any correction requires an explicitly
separate attempt; failed or unfavorable observations must not silently become
fresh data for a rerun.

An abrupt process termination can prevent a final summary or restoration check.
Surviving start records and partial files remain incomplete evidence; they must
be retained and disclosed, and never interpreted as a completed comparison.

## Reproduction

Use separate cache, prior-attempt and new-output directories outside the source
repository. Model executions use separate processes; on a constrained host run
them serially. Hosted workers may execute independently only after the shared
zero-forward freeze, with an identical frozen plan on each worker. The CPU
reference uses float32 computation, two intra-op and inter-op threads,
deterministic algorithms and seed 1729. Actual environment versions and costs
are recorded in the resulting frozen plan and summaries.

```bash
python scripts/validate_linked_reference.py \
  --cache /absolute/path/reference-cache \
  --prior-attempt /absolute/path/assembled-generation-recovery-attempt03 \
  --output /absolute/path/new-linked-attempt \
  --freeze-only

python scripts/validate_linked_reference.py \
  --cache /absolute/path/reference-cache \
  --prior-attempt /absolute/path/assembled-generation-recovery-attempt03 \
  --output /absolute/path/new-linked-attempt \
  --execute-model smollm2

python scripts/validate_linked_reference.py \
  --cache /absolute/path/reference-cache \
  --prior-attempt /absolute/path/assembled-generation-recovery-attempt03 \
  --output /absolute/path/new-linked-attempt \
  --execute-model qwen2.5
```

`--download` explicitly permits missing pinned asset preparation. Ordinary
execution uses verified local files and does not retrieve a different model.

The assembled prior contains the shared attempt files at its root and each
worker's `MODEL/` result directory. Preserve the shared driver's original stdout
at `worker-provenance/shared-freeze.stdout.log`. Under each
`worker-provenance/MODEL/`, preserve the worker's original `frozen-plan.json`,
`executed-source-manifest.json`, complete `executed-source/` archive,
`recovery-declaration.json`, `recovery-freeze-observation.json` and
`freeze.stdout.log`. Preserve the shared `workflow-job-observation.json` at the
prior root and each worker's record under its `worker-provenance/MODEL/`
directory. No record is regenerated to make an assembly pass. This
layout is verified before any imported policy is frozen or executed. The
[prior assembler](../scripts/assemble_linked_prior.py) builds this layout from
the three original attempt03 artifacts without inference:

```bash
python scripts/assemble_linked_prior.py \
  --shared-artifact /absolute/path/prior-shared \
  --smollm2-artifact /absolute/path/prior-smollm2 \
  --qwen-artifact /absolute/path/prior-qwen2.5 \
  --run-id 48209898104 \
  --source-commit 901d7f7fbca4fcd449569fba24307d5eac7af77a \
  --output /absolute/path/assembled-generation-recovery-attempt03
```

Each input is a separately extracted original artifact, with its `attempt/`,
`operational/` and job observation intact. The output must be a new directory;
failed assemblies remain preserved and cannot be retried in place.

## Public raw artifacts and durable release copy

The hosted workflow produces three public original artifact ZIPs: one shared
freeze and one worker for each model. Their raw evidence includes attributed
benchmark text, rendered inputs, completions, sparse edits and the imported
prior records. Original Actions copies have **30-day retention**. The separate
release asset `neural_weight_lab-0.7.0-reference-evidence.zip` preserves those
three original ZIPs unchanged beyond that expiration while the release asset
remains available. Model weights and download caches are excluded.

BoolQ excerpts retain [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/)
attribution; [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
applies to ARC material within the imported prior records. Both linked models
use Apache-2.0. Artifact notices preserve source URLs, pinned revisions and the
changes introduced by instruction formatting and answer-label conversion.
The original source question and passage text is not silently rewritten.
Repository and source-package numerical evidence stays redacted; that
publication boundary is distinct from the separately attributed raw archive.

The outer archive contains `artifacts/<original-artifact-name>.zip`, the exact
`workflow-artifacts.json`, `archive-verification.json`, `README.md` and
`ATTRIBUTION.md`. Its metadata binds original ZIP and member paths, byte counts
and SHA-256 identities. Original inner notices remain unchanged; outer
attribution explains retention in the release copy.

The [workflow artifact manifest](evidence/v0.7.0-workflow-artifacts.json)
binds all three original ZIPs from run `48216061983`. Its exact file SHA-256 is
`c40d46b87329489523141292f8279c6c0fcdfd09cd9253feee421c40d0be016c`.

The four release assets are the wheel, source archive, evidence ZIP and
`SHA256SUMS.txt`. Verify a downloaded set with:

```bash
sha256sum --check SHA256SUMS.txt
```

To prepare a new release copy from the original downloaded ZIPs, after creating
and verifying the wheel/source checksums:

```bash
python scripts/archive_reference_artifacts.py \
  --manifest docs/evidence/v0.7.0-workflow-artifacts.json \
  --version 0.7.0 \
  --local-artifacts /absolute/path/original-linked-zips \
  --output dist/neural_weight_lab-0.7.0-reference-evidence.zip
```

This verifies and packages existing evidence without extraction, new inference,
fitting or outcome selection. The helper validates existing wheel/source
checksums before adding the outer archive's checksum.

## Publish a complete, bounded record without rerunning models

The [publication helper](../scripts/publish_linked_evidence.py) accepts the
original shared freeze and the two completed worker attempts. It verifies the
same source commit and workflow run, exact shared plan and observation bytes,
zero-forward stdout, all archived source/prior identities, actual paired answer
and case mappings, fixed policy metadata and complete state/RNG restoration.
Its checks read existing artifacts and do not execute inference or select an
outcome. A missing worker, partial report, failed restoration or contradictory
case total cannot produce a completed manifest.

```bash
python scripts/publish_linked_evidence.py publish \
  --attempt /absolute/path/shared-linked/attempt \
  --model-attempt smollm2=/absolute/path/smollm2-linked/attempt \
  --model-attempt qwen2.5=/absolute/path/qwen-linked/attempt \
  --output docs/evidence/v0.7.0-linked-reference-summary.json

python scripts/publish_linked_evidence.py verify \
  docs/evidence/v0.7.0-linked-reference-summary.json

python scripts/publish_linked_evidence.py reconstruct \
  docs/evidence/v0.7.0-linked-reference-summary.json \
  --output /absolute/path/reconstructed-redacted-linked-record.json
```

Every manifest and JSON sidecar is at most 96,000 bytes. Sidecars retain every
redacted numerical observation and provenance value without rounding or
discarding case rows. The manifest exposes the model-specific primary results
and hashes the exact parts and reconstructed canonical payload. Reconstruction
rejects missing, extra, reordered or modified parts and unsafe paths or symbolic
links. Existing artifacts cannot be overwritten.

The original scientific declaration, explicit source amendment, both recovery
declarations and every retained incomplete attempt02 sidecar are mandatory
dependencies. `verify_bundle()` also returns every required relative file path
so release archives can require all of them. The record preserves two separate
model estimates with 20 linked sampling units and 40 answers per condition; it
never treats wordings or models as extra independent source cases.

No result from this protocol establishes a general intelligence gain, universal
preservation, GPU-scale behavior or reproduction of a named external editing
method.
