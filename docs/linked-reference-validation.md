# Fixed-instruction linked-case reference protocol

This v0.7 protocol measures a previously constructed sparse edit on **20 new
BoolQ source cases under two fixed instruction wordings**. The original question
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
of pretraining contamination.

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
layout is verified before any imported policy is frozen or executed.

Raw workflow evidence, including attributed benchmark text, completions and
sparse edits, is publicly downloadable under the hosted workflow's stated
30-day retention. Repository publication remains redacted. Download caches
and model weights are excluded from those raw workflow artifacts.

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
