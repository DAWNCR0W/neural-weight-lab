# v0.5 public model integration and controlled editing validation

The reference protocol separates three pretrained-checkpoint integration checks
from one fixed Qwen/ARC editing experiment. The executable driver is
[`validate_multimodel_reference.py`](../scripts/validate_multimodel_reference.py).
Its scientific choices were recorded before pretrained inference in the
[immutable predeclaration](evidence/v0.5.0-scientific-predeclaration.json).
The [source review](v0.5-research-sources.md) explains why actual generation,
conditional likelihood, finite-task accuracy, and model compatibility remain
separate claims.

## Frozen sources and execution

| Checkpoint | Pinned revision | Declared license | Declared integration tensor |
|---|---|---|---|
| `openai-community/gpt2` | `607a30d783dfa663caf39e06633721c8d4cfcd7e` | MIT | `ln_f.weight` |
| `HuggingFaceTB/SmolLM2-135M-Instruct` | `12fd25f77366fa6b3b4b768ec3050bf629380bac` | Apache-2.0 | `model.norm.weight` |
| `Qwen/Qwen2.5-0.5B-Instruct` | `7ae557604adf67be50417f59c2c2f167def9a775` | Apache-2.0 | `model.norm.weight` |

The corresponding official sources are
[GPT-2](https://huggingface.co/openai-community/gpt2/tree/607a30d783dfa663caf39e06633721c8d4cfcd7e),
[SmolLM2](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac),
and [Qwen2.5](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775).
Every loaded source file has a pinned byte count and SHA-256. The Qwen BF16 weight
file is 988,097,824 bytes and matches its official LFS SHA-256
`fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe`.
Models and raw ARC text are not redistributed in this repository.

Each model runs in a separate process with CPU float32 computation, two intra-op
threads, two inter-op threads, deterministic algorithms, and seed 1729. The
reference explicitly raises the runtime parameter cap to 600 million and sets
the partial known-buffer planning budget to 4,096 MiB. These settings are not a
measured peak-memory guarantee. The normal application's default caps remain
separate and visible in compatibility reports.

All inputs, file identities, implementation hashes, package versions, and
scientific settings are written before inference. Re-executing a frozen run
requires exact agreement with that record. Every output is created exclusively;
earlier reports are not overwritten.

## Integration contract

For each pinned checkpoint, the driver:

1. Collects metadata-only compatibility before loading, then invokes the public
   `runtime.verify()` execution check.
2. Scores two fixed authored continuations and generates at most 16 tokens from
   the same completion prompt. If the official tokenizer contains a chat
   template, it also runs one fixed chat instruction through that exact template.
3. Computes autograd sensitivity at coordinate zero of the declared final norm,
   comparing the first-order approximation with an actual temporary change.
4. Applies a requested `+0.02` edit through the workspace, measures the actual
   storage-dtype-rounded value in the executable parameter, then undoes it.
5. Compares all state-dict values, gradient identities/contents and flags, module
   training states and hooks, source bytes, scores, overlay, and revision history.

The explicit edit and undo intentionally create revisions 1 and 2; temporary
analysis creates no transaction. Successful restoration means the original
weights and scores return exactly within that process, with an empty active
overlay and the expected undo history. It does not claim that revision numbers
were reset or that cross-platform floating-point results are bitwise identical.

These are authored software integration examples with unknown pretraining
overlap. The arbitrary coordinate edit is not an optimization and may lower the
measured score. A model producing a fluent example does not establish an accuracy
benchmark.

## Completed three-model integration

The [final integration record](evidence/v0.5.0-multimodel-summary.json) contains
the complete three source-bound reports. Every model passed the public execution
check, generation/scoring, finite nonzero gradient, exact edit propagation,
temporary-analysis restoration, undo, source-file verification, and within-run
score restoration checks.

| Model | Executable parameters | Storage / computation | Effective coordinate change | Two-example mean score change |
|---|---:|---|---:|---:|
| GPT-2 | 124,439,808 | F32 / float32 | +0.01999998093 | -0.00002849102 |
| SmolLM2-135M-Instruct | 134,515,008 | BF16 / float32 | +0.0234375 | -0.00013792515 |
| Qwen2.5-0.5B-Instruct | 494,032,768 | BF16 / float32 | +0.03125 | -0.00003039837 |

All three arbitrary positive coordinate changes lowered the declared two-input
mean target-token score. The requested change was always +0.02; storage rounding
explains why the effective displacements differ. These negative outcomes remain
part of the evidence. The first-prompt autograd prediction errors were
approximately 4.383e-6, 3.927e-7, and 6.472e-7 respectively; these local
observations do not bound prediction error for other edits.

For the exact chat instruction `Name one material that can be recycled. Answer
with one word.`, the saved outputs are:

| Model | Actual decoded completion |
|---|---|
| GPT-2 | Not run: the pinned tokenizer has no chat template |
| SmolLM2 | `One material that can be recycled is plastic.` |
| Qwen2.5 | `Plastic.` |

The SmolLM2 output does not obey the one-word instruction. No favorable substring
was extracted and no instruction-following benchmark score was inferred from
these single examples. The raw-completion prompt and its actual 16-token outputs
are also retained in the JSON record.

| Model | Measured execution block | Process peak RSS |
|---|---:|---:|
| GPT-2 | 13.67 s | 1,672,638,464 bytes (1.56 GiB) |
| SmolLM2 | 9.32 s | 1,350,868,992 bytes (1.26 GiB) |
| Qwen2.5 | 26.17 s | 3,643,162,624 bytes (3.39 GiB) |

These are individual CPU process observations, including load and integration
checks but excluding initial/final file-pin verification. They are not a
controlled speed or memory benchmark. No GPU was available. The metadata status
changed from `ready_to_load` to `loaded`; the initial explicit execution check is
recorded separately, including its checked revision. An undo advances the
workspace revision, so it does not silently reuse a previous revision's check.

## Initial failure retained

The [first attempt record](evidence/v0.5.0-multimodel-attempt01-summary.json)
preserves the original GPT-2 and SmolLM2 reports and the failed Qwen report, with
the size and SHA-256 of each original report. GPT-2 and SmolLM2 completed. Qwen's
151,936 by 896 embedding has 136,134,656 values, exceeding the tensor browser's
100-million-element full-materialization boundary. The old synchronization
path attempted to materialize that tensor and failed during initial execution
verification, before any Qwen forward result or final ARC score.

This is a real checkpoint compatibility defect, not a failed ability-improvement
hypothesis. The corrective implementation transfers bounded workspace chunks
into the already allocated execution model. It does not relax the tensor
materialization boundary, offload the full model, or establish GPU-scale loading.
Repeating the identical protocol after the correction adds no independent
scientific samples. Earlier source-bound results remain historical records.
The first attempt's code hashes identify an intermediate, uncommitted working
tree; its exact implementation bytes were not archived before the correction.
Those hashes alone cannot reconstruct that intermediate implementation or be
treated as a published Git revision. The final attempt archived the executed
source files before inference, and its implementation hashes match the released
files. For GPT-2 and SmolLM2, all recorded scientific scores, generated text,
sensitivities, and state-dict hashes are exactly equal between the two attempts.

## Qwen editing protocol

The dataset is pinned
[`allenai/ai2_arc`](https://huggingface.co/datasets/allenai/ai2_arc/tree/210d026faf9955653af8916fad021475a3f00453),
revision `210d026faf9955653af8916fad021475a3f00453`, configuration `ARC-Easy`,
CC-BY-SA-4.0, attributed to Clark et al. (2018). The three original Parquet files
are checked against their immutable hashes.

Before selection, the protocol excludes all 176 source IDs recorded in the
v0.3 ARC and v0.4 replication studies: 36 train IDs, 12 validation IDs, and 128
test IDs. Seed 5029 selects the first IDs ordered by the SHA-256 of
`seed:source_id`, then source ID. It selects 12 train examples, four validation
audit examples, and 32 test examples. It rejects exact normalized-text or token
context collisions without replacement. The selected test dataset hash is
`f5e58d59b0173792cc1818ca322bba427c528a256cf95673632c6002dcce0af6`.

The fixed two-step campaign edits `model.norm.weight`. Each step uses two target
examples and two separate gate examples; four other train examples are preserved.
The maximum requested step is 0.05, at most 64 coordinates per step are proposed,
and at most four backtracks are allowed. Per-example preservation, step gate,
cumulative preservation, previous-target, and final-audit maximum drops are 0.01
in mean target-token log probability. These are finite-sample score gates, not
preservation of every capability.

Three conditions are fixed before any final test score:

- The unchanged source model.
- The one accepted campaign policy, or the unchanged source if it is rejected.
- One sign-randomized control using the accepted support and effective coordinate
  magnitudes. Only exactly representable sign reversals are permitted. Seed 6221
  supplies the signs; if the draw equals the policy, the first reversible sign
  is flipped. If none can be reversed, the identical control is explicitly
  reported. If the policy is rejected, the control is also the zero change.

Every control displacement has exactly the same magnitude as its corresponding
policy displacement, so their effective L2 norms match exactly. The control
shares learned support and magnitudes. It is not an independent isotropic random
direction, an independently optimized competing editor, or a population of
random controls.

After fixing both candidates, the driver measures descriptive target,
preservation, gate, and audit scores on the 16 already observed campaign inputs.
Those repeated scores cannot select or revise a candidate and are not called a
new holdout. It then evaluates the three fixed conditions on all 32 test
questions. The primary score uses summed conditional candidate log likelihood;
character- and token-normalized results are retained as secondary diagnostics.
Paired question bootstrap intervals use 1,000 resamples with seed 1729. A
degenerate zero interval on unchanged answers does not prove absence of effects
on other inputs or larger populations.

No winning condition is selected or applied to the workspace. No test outcome
can change the seed, questions, tensor, step size, acceptance criteria, control,
or scoring normalization. Literal separation from known earlier experiments does
not detect paraphrases, unrecorded external evaluation, or model pretraining
contamination.

## Completed Qwen editing experiment

The [final Qwen/ARC record](evidence/v0.5.0-qwen-arc-summary.json) completed with
all 32 predeclared test questions and all three fixed conditions. One of the two
campaign steps was accepted, leaving one effective coordinate change. Its L2
norm was exactly 0.01348876953125. The control's initial seeded sign draw matched
the policy, so the predeclared first-reversible-coordinate rule produced the
opposite sign at that coordinate with exactly the same effective norm. No new
seed, coordinate, or candidate was selected after viewing final test results.

The experiment found no accuracy improvement:

| Scoring rule | Unchanged source | Campaign policy | Matched control |
|---|---:|---:|---:|
| Sum of candidate-token log likelihoods, primary | 23/32 (71.875%) | 23/32 (71.875%) | 23/32 (71.875%) |
| Character-normalized likelihood, secondary | 25/32 (78.125%) | 25/32 (78.125%) | 25/32 (78.125%) |
| Token-normalized likelihood, secondary | 23/32 (71.875%) | 23/32 (71.875%) | 23/32 (71.875%) |

Neither edited condition changed any predicted answer under any of the three
scoring rules. Primary paired accuracy differences were zero percentage points,
with bootstrap intervals of [0, 0]. This interval is degenerate because every
observed answer difference is zero; it does not establish zero population
uncertainty or prove that other inputs are unaffected.

The summed-likelihood gold margin is the correct choice's score minus the best
incorrect choice's score. Its baseline mean was 2.12979256. Small score changes
were observed without changing the selected answers:

| Paired contrast | Mean gold-margin change | Paired 95% question-bootstrap interval | Worst individual question change |
|---|---:|---|---:|
| Policy minus unchanged source | +0.00012232 | [-0.00129878, +0.00154313] | -0.00844955 |
| Control minus unchanged source | -0.00012057 | [-0.00154071, +0.00129989] | -0.01399231 |
| Policy minus control | +0.00024289 | [-0.00259868, +0.00308384] | -0.01689625 |

All three intervals include zero. Character-normalized mean gold-margin change
for the policy was approximately +0.00000321; token-normalized change was
-0.00010693. The primary scoring rule remains the predeclared sum rule. These
small, normalization-dependent changes do not establish an ability gain or a
general advantage over a population of random edits.

On the 16 already observed campaign inputs, the policy's mean target-token
score change was +0.00038848. The four preservation examples had mean change
-0.00019246 and worst individual change -0.00069427. The four final-audit
examples had mean change +0.00084475 and worst individual change -0.00049996.
These are descriptive scores on reused campaign cohorts, including negative
changes. Passing their declared 0.01 drop bounds does not establish preservation
outside those finite examples, and the audit cohort is not an additional fresh
test set.

All loaded state-dict values, gradient identities/contents, module flags and
hooks, workspace revision, overlay, and history were restored. No candidate was
applied and no winner was selected. Exact normalized-prompt and Qwen-token
overlap with the recorded prior inputs was zero; campaign and test token
contexts were disjoint. Source assets, all 11 bound implementation files, and
the original scientific predeclaration remained unchanged. The final attempt's
scientific protocol and environment match the first attempt's frozen choices.

The editing execution block took 261.86 seconds with a process peak RSS of
3,717,394,432 bytes (3.46 GiB), under the same CPU settings as the integration
checks. This is one run's resource observation, not a controlled performance
benchmark. The result supports execution and restoration of this specific
controlled study on this checkpoint; broader editing effectiveness remains
unestablished.

## Reproduction

Use a fresh environment with the research dependencies and PyArrow; the evidence
records identify the exact package versions used. Keep the cache and raw output
directories separate from each other and outside the repository. The script
does not download unless `--download` is supplied.

```bash
python -m pip install -e ".[research]" pyarrow

python scripts/validate_multimodel_reference.py \
  --cache /path/to/reference-cache --output /path/to/new-gpt2-run \
  --model gpt2 --download --freeze-only
python scripts/validate_multimodel_reference.py \
  --cache /path/to/reference-cache --output /path/to/new-gpt2-run \
  --model gpt2 --execute-frozen
```

Run separate invocations with `--model smollm2` and `--model qwen2.5`, each with a
new output directory. For the controlled Qwen study, use `--model qwen2.5 --task
editing` in both the freeze and execution commands. Include `--download` during
freezing when the pinned ARC files are not already present.

The raw editing directory contains the frozen plan, candidate definitions,
campaign result, cohort diagnostics, per-condition results, and final summary.
It can contain licensed ARC text and an applicable patch, so it stays outside
the repository. The public summary removes question/answer strings and patch
coordinates while keeping IDs, numeric outcomes, selection rules, source
identities, and restoration evidence. Incomplete runs retain their failure
record and any completed condition files; they are not promoted to completed
studies.
