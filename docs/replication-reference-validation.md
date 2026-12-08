# Six-condition ARC campaign replication

On **2026-12-08**, all six frozen conditions completed on the actual **SmolLM2-135M-Instruct checkpoint with 134,515,008 parameters**. Baseline summed-likelihood accuracy was **34/64 (53.125%)**. Two conditions reached 35/64 and four stayed at 34/64, giving an equal-weight mean change of **+0.5208 percentage points**. That change comes entirely from **one unique question** becoming correct in two conditions. The shared-question 95% bootstrap interval is **[0, +1.5625] percentage points**, which includes zero. This is a small observed effect, not evidence of general intelligence improvement or universal preservation.

The protocol evaluates three prespecified data selections and two prespecified tensor locations on the same 64-question ARC-Easy holdout. Each condition starts from the same pretrained model and produces one measured editing policy. The independent evaluation unit remains a question; six conditions do not turn 64 shared questions into 384 independent observations.

The implementation is [replication.py](../neural_weight_lab/replication.py), the executable protocol is [validate_replication_reference.py](../scripts/validate_replication_reference.py), and the detailed contract is [replication.md](replication.md). The public numerical record is [v0.4.0-replication-summary.json](evidence/v0.4.0-replication-summary.json). Raw question text, choices and complete local reports are kept outside the repository. No checkpoint weight values are published.

## Observed outcomes and limitations

All six final candidate policies passed the declared campaign gates. Ten of twelve attempted steps were accepted. The table preserves every condition; `final norm` means `model.norm.weight`, and `last-block norm` means `model.layers.29.post_attention_layernorm.weight`.

| Seed / tensor | Accepted steps | Candidate coordinates | Sum correct | Mean target score delta | Worst preservation delta | Worst final-audit delta |
|---|---:|---:|---:|---:|---:|---:|
| 1729 / final norm | 1/2 | 4 | 34/64 | +0.002250 | -0.003412 | -0.000769 |
| 1729 / last-block norm | 2/2 | 53 | 35/64 | +0.026096 | -0.000248 | +0.001829 |
| 2718 / final norm | 1/2 | 1 | 34/64 | **-0.000242** | -0.001719 | -0.001737 |
| 2718 / last-block norm | 2/2 | 7 | 34/64 | +0.001436 | -0.002715 | -0.001399 |
| 3141 / final norm | 2/2 | 9 | 35/64 | +0.006047 | -0.000605 | -0.000436 |
| 3141 / last-block norm | 2/2 | 5 | 34/64 | +0.001031 | -0.002938 | -0.000360 |

Score deltas are changes in mean target-token log probability, in natural-log units, not accuracy percentages. The target summary covers all planned targets, including a step whose proposal was rejected. Consequently, a campaign can satisfy the gates on accepted steps and still have a small negative mean over all planned targets, as the seed-2718 final-norm condition demonstrates. Protecting previously **acquired** targets is not a guarantee that every rejected or future target improves.

Both primary-accuracy wins concern `Mercury_7013370`. There are no primary-accuracy losses in this sample. The seed-1729 last-block condition also changes one incorrect choice into another incorrect choice, so it has two prediction flips but only one additional correct answer. The other gain condition has one flip. The new sample contains 64 four-choice questions, giving 25% expected accuracy for uniform independent guessing; this descriptive reference is not a significance test.

All six conditions leave **character-normalized accuracy at 36/64 (56.25%)** and **token-normalized accuracy at 29/64 (45.3125%)**, with no prediction flips for either diagnostic. The mean summed gold-margin change across fixed conditions is approximately `+0.00004249`; individual cells have both positive and negative margin changes. These diagnostics were not used to select a candidate, tensor or normalization.

Small negative preservation, audit and prior-target changes remain visible even though every policy passed its finite tolerance. The largest observed preservation-example loss is about `0.003412`, the largest final-audit-example loss about `0.001737`, and the largest previous-target loss from its acquisition score about `0.003295`. They are below the predeclared `0.01` limits. Passing those limits does not mean zero loss, and four audit questions per condition cannot establish preservation of other abilities.

The fixed-cell mean corresponds to 53.6458% average accuracy across the six policies, not the accuracy of an ensemble or a single deployed model. Only one question supplies a nonzero per-question primary delta, equal to `2/6`. The 64 public per-question mean deltas allow the primary bootstrap calculation to be checked without publishing question text. An independent NumPy resampling calculation reproduced the recorded interval. The interval includes zero, and its conditional assumptions do not cover future seeds, tensor choices, models, question families or adaptive follow-up studies. No winning condition was selected or applied.

### Execution and restoration evidence

This was one execution of the frozen protocol, with no failures, replacement samples or retuning. It took **373.26 seconds** including source verification, loading, all campaigns, seven common multiple-choice measurements and restoration checks. Peak process RSS was **1,500,635,136 bytes (about 1.398 GiB)** with two CPU threads. These are observations on the recorded environment, not projected requirements for other models.

The full loaded state-dict hash before and after was identical: `47914e2ddcf3f216ae1293054f1605c26eadc34115e32eb9054c16404f6ad3a8`. All eleven source-file hashes were verified unchanged. Workspace revision stayed at zero, with zero transactions created and no applied policy. Gradient flags and buffers were preserved. Relevant code and dependency versions still matched the frozen identity at completion.

The public summary has SHA-256 `948347b99d7866200530689ff2ccc1d33c42bad3d3a297ed98f70ba74f489e38`. It records exact per-cell thresholds, source IDs, prior-data reuse, numeric outcomes, timing and restoration. The local raw-evidence hashes are retained within that summary.

## Prespecified sources and cells

The model is the same pinned [SmolLM2-135M-Instruct checkpoint](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/blob/12fd25f77366fa6b3b4b768ec3050bf629380bac/README.md) used in v0.3. The dataset is the pinned [AI2 ARC release](https://huggingface.co/datasets/allenai/ai2_arc/blob/210d026faf9955653af8916fad021475a3f00453/README.md), introduced by [Clark et al. (2018)](https://arxiv.org/abs/1803.05457). The model card declares Apache-2.0 and the dataset card declares CC-BY-SA-4.0.

| Source | Fixed revision | Checks |
|---|---|---|
| `HuggingFaceTB/SmolLM2-135M-Instruct` | `12fd25f77366fa6b3b4b768ec3050bf629380bac` | Eight allowlisted configuration, tokenizer and SafeTensors files; pinned lengths and SHA-256 hashes |
| `allenai/ai2_arc`, `ARC-Easy` | `210d026faf9955653af8916fad021475a3f00453` | Three official train/validation/test Parquet files; pinned lengths and SHA-256 hashes |
| Prior local evaluation record | `docs/evidence/v0.3.0-arc-summary.json` | File hash, experiment hash and exact previously evaluated IDs |

All eleven source files are checked before parsing/loading and after execution. Source subdirectories must contain exactly the allowlisted regular, non-symlink entries; unexpected checkpoint indexes, tokenizer overrides or additional shards cause failure. Reproduction is offline by default. `--download` permits only the fixed source URLs already associated with exact byte counts and hashes.

The frozen experiment hash is `2f63701544dd19a5fad541594e9964c921f4ea9137da3ff2735c2ae186e0635c`; the canonical replication plan hash is `389f8431509afd79e075d3fa56e9915ca60a09ecd89ac64f2b413a7386993f56`. They were saved before model scores were observed. The reference binds the actual implementation files and dependency versions; model, data and protocol choices are not selected after seeing test results.

| Cell | Selection seed | Tensor used by both campaign steps |
|---|---:|---|
| `seed-1729-tensor-1` | 1729 | `model.norm.weight` |
| `seed-1729-tensor-2` | 1729 | `model.layers.29.post_attention_layernorm.weight` |
| `seed-2718-tensor-1` | 2718 | `model.norm.weight` |
| `seed-2718-tensor-2` | 2718 | `model.layers.29.post_attention_layernorm.weight` |
| `seed-3141-tensor-1` | 3141 | `model.norm.weight` |
| `seed-3141-tensor-2` | 3141 | `model.layers.29.post_attention_layernorm.weight` |

Each tensor has 576 values. The locations were chosen by architecture: the final model normalization and the final block's post-attention normalization. The three seeds select different campaign data; they are not three pretrained-model seeds or stochastic optimization replications. Both tensor conditions for one seed use exactly the same data. Across the three seeds this selected set has 48 unique campaign/audit prompts and 96 uses; there is no exact normalized overlap between different seeds in this selection.

For each seed, the importer ranks IDs by ascending SHA-256 of UTF-8 `seed:source_id`, then by source ID. Twelve train rows and four validation rows receive fixed roles:

| Role | Official partition | Positions | Count per seed |
|---|---|---|---:|
| First target set | Train, 2,251 total | 1–2 | 2 |
| First step gate | Train | 3–4 | 2 |
| Second target set | Train | 5–6 | 2 |
| Second step gate | Train | 7–8 | 2 |
| Preservation set | Train | 9–12 | 4 |
| Final campaign audit | Validation, 570 total | 1–4 | 4 |

The original correct candidate is the target continuation. Step gates and previous-target constraints are selection data. The final audit is read after that cell's frozen sequence, and a rejected proposal is not retried against the audit. Both seed-1729 cells explicitly reuse the four validation audit questions previously evaluated in v0.3. Sharing and prior observation are disclosed instead of calling those audit inputs fresh independent validation.

## A fresh common test subset within the recorded history

The 64 test IDs from the v0.3 experiment are excluded **before selection**, leaving 2,312 of the official 2,376 ARC-Easy test rows eligible. The new common sample consists of the first 64 IDs ranked by ascending SHA-256 of UTF-8 `8675309:source_id`, then by source ID. The previous ID list, its hash and the new selected IDs are published in the JSON summary.

The exclusion-list hash is `5f5c003e9d6bcf20bc822061c271139671172016b374d2776a716a8d1ef173d0`; the new dataset hash is `6b765d879badf77e0b375e2c44d1ec974e50c97d74dfc7801c8209a68aa9ca9d`. Exact normalized and actual tokenized context overlap with the known prior test set is checked before scoring. Evaluation contexts are also checked against every campaign cohort. A collision, context overflow, malformed candidate or token alias fails the run without selecting a replacement question.

This freshness claim is limited to the recorded v0.3 test IDs and exact input comparisons. It does not establish absence of semantic paraphrases, model pretraining contamination, other users' evaluations or undocumented earlier use. The experiment design itself builds on earlier development and evidence; one new subset does not remove all adaptive research decisions.

## Frozen intervention and measurement

The campaign thresholds match the v0.3 experiment:

| Setting | Value |
|---|---:|
| Steps per cell | 2 |
| Maximum selected coordinates per step | 64 |
| Requested L2 trust radius | 0.02 |
| Maximum backtracks | 4 |
| Required mean target gain | Strictly greater than 0 |
| Maximum worst example/group local preservation drop | 0.01 |
| Maximum worst example/group step-gate drop | 0.01 |
| Maximum cumulative preservation drop | 0.01 |
| Maximum prior-target drop from acquisition score | 0.01 |
| Maximum worst example/group final audit drop | 0.01 |
| Protect earlier accepted targets | Yes |

All six proposals are generated and restored before any common multiple-choice outcome is measured. The baseline is scored once. Each accepted proposal is then measured in a temporary loaded-tensor context and restored before the next condition. A rejected campaign keeps the baseline policy, receives zero effect and remains in the six-cell mean. No best cell is chosen or applied, and no workspace transaction is created. Any failed or cancelled cell withholds the overall aggregate.

The literal evaluation prompt is `Question: {question}\nAnswer:` followed by one ASCII space and an unmodified original choice. Full candidate conditional log-likelihood is computed with joint context/continuation tokenization, without chat templates, few-shot examples, answer-label-only scoring or free generation. Summed likelihood determines the primary accuracy. Character-normalized and token-normalized likelihoods are additional descriptive outcomes. This is a specified local ARC subset protocol, not a full official leaderboard evaluation.

For every question, the runner averages the six policy-minus-baseline accuracy deltas. It averages those 64 question values for the primary estimate and resamples **64 shared question indices** for the 95% percentile bootstrap, with 1,000 resamples and seed 1729. The interval is conditional on these six cells. It does not estimate uncertainty across future seed/tensor/model populations, justify selecting one cell, or correct for every earlier adaptive research decision. Per-cell effects, alternative normalizations and score margins remain descriptive.

## Reproduce the frozen protocol

Use a research environment with PyTorch, Transformers, NumPy, SafeTensors and PyArrow. The evidence records their actual versions. Place the cache and raw output outside this repository:

```bash
python scripts/validate_replication_reference.py \
  --cache /path/to/pinned-cache \
  --output /path/to/new-replication-output \
  --freeze-only

python scripts/validate_replication_reference.py \
  --cache /path/to/pinned-cache \
  --output /path/to/new-replication-output \
  --execute-frozen
```

Add `--download` to the first command only when fixed allowlisted assets are missing. Omitting both mode flags freezes and executes once in a new directory. The separate mode verifies that source selection, code and dependency versions still match the saved plan before inference. A directory with an execution marker, partial result, failure record or completed output cannot be executed again. Use a distinct directory for an explicitly documented reproduction; do not erase a failed attempt or select a different sample after seeing an outcome.

Execution uses CPU float32, two intra-operation threads, two inter-operation threads, a fixed Torch seed of 1729 and deterministic algorithms. Source parameters are stored in BF16. The runtime parameter limit is 150,000,000, and the known-buffer planning budget is 2,048 MiB; neither is a claim that actual process peak memory is bounded by that estimate. Source files remain unchanged. Every loaded state-dict tensor is hashed before and after execution without keeping a second full model copy.

The [focused tests](../tests/test_replication.py) cover actual demo execution and overlays, proposal/evaluation ordering, independent restoration, rejected-policy inclusion, pre-existing gradients, cancellation during an active intervention, token leakage, memory/report limits, incomplete evidence, correct shared-question bootstrap arithmetic, frozen-code binding and exclusion of previously evaluated test IDs.

The rationale for reporting uncertainty and adaptive holdout reuse is linked in [replication.md](replication.md). This experiment is a bounded software and small-model validation step toward the roadmap; it cannot establish universal scalar-weight meanings, arbitrary-edit outcome prediction or ability preservation beyond the measured inputs.
