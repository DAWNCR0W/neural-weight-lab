# Pinned ARC-Easy reference validation

On 2026-12-08 this v0.3.0 experiment ran the actual **HuggingFaceTB/SmolLM2-135M-Instruct** checkpoint and a fixed **64-question ARC-Easy test subset**. One of two attempted edits passed the declared gates; the accepted edit changed four stored coordinates. **None of the three reported test accuracies improved.** This is a small reproducible integration experiment, not a full ARC leaderboard result or a demonstration that a model acquired general intelligence.

The reproduction program is [scripts/validate_arc_reference.py](../scripts/validate_arc_reference.py). The public aggregate evidence is [v0.3.0-arc-summary.json](evidence/v0.3.0-arc-summary.json). Full question text, choices, candidate scores and the local weight proposal remain in the external raw-output directory; no ARC question text or model weights are included in this repository.

## Fixed sources and data roles

The [official pinned model card](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/blob/12fd25f77366fa6b3b4b768ec3050bf629380bac/README.md) declares Apache-2.0. The [official pinned ARC card](https://huggingface.co/datasets/allenai/ai2_arc/blob/210d026faf9955653af8916fad021475a3f00453/README.md) declares CC-BY-SA-4.0 and describes the original train, validation and test partitions. ARC is the science-question dataset introduced by [Clark et al. (2018)](https://arxiv.org/abs/1803.05457).

| Source | Fixed revision | Used files |
|---|---|---|
| `HuggingFaceTB/SmolLM2-135M-Instruct` | `12fd25f77366fa6b3b4b768ec3050bf629380bac` | Eight allowlisted config/tokenizer/safetensors files |
| `allenai/ai2_arc`, `ARC-Easy` | `210d026faf9955653af8916fad021475a3f00453` | The official train, validation and test Parquet files |

The model weight file has 269,060,552 bytes and SHA-256 `5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c`. All eight model files and all three dataset files have hardcoded byte counts and SHA-256 digests in the script. Every file is checked before Parquet parsing or model loading and again after the experiment. The small model files were also checked against Git blob IDs from the pinned official model API. The model never loads remote code, pickle checkpoints or `training_args.bin`.

The pinned source subdirectories must contain exactly their allowlisted entries. Extra checkpoint indexes, weight shards or tokenizer files cause failure even if the eight expected model files are intact. Symlink source directories and entries are rejected. These layout checks run before loading and after restoration, preventing an unpinned extra file from overriding the verified checkpoint.

Selection ranks the source IDs in each official partition by ascending SHA-256 of UTF-8 `1729:source_id`, then by source ID. No score, model output, question length or correctness outcome selects examples. The first 12 training examples are assigned in this fixed order:

| Role | Official source | Selected positions | Examples |
|---|---|---|---:|
| Step 1 targets | Train, 2,251 total | 1–2 | 2 |
| Step 1 acceptance gate | Train | 3–4 | 2 |
| Step 2 targets | Train | 5–6 | 2 |
| Step 2 acceptance gate | Train | 7–8 | 2 |
| Shared preservation inputs | Train | 9–12 | 4 |
| One final campaign audit | Validation, 570 total | 1–4 | 4 |
| External task comparison | Test, 2,376 total | 1–64 | 64 |

The selected source IDs are published in the JSON summary. Normalized prompt separation and actual token-sequence separation are checked across all 80 inputs before scoring. Actual candidate-token aliases and context overflow cause failure; the script does not silently replace examples or truncate questions. This check does not establish semantic independence or absence from model pretraining. Pretraining overlap is unknown.

### Pre-inference correction retained in the record

The first invocation stopped during dataset validation, before loading the model or measuring any outcome. The initial validator case-folded candidate strings. Official source ID `Mercury_400752` contains distinct genotype labels that differ by capitalization, so that rule rejected legitimate scientific choices.

The validator now rejects exact duplicate strings while preserving scientific case and Unicode symbols. It still rejects candidates that produce identical actual token sequences. Authored unit/exponent regressions and a real local HF-model test cover this distinction. The original source files, seed, all 80 selected IDs and every campaign threshold were retained. The failed invocation and the correction record are preserved in the local raw evidence; no alternate sample was selected to obtain a favorable result.

## Frozen intervention and measurement protocol

Before any model inference the program writes the full canonical plan, source identities, code hashes and selected inputs to an exclusively created `frozen-plan.json`. The campaign plan SHA-256 is `706620b516e982f6165c193b1140c7f0bd6cd30f6e5619a568602ac3a483d6f0`. Its settings are:

| Setting | Fixed value |
|---|---:|
| Ordered editing steps | 2 |
| Tensor for both steps | `model.norm.weight` |
| Maximum selected coordinates per step | 64 |
| Requested L2 trust radius | 0.02 |
| Maximum backtracks | 4 |
| Required mean target gain | Strictly greater than 0 |
| Maximum individual/group local preservation loss | 0.01 |
| Maximum individual/group step-gate loss | 0.01 |
| Maximum accumulated preservation loss from initial model | 0.01 |
| Maximum prior-target loss from acquisition score | 0.01 |
| Maximum individual/group final audit loss | 0.01 |
| Preserve earlier accepted targets in later steps | Yes |

Campaign scores are **mean log-probabilities of separately tokenized target continuations**. The original correct candidate is the target. Gradient selection and any backtracking use training targets and preservation inputs. Each step gate evaluates one chosen proposal without another retry against that gate. Within each invocation the final validation audit is read only after the sequence is fixed; its result does not trigger campaign tuning. A rejected campaign produces no applied change.

The task evaluation uses **jointly tokenized conditional log-likelihood of each full candidate**. The literal format is `Question: {question}\nAnswer:` followed by one ASCII space and the original candidate. There are no few-shot examples, chat templates, answer-label-only predictions or free generation. All three normalizations are measured:

| Normalization | Denominator | Declared role |
|---|---|---|
| `sum` | None | Primary |
| `char` | Unicode code points in the exact submitted continuation, including its leading space | Additional diagnostic |
| `token` | Actual jointly encoded continuation token count | Additional diagnostic |

The character metric is not labeled official harness `acc_norm`. Exact ties choose the lowest original index and remain visible in the evidence. A fixed seed of 1729 and 1,000 paired bootstrap resamples describe changes on these 64 examples. These are finite-sample uncertainty estimates, not assurances about other tasks or edits.

Only an accepted final proposal is applied to an in-memory workspace for the test comparison. The source checkpoint baseline is then scored under temporary restoration, the edited model is scored, and the proposal is undone in `finally`. Original bytes, workspace overlay and the loaded edited tensor are checked after cleanup. The temporary transaction advances the workspace revision; the program does not claim that undo erases its history.

## Observed results

The current English-code experiment identity is `f5dbc4cd88332d6853956dbdd95ab51bd23f26a4a5c995d6f270afffe265cb22`. The preceding guarded-code verification had identity `194404b8dc8f34709edef5c2027ff007356cdb7a62bf42fa0ba50b82db3e3268`. The earlier successful invocation has identity `6bfc49e8104fc427424661ccc112709acf72f2445ed0aaa467ca595d0d21a089`. No settings or selected examples changed after any model result was measured.

After the first successful measurement, a final verification invocation repeated exactly the same frozen plan against the release code. The intervening changes add cache-directory guards and reject invalid executable parameter aliases; they do not alter the source data, selection, scoring protocol or campaign settings. Every baseline/current candidate score, prediction and per-example difference was identical between the two successful invocations, and the campaign decisions also matched. This repeat reused the same four audit inputs and 64 test questions. It verifies the engineering changes on the same sample and is **not additional independent holdout evidence**. Earlier local raw outputs and the pre-inference failure remain intact; results are not pooled into a larger sample. The public aggregate JSON is a byte-for-byte copy of the final invocation's actual summary.

The repository language revision on 2026-12-08 required one further actual run because the runtime file hash changed. The synthetic demo corpus was translated, while the pretrained model, ARC files, selected IDs, frozen plan and scoring algorithms remained unchanged. Every scientific numerical result and campaign decision matched the preceding run. The current JSON and cost table come from this English-code invocation, not from substituted hashes. This is another verification of the same samples, with no additional independent holdout evidence. See the [history and provenance record](history-and-language.md).

### Candidate selection and final audit

| Attempt | Local target mean gain | Worst step-gate change | Outcome |
|---|---:|---:|---|
| Step 1 | +0.015422344 | -0.029325008 | Rejected: the 0.01 step-gate loss limit was exceeded; no retry |
| Step 2 | +0.004023314 | -0.000043869 | Accepted |

The accepted proposal changed **four** BF16-stored coordinates, with an actual L2 displacement of **0.015625** within the requested 0.02 radius. It was then evaluated on the reserved final validation audit and passed its fixed tolerance. Passing a tolerance permits small measured losses; it does not mean that all observed scores increased:

| Final candidate measurement | Mean change | Worst individual change |
|---|---:|---:|
| All four planned target examples | +0.002250016 | -0.000604391 |
| Four training preservation examples | -0.001264393 | -0.003412247 |
| Four final validation audit examples | +0.000706494 | -0.000768661 |

Only one edit was acquired. Consequently, this particular run does **not** supply a measurement of forgetting after a second accepted edit; backward transfer is correctly reported as `null`, with zero eligible prior steps. Controlled multi-step regression tests cover that logic separately.

### Fixed external test subset

| Candidate score | Original correct | Edited correct | Original accuracy | Edited accuracy | Prediction flips |
|---|---:|---:|---:|---:|---:|
| Sum, declared primary | 32 / 64 | 32 / 64 | 50.0000% | 50.0000% | 0 |
| Per exact candidate character | 26 / 64 | 26 / 64 | 40.6250% | 40.6250% | 0 |
| Per candidate token | 31 / 64 | 31 / 64 | 48.4375% | 48.4375% | 0 |

Every normalization had zero wrong-to-right wins, zero right-to-wrong losses and zero exact score ties. There are 61 four-choice questions and three three-choice questions, giving a uniform-choice expected accuracy of **25.390625%** for this subset. That is an analytic reference from option counts, not a separately sampled random-model score.

The mean primary gold-margin change was **-0.000159770**, with paired-bootstrap 95% interval **[-0.001028151, +0.000761406]**. The largest individual primary-margin loss was **-0.015159607**. Thus, unchanged accuracy still coexists with changes in the relative likelihoods of correct and competing candidates. All observed accuracy differences were zero, so their empirical bootstrap intervals are [0, 0]; the report explicitly warns that this degenerate result does not establish zero uncertainty for the wider population.

This run supplies evidence that the source-pinned import, scientific candidate handling, guarded campaign, original/current task comparison and restoration paths operate together on a real checkpoint and an external dataset. It supplies **no observed ARC accuracy gain**, despite the local target-score improvement.

### Cost and restoration

| Measurement | Observed value |
|---|---:|
| Verification of already cached source assets | 0.498 s |
| Model loading | 4.108 s |
| Complete campaign and final audit | 13.459 s |
| Original-checkpoint task scoring | 39.857 s |
| Edited-checkpoint task scoring | 40.958 s |
| Entire final verification invocation | 103.528 s |
| Task candidate forwards, both checkpoints | 506 |
| Scored task continuation tokens, both checkpoints | 2,318 |
| Task input tokens including repeated contexts, both checkpoints | 15,894 |
| Peak process RSS | 1,689,567,232 bytes, approximately 1.57 GiB |

These are observed costs from the final invocation on one shared CPU environment; they are not throughput benchmarks. The earlier successful invocation took 81.798 s. The task counters exclude the separate campaign forwards. The measured versions were Python 3.12.16, PyTorch 2.15.0+cpu, Transformers 4.57.6, NumPy 2.5.5, tokenizers 0.22.2, PyArrow 26.0.1 and safetensors 0.8.0.

The proposal was temporarily applied once and undone once. The workspace revision advanced from 0 to 2, while its active overlay returned to empty. The loaded norm tensor matched its saved initial value exactly. Every model and dataset source file retained its pinned size and SHA-256. All recorded source-code hashes remained unchanged during the run. The published summary was checked to contain no raw prompt, target, choice, score-vector or individual weight-value fields.

## Reproduce

Run from the checked-out release using Python with the research dependencies and PyArrow installed:

```bash
python -m pip install -e '.[research]' pyarrow
python scripts/validate_arc_reference.py \
  --cache /absolute/path/outside-repository/nwl-assets \
  --output /absolute/path/outside-repository/arc-run-new \
  --download
```

`--download` explicitly permits fetching missing files from the fixed allowlist and immutable Hugging Face revisions. Existing cached files must match their expected size and hash; a mismatch fails without overwriting them. With a complete cache, omit `--download` for a run with no network requests. The output directory must be new and outside the repository. Files are created exclusively, and failed attempts remain separate from subsequent runs.

The script forces CPU float32, two intra-op and inter-op threads, deterministic PyTorch algorithms, a 150,000,000-parameter runtime ceiling and a 2,048 MiB budget for known parameter/analysis buffers. The buffer estimate is not a bound on total process memory. It records actual software versions, process peak RSS, exact source-code hashes, timing, source hashes and raw-output digests. Different library versions or hardware can change floating-point details; use the recorded versions when assessing reproducibility.

The final result files are:

- `frozen-plan.json`: all fixed examples, role assignments, thresholds, source pins and code identity.
- `token-audit.json`: source IDs and exact token-input fingerprints across every role.
- `campaign-raw.json`: every step decision, retention matrix, final audit and local proposal.
- `multiple-choice-raw.json`: every baseline/current candidate likelihood and prediction.
- `summary.json`: publishable aggregate metrics, source IDs, hashes, environment and limitations.

## Attribution and limits

ARC is credited to Peter Clark, Isaac Cowhey, Oren Etzioni, Tushar Khot, Ashish Sabharwal, Carissa Schoenick and Oyvind Tafjord, Allen Institute for AI. The fixed dataset revision is distributed under [CC-BY-SA-4.0](https://creativecommons.org/licenses/by-sa/4.0/). Local adaptations consist of deterministic subsetting, the explicit question/answer prompt, a leading space before each unmodified option and exact original-label mapping. If distributing the resulting question dataset or raw evidence, retain attribution, the source/revision, the modification notice and those dataset terms. The code's license does not replace the dataset's license.

This one campaign and small test sample cannot establish that a coordinate has a unique meaning, that every model ability is preserved, or that other weight edits will behave similarly. The reused training preservation inputs and acquired targets are tuning/retention data. Four validation examples supply a narrowly scoped final check. Supplied-candidate ranking also does not establish that the model would generate a correct answer on its own. The research reasons for reporting task outcomes separately from surrogate editing scores are discussed in [multiple-choice evaluation](multiple-choice.md) and [campaigns](campaigns.md).
