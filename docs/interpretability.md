# Input-specific functional profiles and SAE experiments

This module changes internal activations for a particular input to measure **which output scores change and by how much**. It intervenes temporarily on internal activations, separately from experiments that modify model weights. Results record the checkpoint revision, target module, token positions, actual scores and scope of interpretation.

## Research basis and implementation choices

| Source | What informed the implementation | What this implementation does not include |
|---|---|---|
| Zhang & Nanda, [Towards Best Practices of Activation Patching in Language Models](https://arxiv.org/abs/2309.16042), ICLR 2024 | Explicit original inputs, position mapping and scoring criteria, because input corruption and scoring choices can change patching results | Reproduction of every corruption technique/logit-difference experiment in the paper; whole-model circuit discovery |
| Templeton et al., [Scaling Monosemanticity](https://transformer-circuits.pub/2024/scaling-monosemanticity/index.html), 2024 | Separate ReLU dictionary training, reconstruction, sparsity and actual intervention outcomes | Claude SAEs, original data, large-scale training or automatic semantic verification |
| Gao et al., [Scaling and evaluating sparse autoencoders](https://arxiv.org/abs/2406.04093), 2024 | Report feature activation rates, dead features and output changes rather than evaluating reconstruction alone | Top-K SAEs or reproduction of the original training scale and performance |
| Karvonen et al., [SAEBench](https://proceedings.mlr.press/v267/karvonen25a.html), ICML 2025 | Distinguish improved proxies such as reconstruction/sparsity from practical usefulness | The complete SAEBench evaluation suite or official scores |

Results from these sources are not experimental results from this program. The algorithms below are small reference experiments implemented in this repository. Whether meaningful features can be found in a particular model requires separate data and experiments.

## 1. Activation patching

`activation_patch` calculates three scores on the actual model:

1. `clean_score`: mean target-token log probability for the clean prompt.
2. `corrupt_score`: the same target output's score for the corrupted prompt.
3. `patched_score`: the score after replacing the selected module's activation during the corrupted-prompt run with the clean-prompt activation.

Clean activations come from a **prompt-only execution without the target string**. Destination positions must also be prompt-token positions. These restrictions prevent answer leakage through copying or replacing target-token activations.

```python
from neural_weight_lab.interpretability import activation_patch

result = activation_patch(
    runtime,
    clean_prompt="hello ",
    corrupted_prompt="the s ",
    target="w",
    module="head",
    clean_positions=[5],
    corrupt_positions=[5],
    features=None,  # Replace all features at the selected positions.
)
```

This example is for the built-in character model. For Transformers models, select an actual `named_modules()` name, such as `transformer.h.0` in a small GPT-2. Identical layer names do not establish identical semantics across different models.

### Positions and scores

`clean_positions` and `corrupt_positions` are lists of zero-based **token indices**, not character indices. They must have equal lengths and cannot contain repeated positions within either list. If omitted, each selects its prompt's last token. Thus, inputs of different lengths are not implicitly aligned across all tokens. The actual mapping is returned in `token_mapping`. An empty prompt is replaced with one runtime BOS/EOS token.

`features` is a list of indices on the selected module output's last axis. Omitting it patches the entire axis. For example, the demo's `mlp` output is the linear output **before** SiLU. Do not relabel those results as analysis of post-activation neurons.

The measured effects are:

\[
E=s_{patched}-s_{corrupt},\qquad
R=\frac{s_{patched}-s_{corrupt}}{s_{clean}-s_{corrupt}}.
\]

`normalized_recovery` is calculated only when the clean score is sufficiently higher than the corrupt score. If the denominator is near zero or negative, return `null` and a reason. Valid values are not clipped to `[0, 1]`. Overshooting or reverse effects can be actual measured outcomes. The score is not an accuracy or intelligence improvement rate.

This implementation shows results of local interventions for specific inputs. Other corruptions, position mappings, scoring functions or input sets may lead to different conclusions. It does not establish complete circuits, necessary and sufficient conditions or general semantics.

## 2. Functional profiles from contrastive data

Examples for `contrastive_profile` specify `prompt`, `target`, `label` and `split`.

```json
[
  {"prompt":"hello","target":" world","label":1,"split":"discovery"},
  {"prompt":"1 + 1 =","target":" 2","label":0,"split":"discovery"},
  {"prompt":"welcome","target":" friend","label":1,"split":"holdout"},
  {"prompt":"3 + 3 =","target":" 6","label":0,"split":"holdout"}
]
```

Each split must contain both `0` and `1` labels. Across the entire list, reject repeated prompts after trimming leading/trailing whitespace, or **inputs with identical prompt-token ID sequences actually supplied to the model**. This includes different strings that become identical inputs through unknown tokens or similar encoding behavior. Paraphrases and overlap with the base model's training data are not automatically identified.

After obtaining the last-token activation of each prompt, select features using **only discovery examples**. The selection criterion is the absolute difference between label-specific means divided by that feature's standard deviation across all discovery examples. This is not Cohen's d or a significance probability, and it does not provide p-values. Features without variance have `null` standardized differences.

For every selected feature, report separately:

- Activation mean differences and standardized differences on discovery and holdout data.
- Per-example score changes measured after zeroing that feature at the last prompt position.
- Mean, worst and maximum absolute changes by split, and mean changes by label.
- `semantic_status: unverified_hypothesis`.

The relationship between activations and labels is a **correlational observation**. Zeroing measures **the actual model's response to that intervention**. Neither alone establishes that a circuit independently controls a particular capability. Even agreement in direction on a small holdout is not a guarantee for all inputs.

## 3. Training and saving a small ReLU SAE

`train_sae` collects the selected module's last-prompt-token activations and trains a small dictionary on CPU. Train and holdout each reject duplicate prompts, the two sets are disjoint, and holdout examples are not supplied to the optimizer. Duplicate/separation checks compare both strings trimmed of leading/trailing whitespace and actual prompt-token ID sequences. The latter uses the same `_prompt_ids` path as activation collection, including BOS/EOS fallback for empty encodings. No separate token truncation or normalization is applied for fingerprinting. A local generator fixes the seed without changing the global PyTorch RNG.

```python
from neural_weight_lab.interpretability import train_sae, evaluate_sae

trained = train_sae(
    runtime, "mlp", train_examples, holdout_examples,
    directory="./work/sae/experiment-001",  # A directory that does not yet exist.
    n_features=64, steps=100, l1=0.01, seed=1729,
)

measured = evaluate_sae(
    runtime, "./work/sae/experiment-001", holdout_examples,
    feature_index=3, feature_scale=0.0,
)
```

### Architecture and objective

Use the mean `center` of training activations and the RMS deviation `scale` across all elements. This is not per-dimension standardization.

\[
z=(x-center)/scale,\quad f=\operatorname{ReLU}(zW_{enc}+b_{enc}),
\quad \hat x=scale(fW_{dec}+b_{dec})+center.
\]

The objective adds normalized reconstruction error and an L1 feature-activation term. The L1 term is weighted by decoder-row L2 norms, and decoder rows are normalized to unit norm after each optimizer step. Adam uses a fixed learning rate of `0.01`. These are choices for this small reference trainer, not an implementation of every optimization technique in the original papers.

Values in `training_curve` are the objective **before that step's update**. Final reconstruction metrics are calculated separately after the last update.

### Metrics actually measured

| Metric | Definition |
|---|---|
| MSE | Mean elementwise squared error in the original activation units |
| Relative squared error | Sum of squared reconstruction errors / sum of squared deviations from the training center |
| Explained variance relative to the training center | `1 - relative squared error`; can be negative, or `null` when the denominator is nearly zero |
| Mean active feature count | Mean number of coordinates with `f > 0` per sample |
| Sample dead features | Number of features that are never positive across the measured sample |
| Actual behavioral difference | Change in model target score after replacing the original activation with its SAE reconstruction |

SAE reconstruction replacement occurs only at the last prompt position. Subsequent teacher-forced target positions are not replaced. Do not interpret this as replacing every activation throughout the model with SAE reconstructions.

Here, holdout means **samples whose prompt strings and token inputs do not overlap SAE training prompts**. If either fingerprint overlaps a saved training fingerprint, `evaluate_sae` records it in `training_overlap_indices` and returns `is_sae_holdout: false`. This does not guarantee separation of semantically similar inputs or cases where different token inputs produce identical activations. It does not guarantee that the base model has never trained on those sentences. The built-in character model's examples overlap training data, making them suitable for integration checks, not language-capability validation.

## 4. Feature interventions and reconstruction residuals

`evaluate_sae(..., feature_index=i, feature_scale=a)` adds only the following change to the original activation:

\[
x' = x+(a-1)f_i W_{dec,i}\,scale.
\]

Thus, `feature_scale=1` is an exact no-op, while `0` removes that feature's decoder component. Preserving the reconstruction residual `x - x_hat` separates the feature-intervention effect from SAE reconstruction loss. The pure reconstruction-replacement effect is always reported separately from the feature effect.

This observes the effect of one feature on specific inputs. Feature names and descriptions are not automatically verified, and feature 3 is not simply labeled a capability such as "coding ability." Necessity, sufficiency, effects under natural distributions and stability across SAE seeds require further research.

## 5. Artifact contract and external dictionaries

Successful training creates two files in a new directory. Existing directories are not overwritten. If training, evaluation or cancellation causes failure, no completed artifact is created and temporary directories are cleaned up.

- `nwl_sae.json`: a `nwl-relu-sae-v2` manifest.
- `sae.safetensors`: a weight file containing only float32 tensors.

| Tensor | Shape |
|---|---|
| `W_enc` | `[input_width, n_features]` |
| `b_enc` | `[n_features]` |
| `W_dec` | `[n_features, input_width]` |
| `b_dec`, `center` | `[input_width]` |
| `scale` | `[1]` |

The manifest includes the original checkpoint SHA-256, current sparse-edit-state SHA-256, model/tokenizer metadata fingerprints, backend, compute dtype, revision, module name, normalization, activation sampling scope, train/holdout data fingerprints, training-prompt string fingerprints and actual token-input fingerprints, PyTorch/NumPy versions and weight-file SHA-256.

`training.prompt_sha256` is the existing fingerprint of a string trimmed of leading/trailing whitespace. `training.prompt_token_sha256` hashes the actual prompt-token ID list together with the scheme name, and `training.prompt_fingerprint_scheme` must be `nwl-prompt-token-ids-v1`. Model/tokenizer identity is bound through separate manifest fields. The loader checks the counts, SHA-256 format and uniqueness of both fingerprint lists. It rejects rather than automatically upgrading `nwl-relu-sae-v1` artifacts that contain only string fingerprints, or artifacts without a scheme. Train a new artifact with evidence of token-input separation.

`load_sae` validates this contract and rejects mismatched shapes, dtypes, finiteness, model identity, revision or file hashes. Editing the checkpoint requires a new artifact. Undo changes the revision even when values return to their earlier state, so an old artifact is not automatically approved again. This is not a cryptographic attestation of active external hooks or the entire environment, and training-data claims in an external manifest are declarations by its provider.

v0.3 converts **explicit SAELens standard/ReLU F32 dictionaries without activation normalization** under a separate `nwl-external-sae-v1` contract. It checks the orientations, biases and input centering of `cfg.json` and the four original tensors, and preserves the source configuration. Because external training inputs are unknown, `is_sae_holdout` and overlap indices are `null`; a user-selected module is a binding whose actual activation dimensions have been checked. This does not establish equivalence of hooks or preprocessing across frameworks. See [external SAE adapters](sae-adapters.md) for the detailed contract and formulas.

Gemma Scope, JumpReLU, gated SAE, Top-K and ambiguous legacy configurations are unsupported. Dictionaries with different biases, centering, scales, orientations or trained layers cannot be used merely by renaming tensors. The original project's license and checkpoint terms must also be checked separately. The training limits below differ from the external-conversion limits.

## Resource limits and cleanup

| Item | Limit |
|---|---:|
| Module output | A `[1, sequence, features]` tensor or the first tensor in a plain tuple/list |
| Module calls | Exactly once per forward pass |
| Entire output | At most 4,194,304 elements |
| Feature width | At most 32,768 (subject to the activation and dictionary element budgets) |
| Patching positions | At most 64, prompt positions only |
| Contrastive examples | At most 64 total; both labels required in each split |
| Contrastive candidates | At most 16 |
| SAE train / holdout | 2–64 each, with unique prompts |
| SAE latent features | 2–256 |
| SAE dictionary coordinates | `input_width × n_features ≤ 1,048,576` |
| SAE steps | 1–1,000 |
| `feature_scale` | -10–10 |

The implementation uses PyTorch's [forward hook API](https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html#torch.nn.Module.register_forward_hook) and removes installed hooks in `finally`. Model weights do not change. Every call must execute under the current Lab's model-operation lock. The `cancel` callback runs between examples, at hook entry and at each training step; exceptions trigger hook and temporary-artifact cleanup. It does not immediately interrupt an already running GPU kernel.

## Validation scope

`tests/test_interpretability.py` checks the following with an actual offline character model and a small locally constructed GPT-2:

- Whether patching all logits for a single token matches the clean score.
- Whether partial-feature patch scores agree with independently calculated log-softmax.
- Rejection of target-position leakage, invalid mappings and unsupported shapes.
- Restoration of the original model after an exception or cancellation inside a hook.
- Unchanged discovery candidate selection when holdout labels change.
- Calculation of actual SAE training error, holdout reconstruction and behavioral changes.
- The feature-scale-1 no-op, measured changes at scale 0, and model-weight preservation.
- Artifact tampering, revision changes, split overlap and prevention of file creation after cancellation.
- Unknown-token collisions between different strings, actual BOS-fallback collisions, disclosure of training-token overlap in evaluation inputs, and rejection of old or unrecognized fingerprint schemes.

These tests do not validate large-model semantic interpretation or GPU performance. They validate numerical/execution contracts and their connection to measurement.
