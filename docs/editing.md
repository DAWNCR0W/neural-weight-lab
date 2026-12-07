# Guarded editing and directional experiments

v0.2 connects **calculating candidate changes** with **allowing application only when a candidate's measured results pass declared conditions**. The goal is to compare observable editing effects and side effects on specified data. It makes no claim of preserving every capability or creating new intelligence.

## Why means and teacher forcing are insufficient

Research suggests that conventional local model-editing evaluations do not adequately expose degradation of general capabilities or interference from repeated edits. [Li et al., NeurIPS 2024](https://arxiv.org/abs/2410.18785) also measured general benchmarks after editing. [Yang et al., ACL 2025](https://aclanthology.org/2025.acl-long.745/) analyzed how teacher forcing, which continually supplies correct answer tokens, can overstate results in practical QA evaluation. [Liu et al., 2026](https://arxiv.org/abs/2601.17343) examined the sensitivity and interpretation of existing locality evaluations.

These papers do not validate the performance of this implementation. Their evaluation considerations inform the following distinctions:

- Edit-direction calculation: differentiable mean target-token log probability.
- Edit acceptance conditions: **measured score-loss limits** for every preservation example and every group.
- Independent-input check: inspect the holdout once at the end, without using it to select the direction or step.
- Actual task performance: check free generation and answer matching with the separate [evaluation module](evaluation.md).

A log-probability change of `0.001` does not mean an accuracy change of `0.1` percentage points. Agreement between metrics must be checked on actual data.

## `optimize_guarded`: editing with measured acceptance conditions

```python
proposal = runtime.optimize_guarded(
    target_examples=[{"prompt": "hello", "target": " blue"}],
    preserve_examples=[{"prompt": "1 + 1 =", "target": " 2", "group": "arithmetic"}],
    holdout_examples=[{"prompt": "the sky is", "target": " blue", "group": "facts"}],
    tensor="head.weight",
    step_size=0.01,
    max_parameters=128,
    max_preserve_drop=0.001,
    max_holdout_drop=0.001,
    min_target_gain=0.0,
    max_backtracks=8,
)
if proposal["accepted"]:
    workspace.apply_changes(proposal["changes"], expected_revision=proposal["revision"])
```

This demonstrates the demo API using synthetic sentences that overlap its training data. A programmatic separation check does not establish independence from pretraining data.

### Calculation and application conditions

1. First check for duplicate input prompts across target, preserve and holdout data. Prompts that are identical after NFKC normalization, case folding and collapsing consecutive whitespace are rejected even within one set. An identical input with a different answer is not treated as an independent holdout. Semantically similar paraphrases and undisclosed training contamination are not detected.
2. Select at most 4,096 coordinates in the chosen tensor with the largest absolute gradients of the mean target score.
3. Construct a separate gradient row for each preservation example and use SVD to calculate the row space. Project the target gradient into its nullspace. These are **first-order score constraints at the current point**.
4. Use `step_size` as an L2 radius. Round candidate values to the file's actual F16/BF16/F32/F64 dtype, then check whether the actual change's L2 norm remains within that trial's radius. The comparison allows only relative `1e-5` and absolute `1e-12` tolerances for numerical error.
5. Temporarily apply the candidate to the executable model and reevaluate target and preservation data. The target gain must be **strictly greater than** `min_target_gain`, and every preservation example and group must pass `max_preserve_drop`. A candidate is rejected if one example deteriorates beyond the limit, even when the mean improves.
6. On failure, halve the radius and backtrack. With `max_backtracks=8`, at most 9 trials are checked, including the initial candidate. Stop if all changes round to zero in the checkpoint dtype.
7. Compare original and modified holdout scores for only the single selected candidate. Reject the entire candidate if any example or group loses more than `max_holdout_drop`. **Do not adjust the step again after inspecting that holdout.**
8. Return `accepted=true` and the `changes` needed for atomic application only when the conditions pass. Rejected results always have empty `changes`. Restore the executable model's original values after success, failure or cancellation.

`line_search` records every radius, actual L2 displacement, target-score change, worst preservation-example/group change and rejection reason. `target_report`, `preserve_report` and `holdout_report` contain the complete per-example results. This process does not modify the original checkpoint or current overlay.

Holdout acceptance is an empirical condition on a finite sample. Repeatedly creating candidates after inspecting results on the same holdout introduces selection bias. Repeated editing requires additional independent evaluation and regression evaluation of previously changed functions. The program cannot turn reused data into statistically independent evidence.

## `directional_sensitivity`: directional analysis without a full gradient

```python
result = runtime.directional_sensitivity(
    examples=[{"prompt": "hello", "target": " blue"}],
    tensor="head.weight",
    coordinates=[{"indices": [4, 0], "direction": 1.0}],
    probe_size=0.005,
    step_size=0.01,
)
```

Normalize the specified coordinate direction vector to L2 norm 1. Measure the baseline score, positive and negative probes, and a separate test step's actual score. Because at most 4,096 coordinates are saved and restored, this does not create a gradient or restoration copy of the entire selected tensor. This path remains available above the tensor gradient-analysis limit of 4,194,304 elements, but **the memory needed to execute the whole model and the overall model-parameter limit still apply.**

Let the direction be `u`, the positive and negative effective steps after dtype rounding be `b > 0` and `-a < 0`, and their respective score differences be `Δ+` and `Δ-`. Calculate:

\[
f'(0) \approx \frac{a}{a+b}\frac{\Delta_+}{b}
              - \frac{b}{a+b}\frac{\Delta_-}{a},
\qquad
f''(0) \approx \frac{2}{a+b}\left(\frac{\Delta_+}{b}+\frac{\Delta_-}{a}\right).
\]

For the test step's actual projected length `t`, compare `f'(0)t` and `f'(0)t + f''(0)t²/2` with the actual score change. These are finite-difference approximations, not exact Hessian calculations. In particular, second differences at small probe sizes are sensitive to floating-point noise.

BF16/F16 rounding can make a change zero or alter a multi-coordinate direction. Measure the component of the actual change vector orthogonal to `u`; if its magnitude exceeds `max(1e-12, actual L2 norm × 1e-5)`, do not provide first- or second-order predictions. Predictions are also withheld if the positive and negative probes fail to bracket the baseline. Actual intervention results and the reason are still returned. Do not interpret `prediction_available=false` and `null` as a prediction of zero.

Observing parameter directions using only forward passes is related to the approach in [MeZO, Malladi et al., NeurIPS 2023](https://arxiv.org/abs/2305.17333). This implementation does not claim to implement MeZO's randomized full-parameter optimizer. It implements numerical diagnostics for a user-specified sparse direction.

## Memory budgets and error recovery

`runtime.resource_estimate(tensor=None, analysis="inference", selected_parameters=1)` calculates parameter memory for the execution dtype and some analysis buffers from checkpoint metadata without loading the model. The `analysis` options are `inference`, `gradient`, `directional` and `guarded`. If CUDA is requested, it also displays current free/total memory through [PyTorch's `mem_get_info`](https://docs.pytorch.org/docs/stable/generated/torch.cuda.memory.mem_get_info.html).

```powershell
$env:NWL_MEMORY_BUDGET_MB = "16000"
$env:NWL_DEVICE = "cuda"
```

This budget limits planning estimates for known parameters and analysis buffers. It excludes attention/activation memory, values saved by autograd, loading/dtype-conversion intermediates and allocator fragmentation, so **it does not guarantee an actual peak RAM/VRAM bound.** Conversely, some items may be overestimated because tied tensors can be counted twice and guarded analysis reserves up to 64 preservation rows. No budget is configured by default; existing model- and tensor-size limits remain in force.

The CUDA check compares known additional buffers against system free memory plus reusable cache in the current process. As explained in PyTorch's [memory management documentation](https://docs.pytorch.org/docs/stable/notes/cuda.html#memory-management), `allocated` and `reserved` are different quantities. Clearing the cache is not assumed to free memory occupied by live tensors.

If model loading or revision synchronization fails, discard the partially initialized executable model. The next request reloads from the checkpoint and existing workspace edits. If an exception or cancellation occurs during a temporary intervention on a successfully loaded model, restore saved coordinates in `finally`. Cancellation is cooperative at example/experiment boundaries; it does not forcibly interrupt an already running GPU kernel.

## Validation scope and remaining work

- Compare directional derivatives against autograd on actual offline models, and check that applied edit values agree with the measured prediction experiment.
- Check directional curvature on a known quadratic function.
- Check rejection when an individual example deteriorates even though the mean score is unchanged.
- Check that backtracking finds a smaller effective candidate and does not search again after a holdout failure.
- Check BF16 zero changes and direction drift, exception/cancellation restoration, duplicate data and memory budgets.
- Test CUDA memory API gate logic with mocks. Actual GPU/large-LLM speed and memory validation is separate work.

Multi-device execution, activation checkpointing, blockwise device streaming, and curvature or global guarantees for arbitrary model architectures are not presented as implemented. Passing conditions on finite samples is not described as formal verification.

## A bounded proof: a frozen-activation linear-circuit bound

`certificates.certify_frozen_head` provides a mathematical check with a very narrow scope, separate from the empirical acceptance conditions above. It applies only to **the built-in demo's final `head` linear layer, one activation vector observed at the current prompt's last position, and independent real-valued intervals for specified weight coordinates**.

```python
from neural_weight_lab.certificates import certify_frozen_head

bound = certify_frozen_head(
    runtime, prompt="hello", coordinates=[[0, 0], [0, 1]], epsilon=0.001,
)
```

The proposition being checked is:

> With the observed vector `h`, bias and all other weights fixed exactly, if each selected `W[i,j]` varies independently within a real interval of `±epsilon` around its current value, does the current highest-ranked output of `W h + b`, calculated in exact real arithmetic, remain strictly highest-ranked?

Let the current highest-ranked output be `k` and a competing output be `j`. The baseline margin is `m(k,j) = z[k] - z[j]`. Let `S(i)` be the set of selected coordinates in row `i`, and define

\[
r_i = \epsilon \sum_{p\in S(i)} |h_p|
\]

Then the minimum pairwise margin over the entire interval is exactly

\[
m_{\min}(k,j) = m(k,j)-r_k-r_j
\]

Because each selected coordinate is independent and the expression is affine in those coordinates, this lower bound is attained by choosing interval endpoints according to the sign of each term. Return `status="certified"` only if this value is **strictly positive** for every competing output. If any bound is zero or negative, return `status="unknown"`. The latter does not assert that the whole model is unsafe or that the actual floating-point output must change.

The calculation converts stored finite float values and observed activations to their exact binary rational values using [Python `Fraction.from_float`](https://docs.python.org/3/library/fractions.html). Baseline logits, interval radii, margins and sign comparisons all use rational arithmetic. `lower_bound_exact` and `minimum_margin_exact` determine the decision; `*_approx` fields are for display. If a display value exceeds the float64 range, it is `null`, while the exact rational decision is retained. For example, float `0.1` is not rounded to rational `1/10`; its exact binary floating-point value is used.

Read the proof's **assumptions and exclusions** together:

- The hidden activation `h` is fixed to the value observed in one execution. The proof does not apply if earlier layers or the input change.
- The proof does not cover floating-point accumulation error in an actual forward pass. It records both the actual greedy winner and the exact affine winner; if it cannot prove a strict margin for the actual winner, the result is `unknown`.
- It does not apply when a change stored after dtype rounding falls outside the specified real-valued box.
- The proposition concerns a fixed linear circuit for one next token. It does not cover subsequent generated tokens, other prompts, whole-model accuracy or preservation of capabilities.
- General Transformers, tied embeddings and circuits modified by hooks are rejected. The check verifies that the demo head matches the actual final output, is called once, and does not share weight storage with other parameters.
- Limits are 65,536 matrix elements, 1,024 outputs and 4,096 changed coordinates. The actual default demo is smaller.

Small examples for `certify_affine_box` compare the bound against exact rational enumeration of every box vertex. Tests also cover rejection at a zero bound, very large rational values and hook cleanup after exceptions. These are unit checks of the implemented finite affine proposition, not a claim to have implemented a general-purpose neural-network verifier.
