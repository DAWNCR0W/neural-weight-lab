# Testing a declared SAE feature hypothesis

Semantic validation measures a **user-supplied hypothesis about one fixed SAE
feature**. It separates association with supplied labels from the effect of
removing or adding that decoder component. It retains counterexamples and
preservation-score changes. The result always says
`semantic_status="unverified_hypothesis"`; it does not automatically name a
feature or declare that its label is true.

This fills a gap between displaying top activating examples and claiming that
a feature means a concept. A feature can correlate with a label while missing
many positive examples, respond to a confound, have an output effect unrelated
to that label, or affect other features when manipulated. Each of these is a
reason to report separate observations.

The [public GPT-2 reference](semantic-reference-validation.md) records a
discovery-selected feature that missed all eight positive holdout examples.
Its negative result and zero-dose interventions are retained without retuning.

## Request and execution contract

[`examples/semantic-validation-demo.json`](../examples/semantic-validation-demo.json)
contains the authored examples array. It is a software demonstration with
eight examples, not a validated greeting or arithmetic benchmark. Choose an
existing trained or imported SAE separately. Feature zero is an example
coordinate and has no assigned meaning. On the character demo, unfamiliar
characters can become unknown tokens; inspect the runtime and prompt
fingerprints rather than assuming that the model understands each string.

With an existing `mlp` SAE bound to the same model and revision:

```bash
nwl validate-semantics \
  --model /path/to/model \
  --sae /path/to/sae-artifact \
  --examples examples/semantic-validation-demo.json \
  --feature-index 0 \
  --hypothesis 'The selected feature is more active for these greeting prompts than these arithmetic prompts.' \
  --max-delta-l2 64 \
  --permutation-samples 1000 \
  --seed 1729 \
  --output /tmp/semantic-validation.json
```

Optional `--threshold` and `--injection` declare the cutoff and dose directly.
Omitting them uses only discovery examples for calibration. The JSON file
contains examples only; protocol choices are explicit command-line arguments.

The built-in demo command uses a cap of 64 because its locally trained SAE
components use a different activation scale from the public GPT-2 reference.
The library default remains 4. The exact default 32-feature, 100-step demo SAE
initially rejected a cap of 4 during software compatibility checking; the
larger demo cap is a repeated software acceptance setting, not an independent
semantic validation. A norm cap is an explicit, scale-dependent user bound,
not a safety or capability-preservation certificate.

The Python entry points are:

```python
from neural_weight_lab.semantic_validation import (
    validate_semantic_inputs,
    validate_semantic_hypothesis,
)

request = validate_semantic_inputs(
    examples=examples,
    feature_index=0,
    hypothesis="The selected feature is more active for the supplied positive class.",
    threshold=None,
    injection=None,
    max_delta_l2=4.0,
    permutation_samples=1000,
    seed=1729,
)
result = validate_semantic_hypothesis(
    runtime, artifact_directory, **request,
)
```

The first function validates and copies serializable inputs without loading a
model. The second binds them to the actual model, tokenization, revision, and
artifact. Runtime checks require a model in evaluation mode with no existing
module or global forward hooks. The application serializes these research jobs; direct
Python callers must likewise avoid concurrent model, workspace, or artifact
changes.

| Field | Contract |
|---|---|
| `examples` | A list of 8–64 rows, at most 262,144 UTF-8 JSON bytes. |
| Row keys | Exactly `id`, `prompt`, `target`, `preserve_target`, `label`, and `split`. |
| `id` | Unique nonempty string, at most 200 characters. |
| `prompt` | A string. Empty prompts use the runtime's explicit BOS fallback. |
| `target`, `preserve_target` | Distinct nonempty strings whose actual token sequences are nonempty and distinct. |
| Text limits | The prompt plus the longer target is at most 8,192 characters and must fit the runtime token limit. No truncation occurs. |
| `label` | The integer `0` or `1`; booleans are rejected. |
| `split` | `discovery` or `holdout`; **each split** is balanced with at least two examples per label. |
| `feature_index` | One explicitly supplied SAE coordinate; no feature search occurs in this operation. |
| `hypothesis` | Nonempty user description, at most 500 characters. |
| `threshold` | A declared nonnegative finite cutoff, at most 10¹², or `null` for discovery-only calibration. |
| `injection` | A declared nonnegative finite decoder coefficient, at most 10¹², or `null` for discovery-only calibration. |
| `max_delta_l2` | Positive finite bound, at most 1,000, on every actual dtype-rounded activation change. Default 4. |
| `permutation_samples` | Integer from 100 to 10,000. Default 1,000. |
| `seed` | Integer from 0 to 2³² − 1. Default 1,729. |

The web job applies a stricter maximum norm cap of 100; the table describes the
Python protocol's bounds. Neither ceiling establishes a scientifically justified
intervention dose for a new model.

Normalized repeated prompts are rejected, including repeats within one split.
Normalization uses Unicode NFKC, case folding, and whitespace collapsing.
Distinct strings that produce identical actual input-token sequences are also
rejected. The implementation does not infer paraphrase equivalence or validate
the label annotations. Positive and negative examples should vary in nuisance
factors such as length and formatting; labels determined by those factors can
produce a misleading association.

An internally trained SAE stores known training prompt fingerprints. A
semantic holdout overlapping those exact stripped-text or token fingerprints
is rejected. Discovery data may overlap SAE fitting data. External SAE training
overlap is unknown: `training_overlap_ids` and `is_sae_holdout` remain `null`.
An internal result's `is_sae_holdout=true` means only exclusion from the
recorded SAE fitting prompts. It does not establish exclusion from base-model
pretraining, SAE hyperparameter selection, or earlier feature inspection.
Literal overlap with the disclosed character-demo training corpus is reported
separately for target and preservation continuations. Absence of this literal
match is not evidence of general training-data independence.

## Freeze once, then measure the holdout

The feature index and the direction of the label claim are declared in the
request: a larger nonnegative activation predicts label one. The procedure
does not reverse this direction after observing the results.

1. Capture only the discovery examples' final-prompt SAE activations.
2. If no threshold was declared, evaluate cutoffs at zero and each distinct
   discovery activation. Predict positive when `activation > threshold`.
   Choose the greatest balanced accuracy, breaking ties by the largest cutoff.
3. If no injection was declared, set its coefficient to the discovery-positive
   75th percentile using linear interpolation. This is a fixed additional
   decoder coefficient, not a desired re-encoded activation.
4. Freeze the complete request, chosen feature, calibrated values, module,
   model/revision identity, artifact hashes, prompt-token fingerprints, and
   seeded random-direction hash. Save this canonical JSON as `frozen_plan` and
   its digest as `plan_sha256`.
5. Capture holdout activations and measure every predeclared intervention.
   Nothing in the holdout changes the selected feature, cutoff, dose, or
   control direction. Retain unsuccessful predictions and undesirable effects.

An excessive actual intervention norm causes an unsuccessful run. The function
does not lower the dose or search for a replacement after seeing holdout
activations. A zero injection is allowed, explicitly identified as a no-op,
and provides no addition evidence.

Threshold fitting can overfit discovery data. Independent holdout measurement
addresses this particular selection step; it does not erase selection from
earlier experiments. Reusing these examples to modify the feature, hypothesis,
labels, controls, or dose makes them tuning data. The report includes normalized
and tokenized holdout fingerprints so the workspace journal can flag retained
prior uses. Deleted, failed, external, or unrecorded uses cannot be excluded.

## Association and counterexamples

The report gives all four confusion counts, empirical precision, recall,
specificity, and balanced accuracy for discovery and holdout separately. When
there are no predicted positives, precision is `null`. All false-positive and
false-negative IDs are retained, with their raw inputs and activations in the
per-example results. Every example contributes to the denominator; top
activating examples are not substituted for evaluation.

These are finite, deliberately balanced sample measurements. In particular,
empirical precision on a balanced sample is not a population precision estimate
when the concept has a different real-world prevalence. The minimum of two
rows per class is an execution bound, not a statistical power recommendation.
The tool does not supply a success threshold or confidence interval that would
turn this small sample into validated semantic ground truth.

The separate one-sided permutation diagnostic uses positive-minus-negative
mean activation. Under its stated null, labels must be exchangeable for this
fixed held-out feature. If the number of distinct label partitions is no more
than `permutation_samples`, it evaluates every partition. Otherwise it draws
that many seeded label permutations and reports `(exceedances + 1)/(samples + 1)`.
An exceedance includes equal statistics, with a disclosed floating-point
comparison tolerance. Exact enumeration uses its exact exceedance fraction.

The counting follows the documented principles of the
[SciPy permutation test](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.permutation_test.html);
SciPy is not a dependency. Authored, dependent, or selectively sampled examples
can violate exchangeability. The number is therefore a **conditional
association diagnostic**, not the probability that the label is correct, not
a feature-quality score, and not a correction for repeated hypotheses or
multiple user calls. At four held-out examples, exact enumeration has only six
balanced partitions and cannot support fine-grained significance claims.

## Component removal, addition, and controls

For activation `x`, let the imported or trained ReLU SAE encode nonnegative
coefficients `f(x)`, decoder direction `d_j`, and normalization scale `s`.
The following operations intervene only at the **final prompt position**:

| Condition | Activation passed downstream |
|---|---|
| Baseline | Original `x`. |
| Sham | Original `x`, through the same hooked measurement machinery. |
| Remove | `x - f_j(x) * d_j * s`. |
| Inject | `x + injection * d_j * s`. |
| Random remove control | `x + u * norm(f_j(x) * d_j * s)`. |
| Random inject control | `x + u * norm(injection * d_j * s)`. |

`u` is one unit direction sampled from a seeded isotropic normal vector before
holdout measurement. The same direction is used for every example and both
controls. Requested norms are matched before dtype rounding and addition.
Both the requested and actual rounded norms are reported, because they can
differ. This single direction is a comparison control; it does not estimate a
distribution of arbitrary-direction effects or establish specificity.

Each operation retains the SAE reconstruction residual: the implementation
changes a decoder component of the original activation instead of replacing
the entire activation with its reconstruction. The removal coefficient is
computed inside the actual scored forward pass. It is not copied from a
numerically different prompt-only pass. Later teacher-forced target positions
are unchanged, including for multi-token targets.

A decoder-component removal is not the same as forcing the re-encoded
coefficient to zero. Encoder and decoder directions are not an independent
coordinate basis. Accordingly, the report records the original and re-encoded
coefficient and the greatest change to any other encoded coefficient. Addition
can move the activation outside the distribution on which the SAE was fit.

Every condition scores both the user target and a separately declared
preservation continuation under the same prompt, using mean target-token log
probability. Per-example, per-label, overall, worst-change, and maximum absolute
preservation-change summaries are retained. Component-minus-random-control
means are also reported. An exactly unchanged sham score is required; failure
blocks a completed deterministic comparison. Scores must remain finite.

Removal can show a local dependence of a specified continuation score on a
component in these contexts. Addition can show a local effect of that direction
and dose. Neither measurement alone proves necessity or sufficiency of a
semantic concept, complete circuit discovery, accuracy improvement, or
preservation of every other ability. The two continuations are user-defined
probes, not automatically validated measurements of two independent skills.

## Provenance, restoration, and verification

The `nwl-semantic-hypothesis-v1` result contains the fixed plan and digest,
canonical runtime provenance, model identity, revision, source artifact file
hashes, library versions, every observed holdout activation and score, and
counterexample IDs. Its holdout metadata includes:

- `evaluated=true` and `example_ids`;
- `normalized_prompt_sha256` with scheme
  `nwl-prompt-nfkc-casefold-whitespace-sha256-v1`;
- `prompt_token_sha256` with the runtime's
  `nwl-prompt-token-ids-v1` scheme.

Fingerprint arrays follow `example_ids` order. Token fingerprints must be
interpreted with the recorded model and tokenizer identity; equal numeric IDs
from unrelated tokenizers do not imply equal text or meaning.

Temporary hooks are removed on success, error, or cancellation. Successful
completion checks unchanged workspace revision and model identity and hashes
the manifest, converted weights, and, for an imported SAE, preserved source
configuration again. No weight edit is applied. The implementation must not be
used concurrently with external parameter mutation. Its success checks are
not a full rehash of every in-memory parameter; the reference tests separately
compare every parameter and buffer, gradient flags, training modes, workspace
patch/history, and artifact files.

[`tests/test_semantic_validation.py`](../tests/test_semantic_validation.py)
executes real Torch models and generated SAE tensors offline. It checks
intervention scores against an independent `functional.linear` source formula,
including nonzero decoder bias and multi-token targets; full holdout ordering;
exact and Monte Carlo permutation counting; token aliases; known training
overlap; finite inputs; norm-limit rejection; cancellation inside hooks and
permutation loops; source mutation; and restoration. These are software and
protocol checks, not evidence that a generated test feature has a human concept.

## Research basis and limitations

- [SAEBench, Karvonen et al. (2025)](https://arxiv.org/abs/2503.09532) motivates
  evaluating more than reconstruction and sparsity. This implementation does
  not run its eight official evaluation protocols or reproduce its rankings.
- [Are Sparse Autoencoder Benchmarks Reliable?, Chanin (2026)](https://arxiv.org/abs/2605.18229)
  audits benchmark noise and construct validity, including failures of TPP and
  SCR at their canonical settings. This preprint is a reason to retain separate
  observed quantities and declared assumptions; it is not a license to replace
  those metrics with an unvalidated single semantic-quality score.
- [A is for Absorption, Chanin et al. (2025)](https://arxiv.org/abs/2409.14507)
  shows why seemingly interpretable features can miss positives through feature
  absorption. Full false-negative reporting addresses that diagnostic gap but
  does not automatically detect or resolve absorption.
- [RAVEL, Huang et al. (2024)](https://arxiv.org/abs/2402.17700) distinguishes
  changing a target attribute from preserving other attributes. The local
  continuation scores here use that separation as a design principle; they do
  not reproduce RAVEL's dataset, attribute interventions, or disentanglement
  evaluation.
- [Towards Best Practices of Activation Patching, Zhang and Nanda (2024)](https://arxiv.org/abs/2309.16042)
  documents sensitivity to patching and metric choices. This protocol freezes
  its scoring definition, location, feature, direction, and dose before
  holdout measurement. Further robustness requires separately specified
  corruption methods, controls, dictionaries, seeds, contexts, and fresh data.

No online language-model judge, API key, GPU, or generated semantic annotation
is required. Extending this to automatic label generation would still require
independently collected validation data and a calibrated evaluation of the
labeling procedure. A correct finite experiment does not assign an invariant
meaning to every scalar weight or predict arbitrary future weight edits.
