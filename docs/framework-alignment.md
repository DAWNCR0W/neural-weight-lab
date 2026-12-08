# Independent framework alignment

The framework alignment protocol executes a local Hugging Face GPT-2 model and
an independently implemented, pinned TransformerLens model on the same token
IDs. It compares the embedding residual hook, output log probabilities, a fixed
activation intervention, and exact no-op restoration under two explicit weight
processing profiles. It does not identify the coordinate system used to train
an external SAE.

The first public reference has a deliberately retained negative result: the
`raw` profile narrowly fails its frozen full-vocabulary numerical tolerance;
the `legacy_centered` profile passes. See the
[reference measurement](framework-alignment-reference-validation.md) and
[complete evidence](evidence/v0.4.0-framework-alignment-summary.json). A strict
failed comparison is returned as `status="failed"`; it is not relabeled as a
successful binding because other metrics look close.

## What is supported

| Contract | Supported value |
|---|---|
| Model | Local `transformers.GPT2LMHeadModel`, without custom subclasses |
| Execution | CPU float32, evaluation mode, no existing model/global hooks |
| Reference | Actual legacy `transformer-lens==2.16.1` `HookedTransformer` |
| HF activation | `transformer.drop` output, before transformer block zero |
| Reference activation | `blocks.0.hook_resid_pre` |
| BOS | Explicit `prepend_bos=True`, with an actual tokenizer BOS ID |
| Tokenization | Prompt and target separately encoded; exact IDs compared |
| Sequences | One sequence at a time; no truncation or padded comparison |
| Work bounds | 1–8 examples, at most 64 combined tokens each and 256 total |
| Model bound | At most 160,000,000 executable parameters |
| Logit allocation bound | At most 4,194,304 elements per forward (`input_positions * vocabulary_size`) |
| Architecture subset | Standard GPT-2 `gelu_new`, scaled attention, ordinary LayerNorm and MLP width `4*d_model` |
| Exclusions | Cross attention, reordered/upcast attention, inverse-layer attention scaling, other activation functions, custom MLP widths |

Empty prompt/target strings, unknown or duplicate profiles, unsupported BOS
policies, incompatible model configurations, and mismatched tokens fail before
numeric comparison. The BOS token is not silently replaced with EOS. Existing
training flags or hooks are rejected without being removed or changed.

This is intentionally a bounded execution contract. Support for other model
families, layers, GPU kernels, quantization, mixed precision, batching, or
different BOS policies requires its own validation.
The logit bound is checked before reference construction or model forward. It
prevents a model with a small hidden width and very large vocabulary from
bypassing the intended comparison-memory budget. It limits each full-vocabulary
tensor, not total process memory, which is measured separately in the reference.

## Why the reference is pinned

TransformerLens 4 removed the legacy `HookedTransformer` implementation; its
default Transformers driver wraps a Hugging Face model. That is a useful
integration interface, but it answers a different independence question from
executing two implementations. This protocol uses the pinned historical
artifact `2.16.1` to execute the legacy attention, MLP, LayerNorm, embedding, and
hook code. It does not present the historical API as the current TransformerLens
API. See the official [4.0 announcement](https://transformerlensorg.github.io/TransformerLens/content/news/release-4.0.html),
[migration guide](https://transformerlensorg.github.io/TransformerLens/content/migrating_to_v4.html),
and [2.16.1 distribution](https://pypi.org/project/transformer-lens/2.16.1/).

Both implementations receive the same checkpoint values. TransformerLens uses
its actual upstream GPT-2 converter and processing methods. That converter
returns views of HF parameters, so every converted tensor is detached and
cloned **before** any folding or centering. The protocol verifies that neither
the copied state nor the final reference parameters share source parameter
storage. The public run found 197 converter tensors sharing source storage
before this isolation step.

The reference receives a copied tokenizer. Its upstream BOS helper can reload
that copy, so the supplied path is restricted to the open local model directory,
with `local_files_only=True` and `trust_remote_code=False`. The HF tokenizer is
also copied before encoding because fast tokenizers can change their backend
padding and truncation state during ordinary encoding.

The library reports package versions and source hashes. The reproduction
script additionally verifies every installed TransformerLens Python file
against a pinned wheel before and after execution. No reference weights are
downloaded implicitly.

## The two coordinate profiles

| Processing flag | `raw` | `legacy_centered` |
|---|---:|---:|
| `fold_ln` | false | true |
| `center_writing_weights` | false | true |
| `center_unembed` | false | true |
| `fold_value_biases` | false | true |
| `refactor_factored_attn_matrices` | false | false |
| Reference normalization | `LN` | `LNPre` |
| HF-to-reference layer-zero map | `x` | `x - mean(x, last_axis)` |

For the unprocessed profile, both frameworks should expose token embedding plus
position embedding at the selected hook. For the centered profile,
TransformerLens centers the token and position embeddings separately. By
linearity of mean subtraction, their sum equals the centered HF residual in
exact arithmetic; finite-precision discrepancies are measured.

Centering the unembedding can add an input-dependent constant to every raw
vocabulary logit. Softmax is invariant to that common shift. Consequently the
cross-framework output check compares **log probabilities**, including every
vocabulary element at every input position, rather than requiring identical raw
logits. The selected continuation score is the mean teacher-forced target-token
log probability. These scores are not accuracy or a general ability measure.

The official [processing documentation](https://transformerlensorg.github.io/TransformerLens/content/compatibility_mode.html)
describes the distinction between raw weights, LayerNorm folding, writing-weight
centering, and unembedding centering. The reference report identifies the exact
legacy source bytes that were executed, rather than relying on present-day
documentation as a version pin.

## Fixed comparison and intervention

Every supplied input is evaluated at baseline, with an identity-clone hook, and
with a fixed addition of `0.01` to residual coordinate zero at the last prompt
position. The centered reference receives the centered addition
`delta - mean(delta)` so the intervention uses the declared coordinate map.
Neither coordinates nor magnitudes are selected after examining a score.

| Check | Fixed maximum absolute error |
|---|---:|
| Mapped residual activation | `1e-5` |
| Full log probabilities, baseline and intervention | `2e-4` |
| Mean target-token score, baseline and intervention | `2e-4` |
| Within-framework raw logits under identity-clone hooks | Exactly `0` |

The function reports both frameworks' score changes and all per-example errors.
Passing requires every check on every requested profile. Tolerances are part of
the protocol and are not configurable request parameters. The identity hook
check is stricter than cross-framework float32 agreement because it executes the
same model and only returns a clone of the same activation.

Finite success does not prove equivalence for unseen inputs, other edits, or
other kernels. A tiny coordinate effect can be comparable to cross-framework
numeric error; the report exposes both values rather than treating a nonzero
effect as a robust semantic finding.

## Library and CLI

Install the isolated optional dependency group:

```bash
python -m pip install -e '.[alignment,dev]'
```

The reference environment is Python 3.12 with NumPy 1.26.4, SciPy 1.15.3,
PyArrow 19.0.1, Transformers 4.57.6 and TransformerLens 2.16.1. The legacy
TransformerLens dependency requires NumPy below 2. Current incompatible
SciPy/PyArrow builds must not be inherited into this environment. CPU Torch can
be installed first from the official CPU wheel index if GPU wheels are not
needed. These constraints belong only to the optional alignment environment;
ordinary project use does not require TransformerLens.

```python
from neural_weight_lab.framework_alignment import verify_framework_alignment
from neural_weight_lab.runtime import ResearchRuntime
from neural_weight_lab.tensors import TensorWorkspace

examples = [{"prompt": "The ceramic cup was placed beside the", "target": " plate."}]
with TensorWorkspace("/absolute/path/to/local/gpt2") as workspace:
    result = verify_framework_alignment(
        ResearchRuntime(workspace),
        examples,
        profiles=["raw", "legacy_centered"],
        prepend_bos=True,
    )
```

For official GPT-2, set `NWL_MAX_RUNTIME_PARAMETERS=160000000` so the ordinary
runtime can open its stored legacy buffers as well as executable parameters.
The alignment function still enforces its own executable-parameter bound.
For the browser workbench, apply the same settings when starting the server,
before opening GPT-2:

```bash
NWL_DEVICE=cpu NWL_MAX_RUNTIME_PARAMETERS=160000000 \
  nwl serve --models-dir /absolute/path/to/models --workspace /absolute/path/to/workspace
```

```bash
NWL_DEVICE=cpu NWL_MAX_RUNTIME_PARAMETERS=160000000 \
  nwl verify-framework \
  --model /absolute/path/to/local/gpt2 \
  --examples /absolute/path/to/examples.json \
  --profiles raw legacy_centered \
  --output /tmp/framework-alignment.json
```

The examples file is a JSON list of prompt/target objects. Calling code must
serialize access to the runtime, as for other research operations. The public
API signature is:

```python
verify_framework_alignment(runtime, examples, profiles=None, prepend_bos=True, cancel=None)
```

Cancellation is checked between phases and inside temporary hooks. Source
parameters, buffers, gradients, gradient requirements, training flags, hook
registries, tokenizer state, model configuration, workspace revision/history/
patch, metadata provenance, and CPU RNG are checked for preservation. A
detected source-state change raises an error instead of returning a successful
alignment report.

## Relationship to external SAEs

The pinned external SAE declares `blocks.0.hook_resid_pre`, `prepend_bos=true`,
standard ReLU encoding, and no activation normalization. It does not identify
the exact training checkpoint revision or model weight-processing flags. The
absence of activation normalization does not establish that writing weights
were uncentered.

The v0.4 reference feeds each pair of actually captured, mapped activations into
the same source SAE formula. It also measures how much the features change
between raw and centered residuals. This is separate from the v0.3
[importer/source-formula parity check](external-sae-reference-validation.md).
The new run executes actual TransformerLens; it does not execute an installed
SAELens package.

No result changes an imported artifact's `user_declared_shape_checked` binding.
`sae_training_coordinate_system_verified` remains false, and external training
overlap remains null. Source training-space verification requires additional
provenance or source-generated training-coordinate fixtures, not a favorable
reconstruction error on these four examples.
