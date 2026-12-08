# GPT-2 / TransformerLens alignment reference

## Observed outcome

The prespecified CPU experiment ran successfully as software and returned an
overall **failed numerical gate**. The raw profile had exact layer-zero
activation equality but exceeded the fixed full-vocabulary log-probability
tolerance on one of four examples. The explicitly centered profile passed every
specified check. The failed raw outcome is retained unchanged; the tolerance
was not widened after observing it.

The [machine-readable report](evidence/v0.4.0-framework-alignment-summary.json)
contains the full frozen protocol, source-file identities, all per-example
metrics, preservation checks, package versions and upstream source hashes.
The [reproduction script](../scripts/validate_framework_alignment_reference.py)
creates an exclusive protocol file before any model inference and writes a
separate report after execution. The general supported contract is described
in [framework alignment](framework-alignment.md).

The fixtures, BOS policy, profiles, intervention, scientific limits and
tolerances were frozen before public model inference. The initial protocol
SHA-256 was
`5fd3d96f1466eeb71e69a8aff04b723571427397a5596610dec82fec88c81b57`.
After an implementation review, the same protocol was executed again against
the final source code. That run's protocol SHA-256 is
`92c59feb84bf05b385f3bacf324dcbb5b1e995e9e4ff9941656447a489b12568`.
The script separately records each exact serialized protocol file's SHA-256.

The second execution moved optional dependency imports inside CPU RNG
preservation, recorded HF's attention implementation, and added a pre-forward
4,194,304-element logit allocation guard. These implementation corrections did
not change the four inputs, BOS policy, profiles, intervention or numerical
tolerances. The driver rejects a claimed repetition if those scientific choices
change. The final evidence embeds the entire first report, including its failed
outcome, original implementation hashes and original report-file SHA-256.
All per-example scientific measurements were exactly identical across the two
executions. The repetition validates the final source and adds **zero independent
samples**; it does not turn the failed raw gate into a pass.

| Maximum across the four inputs | `raw` | `legacy_centered` | Fixed threshold |
|---|---:|---:|---:|
| Mapped layer-zero activation error | `0` | `1.1920929e-7` | `1e-5` |
| Baseline full-vocabulary log-probability error | `2.0217896e-4` | `4.9591064e-5` | `2e-4` |
| Baseline target-score error | `1.8119812e-5` | `7.8678131e-6` | `2e-4` |
| Intervention full-vocabulary log-probability error | `1.9264221e-4` | `4.9591064e-5` | `2e-4` |
| Intervention target-score error | `1.9073486e-5` | `1.0967255e-5` | `2e-4` |
| HF and reference no-op raw-logit errors | `0` | `0` | Exactly `0` |
| Profile result | **Failed** | **Passed** | Every check must pass |

The exact failing value is `0.000202178955078125`, observed for the rover input's
raw baseline comparison. Close target scores do not override a failed
all-vocabulary check. This report does not assign the discrepancy to a
particular kernel or roundoff mechanism; that would require a separately
specified diagnostic investigation.

The raw-to-centered residual difference reaches `0.0057637691497802734` when
the declared coordinate map is omitted. The map reduces the observed error to
approximately one float32 rounding unit. This is direct measured evidence that
the matching hook names and shapes are insufficient to identify raw numerical
coordinates.

## Fixed inputs and meaningful limits

The run reuses the four authored v0.3 engineering fixtures:

| Prompt | Target | Forward input positions with BOS |
|---|---|---:|
| `The ceramic cup was placed beside the` | ` plate.` | 9 |
| `A small rover stopped when its battery became` | ` empty.` | 10 |
| `The librarian sorted the returned books by` | ` title.` | 10 |
| `After the rain, the narrow path was covered in` | ` mud.` | 12 |

Prompt and target are tokenized separately. The forward input includes all
tokens except the last target token, as required for teacher-forced scoring.
BOS ID 50256 is explicitly prepended; both frameworks independently produce
exactly the same token IDs. Token counts and per-example ID fingerprints are
recorded. These are not new independent holdout samples, and their overlap
with the model's or external SAE's training data is unknown.

The intervention adds `0.01` to coordinate zero at the last prompt position.
The centered reference receives the centered version of that delta. The HF
target-score changes were negative on the cup and rover continuations and
positive on the book and path continuations:

| Continuation | HF score change |
|---|---:|
| ` plate.` | `-0.0000514984130859375` |
| ` empty.` | `-0.0002675056457519531` |
| ` title.` | `+0.00016188621520996094` |
| ` mud.` | `+0.00006914138793945312` |

These small effects are fixture-specific and sometimes comparable to
cross-framework numeric discrepancies. They do not identify a semantic feature,
demonstrate robust causal importance, or establish an ability improvement.
The intervention coordinate and magnitude were not chosen for positive scores.

## External SAE coordinate observations

Both frameworks' captured activations were fed into the pinned source formula:

```text
features = ReLU((x - b_dec) @ W_enc + b_enc)
reconstruction = features @ W_dec + b_dec
```

This run executes the formula explicitly. It does not claim execution of the
upstream SAELens package. Its provenance is the pinned SAELens
[standard SAE implementation](https://github.com/decoderesearch/SAELens/blob/16f5346208e084f518d362de2804f1918735d87e/sae_lens/saes/standard_sae.py)
and [input processing implementation](https://github.com/decoderesearch/SAELens/blob/16f5346208e084f518d362de2804f1918735d87e/sae_lens/saes/sae.py).
The earlier [v0.3 reference](external-sae-reference-validation.md) separately
checked the imported representation against that source formula.

| Observed maximum | Value |
|---|---:|
| Raw HF versus raw TL SAE feature error | `0` |
| Raw HF versus raw TL SAE reconstruction error | `0` |
| Centered HF versus centered TL SAE feature error | `4.7683716e-7` |
| Centered HF versus centered TL SAE reconstruction error | `2.3841858e-7` |
| SAE feature change between raw and centered inputs | `0.07918655872344971` |
| SAE reconstruction change between raw and centered inputs | `0.10228511691093445` |

Raw and centered activations also produced different active-feature sets.
The support disagreement fraction ranged from about `2.03e-5` to `2.85e-5`
over all positions and 24,576 features; this small fraction reflects the large,
sparse dictionary and should not be read as a large percentage of active
features. Exact counts per sampled token and reconstruction errors are retained
in the report.

The source SAE's training loader is not recoverable from these measurements.
Both candidate coordinate profiles can produce finite, plausible
reconstructions. Lower reconstruction error on four reused fixtures cannot
establish which profile was used during training. The source metadata does not
pin its training model revision or folding/centering flags. Consequently source
training preprocessing remains null, the imported binding is not promoted, and
training overlap remains null.

## Artifacts and implementation identities

The model and SAE are exactly the public artifacts used by the
[v0.3 pinned reference](external-sae-reference-validation.md#fixed-artifacts):

| Artifact | Immutable identity |
|---|---|
| `openai-community/gpt2` | Revision `607a30d783dfa663caf39e06633721c8d4cfcd7e` |
| GPT-2 `model.safetensors` | SHA-256 `248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707` |
| `chanind/sae-lens-upload-demo` | Revision `6544cd0850f3da0c0e57a746b815fec922acebe2` |
| SAE weights | SHA-256 `0f59f9b8baa40b8ae042b731f801b41115e3aea38bb12d9ec304fd323e32c0a5` |
| SAE config | SHA-256 `da2bd812bc9d9b5aeed5a2f13027b1aa3a012d411e98c6540abbdde8d6057a3a` |
| `transformer_lens-2.16.1-py3-none-any.whl` | SHA-256 `fd59ab8c08d864d93a48f4e40ad20f437fc903e037e320cfd28c8d3f7a1817ce` |

The wheel contains 72 Python source files, all verified against the installed
files before and after execution. Their individual hashes are included in the
report. Selected audited source identities are:

| Source inside the wheel | SHA-256 |
|---|---|
| `HookedTransformer.py` | `6a65c2fbcd932f029256543c0bf6ec15e796d81de8b39f21053a1a318316217a` |
| `HookedTransformerConfig.py` | `b9c267330c14a188e44b84012168fdfbad19620ed316a3ac6cf5336ea8bbf7c4` |
| `pretrained/weight_conversions/gpt2.py` | `5b826d9d407514f3afa9e645df2f148b339cba333997de3161a5c05d5e078366` |
| `utils.py` | `8e533874c725ee25ce86ff69f7e75adebd8f138a0fe3e1c0e44b9152f829ad0e` |

The legacy reference is intentional. Current TransformerLens 4 removed
`HookedTransformer`, and its default driver wraps a Hugging Face model; see the
official [4.0 announcement](https://transformerlensorg.github.io/TransformerLens/content/news/release-4.0.html).
Using the pinned legacy implementation gives an actual independent forward
implementation for this bounded GPT-2 comparison. It is not a claim of current
TransformerLens API compatibility.

The model has 124,439,808 executable parameters. The run used Python 3.12.16,
Torch 2.15.0+cpu, Transformers 4.57.6, TransformerLens 2.16.1, NumPy 1.26.4,
SciPy 1.15.3, and PyArrow 19.0.1. CPU execution used two Torch threads.
The actual HF attention implementation was `sdpa`; the reference used the
independent legacy TransformerLens attention implementation. Final-source
measurement time was 17.95 seconds, excluding dependency setup and initial
input verification. Process peak RSS was 3,151,208,448 bytes, about 2.93 GiB.
The initial attempt took 21.78 seconds and used 3,145,674,752 peak RSS bytes;
its separate costs remain in the preserved earlier report.

All parameters, buffers, gradients and their presence, gradient requirements,
training flags, hooks, tokenizer state, model configuration, workspace revision,
patch/history, metadata provenance, and CPU RNG were preserved. Both profiles
used cloned state before any upstream processing. All source model/tokenizer/SAE
files and all implementation hashes remained unchanged.

The identical original SAE weight bytes are attributed to the MIT-labelled
`jbloom/GPT2-Small-SAEs-Reformatted` repository at
`57d08a4fd333fbf18caf3fbea63ceeb88e2f50d9`. The modern configuration repository
does not separately declare a license. That distinction is preserved from v0.3;
no blanket MIT assertion is made for the configuration.

## Reproduce

Use a separate Python 3.12 environment with the optional alignment dependencies.
Install CPU Torch first if needed, then:

```bash
python -m pip install -e '.[alignment,dev]'
python -m pip download --no-deps --only-binary=:all: \
  --dest /tmp/nwl-alignment-wheel transformer-lens==2.16.1
```

Reuse the verified v0.3 cache. If the public files have not been downloaded,
the following explicitly downloads only the immutable allowlisted inputs and
verifies their sizes and hashes:

```bash
python -c "from pathlib import Path; from scripts.validate_external_sae_reference import prepare_inputs; prepare_inputs(Path('/tmp/nwl-public-assets'), download=True)"
```

Then execute the offline reference:

```bash
python scripts/validate_framework_alignment_reference.py \
  --cache-dir /tmp/nwl-public-assets \
  --reference-wheel /tmp/nwl-alignment-wheel/transformer_lens-2.16.1-py3-none-any.whl \
  --output /tmp/framework-alignment-attempt-01.json
```

The command first writes `/tmp/framework-alignment-attempt-01.protocol.json`.
Both paths must be new. Input directories reject unexpected files and symbolic
links, and model loading is local-only. The source SAE's named training dataset
is never downloaded or executed.

An exit status of 1 with `status="failed"` is the expected result of the
published strict gate in the recorded environment. It is distinct from
`status="blocked"`, which records a raised compatibility, restoration or
execution error. Neither outcome permits silently changing the frozen input
choices or tolerances. A new run gets new output paths; previous evidence is
retained.

To reproduce a source-correction repetition while preserving the earlier
measurement, use new paths and identify the earlier report explicitly:

```bash
python scripts/validate_framework_alignment_reference.py \
  --cache-dir /tmp/nwl-public-assets \
  --reference-wheel /tmp/nwl-alignment-wheel/transformer_lens-2.16.1-py3-none-any.whl \
  --output /tmp/framework-alignment-attempt-02.json \
  --previous-attempt /tmp/framework-alignment-attempt-01.json \
  --repeat-reason 'implementation preservation/metadata fix; pre-forward logit cap 4194304'
```

The prior report is read under a fixed size bound. Its embedded protocol hash is
verified, and its scientific choices must match the current protocol. Only
implementation-file identities and explicit repetition metadata may differ.
The prior report is not overwritten.

Software checks use small, offline, randomly initialized GPT-2 fixtures with
nontrivial LayerNorm affine values and writer biases:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled \
  python -m pytest tests/test_framework_alignment.py
```

The tests cover actual independent execution, profile conversion, source
ownership before mutation, exact no-op behavior, unsupported settings, foreign
hooks/training flags, token mismatch, bounded inputs, cancellation inside a
temporary hook, and preserved gradients/tokenizer/RNG. Passing these software
tests does not supersede the measured failed gate on the public checkpoint.
