# Public GPT-2 lexical-label hypothesis reference

The fixed study completed on **2026-12-08** and produced a negative result.
Discovery selected SAE feature **65**, but it was inactive on every held-out
prompt. All eight positive holdout examples were false negatives. This does
not validate a sentiment feature, demonstrate a nonzero causal effect, or
establish that the rest of the dictionary lacks useful features.

The complete, authored-input evidence is
[`v0.4.0-semantic-summary.json`](evidence/v0.4.0-semantic-summary.json), generated
by [`validate_semantic_reference.py`](../scripts/validate_semantic_reference.py).
It includes the fixed protocol, all 1,024 candidate summaries, the selected
feature and dose, every holdout observation, artifact and implementation
hashes, runtime provenance, and restoration checks. No result-dependent retry
or replacement feature was used.

The [semantic-validation protocol](semantic-validation.md) documents the
underlying operation. This reference adds an explicit discovery-only feature
selection step; ordinary API/CLI calls require a feature index supplied by the
user and do not search for one.

## Result and its interpretation

| Measurement | Discovery | Holdout |
|---|---:|---:|
| Authored examples | 16 | 16 |
| Positive / negative labels | 8 / 8 | 8 / 8 |
| True positives | 1 | 0 |
| False positives | 0 | 0 |
| False negatives | 7 | 8 |
| True negatives | 8 | 8 |
| Empirical precision | 1.0, from one predicted positive | Undefined; no predicted positives |
| Recall | 0.125 | 0 |
| Specificity | 1 | 1 |
| Balanced accuracy | 0.5625 | 0.5 |

Only the discovery prompt ending in **cheerful** activated the selected
feature. Eight candidate features tied at the maximum discovery balanced
accuracy of 0.5625; the prespecified smallest-index tie rule chose feature 65.
The full candidate table is retained. A high precision value calculated from
one selected positive is not evidence of a complete semantic detector.

The held-out positive adjectives **happy, good, lovely, brilliant, enjoyable,
satisfying, splendid, and impressive** all produced zero activation and were
predicted negative. The eight held-out negative adjectives also produced zero
activation. The one-sided positive-minus-negative mean-activation statistic
was zero, and all 1,000 seeded permutations met or exceeded it, giving the
conditional diagnostic value 1.0. The authored samples do not establish the
exchangeability or population-sampling assumptions needed to interpret this
as a calibrated real-world significance test.

The fixed threshold was zero. The prespecified discovery-positive 75th
percentile injection was also **zero**, because seven of the eight positive
discovery activations were zero. The addition dose was not increased after
seeing this outcome. All holdout removal coefficients were zero as well.

| Condition | Mean period-target score change | Mean comma-preservation score change | Maximum actual activation-change norm |
|---|---:|---:|---:|
| Sham | 0 | 0 | 0 |
| Remove feature component | 0 | 0 | 0 |
| Add fixed feature component | 0 | 0 | 0 |
| Random removal-norm control | 0 | 0 | 0 |
| Random addition-norm control | 0 | 0 | 0 |

These zero changes follow from zero changes to the activation. They do not
show that a nonzero intervention would preserve the model, that the selected
feature is unnecessary in every context, or that the direction could not
affect an output at a different dose. The result's value is the explicit
failure of this selected label hypothesis to generalize to its declared
holdout, with all counterexamples retained. The separate offline tests use
active features and a nonzero decoder bias to check removal and addition
against an independent numerical formula; they are implementation evidence,
not pretrained-model sentiment evidence.

## Choices fixed before the measurements

The protocol uses prompts of the form `The situation felt <adjective>` with
the following author-supplied labels:

| Split | Label | Final adjectives |
|---|---:|---|
| Discovery | 1 | joyful, cheerful, delightful, wonderful, pleasant, excellent, fantastic, superb |
| Discovery | 0 | miserable, awful, terrible, dreadful, unpleasant, horrible, abysmal, disastrous |
| Holdout | 1 | happy, good, lovely, brilliant, enjoyable, satisfying, splendid, impressive |
| Holdout | 0 | sad, bad, ugly, disappointing, upsetting, grim, wretched, appalling |

These 32 examples, labels, candidate indices **0 through 1,023**, score
continuations, and selection rules were declared before loading the study's
activations. The target continuation was `.` and the preservation continuation
was `,` for every row. They measure punctuation log probabilities; they are
not sentiment answers or two separately validated capabilities.

The candidate feature was chosen by greatest discovery balanced accuracy,
then smallest feature index. Within each feature, the threshold predicts
positive when `activation > threshold`; the greatest threshold wins ties in
discovery balanced accuracy. The addition coefficient is the discovery-positive
75th percentile with linear interpolation. These settings were frozen before
any holdout capture. The actual activation-change norm cap was **4**, and the
seed was **1,729** for both the fixed random direction and the 1,000-draw
permutation diagnostic. No threshold, feature, dose, cap, or data was changed
after observing holdout outcomes.

Both random controls add the same oriented random unit direction times the
corresponding positive norm. They are norm-matched comparisons, not an
opposite-signed random removal/addition pair or a null distribution for causal
specificity. All interventions are confined to the final prompt position and
preserve the original SAE reconstruction residual.

The initial declaration is written atomically as a `-predeclared.json` sidecar
before discovery measurement. A separate `-selection.json` sidecar records the
selected index, threshold, dose, all candidate summaries, and hashes before
holdout measurement. The complete summary embeds both stages. Their identities
are:

| Record | SHA-256 |
|---|---|
| Predeclared scientific protocol | `a0080462afb04a12d2b144f9a8eb7a7aa5ae2e6b287c8cc212763b85b8e68631` |
| Frozen discovery selection | `222437448ea7c1b6140661a087935daf603bf7a4348e8f7737de286ac079cfb3` |
| Final semantic-validation plan | `13588d4d7fc77f0e2a85d398fcc51433b50dbbee027f22c8b5074c1fda8b075c` |
| Published complete summary file | `7b103f70cd23e957cd9fc9d61a1031b69561c68b00a4210dac220cdffa2ba437` |

Discovery selection evaluates the captured discovery vectors as one SAE
matrix operation, whereas the semantic operation independently captures and
encodes them individually. Float32 accumulation changes the positive discovery
mean from approximately 0.0063927844 to 0.0063927695. Both observations are
preserved. This numerical difference did not change the selected zero cutoff,
zero injection, or discovery predictions; no values were rounded or substituted
to conceal it.

## Model, dictionary, and scope

The study uses the same immutable public assets and verified file pins as the
[v0.3 external-SAE reference](external-sae-reference-validation.md):

| Artifact | Immutable revision |
|---|---|
| `openai-community/gpt2` | `607a30d783dfa663caf39e06633721c8d4cfcd7e` |
| `chanind/sae-lens-upload-demo`, `blocks.0.hook_resid_pre` | `6544cd0850f3da0c0e57a746b815fec922acebe2` |

The dictionary has 24,576 features and an input width of 768. Only the
predeclared first 1,024 coordinates were candidates. The runtime binding is the
raw Hugging Face GPT-2 module `transformer.drop`. Nonempty prompts do not receive
a prepended BOS token, whereas the external source configuration declares
`prepend_bos=true`. The experiment does not establish equivalence to the
SAE's original training loader, centering, token positions, or preprocessing.
A numerical framework-alignment result on separately defined conventions
does not recover those unknown historical training settings.

At this input embedding-stream location, the last subword and its position
are direct potential explanations for a feature's activation. The experiment
does not establish that a successful detector here would represent abstract
sentiment across contexts. The labels and adjective lists were authored;
some judgments depend on context, and the examples share one template.
Training overlap with both GPT-2 and the external SAE remains unknown.
`is_sae_holdout` therefore remains `null`; “holdout” here means excluded from
this discovery selection.

The pinned GPT-2 model card declares MIT. The downloaded SAE weights exactly
match the MIT-labelled original `jbloom/GPT2-Small-SAEs-Reformatted` weights;
the modern configuration repository does not declare a blanket license. The
import retains `license_id="unknown"`. The linked external-SAE reference gives
the original source URLs, byte hashes, and attribution basis. This repository
publishes authored inputs and measurements, without redistributing pretrained
weights or source configuration files.

## Execution and restoration

The single public invocation used Python 3.12.16, Torch 2.15.0+cpu,
Transformers 4.57.6, SafeTensors 0.8.0, and NumPy 2.5.5. Computation used CPU
float32 and two Torch threads. Measurement, including model loading and final
state/source verification but excluding initial cached-file verification, took
**32.71 seconds**. Observed process peak RSS was **2,206,384,128 bytes**
(approximately **2.05 GiB**). The separate known-allocation planning budget was
4,096 MiB; it is not a peak-memory guarantee or a GPU measurement.

Before/after hashes of all loaded parameters and buffers were identical:
`6469cb1afe148ad8f04539a238920b792ab1e90de7a0157b185fcfd6c3e996af`.
The full probe logits, hooks, revision, workspace patch/history, gradient
flags, training modes, every pinned source file, and every imported-artifact
file were unchanged. Relevant implementation hashes were checked before
selection publication and again after execution. A changed implementation,
source, excessive intervention norm, or nonfinite score would block a
completed reference result.

## Reproduce

Install the research dependencies, then run from the checkout:

```bash
python -m pip install -e '.[research]'
python scripts/validate_semantic_reference.py \
  --cache-dir /path/to/pinned-cache \
  --output /tmp/semantic-reference.json \
  --download
```

`--download` explicitly authorizes fetching only missing pinned assets. Omit
it for an offline run using the verified v0.3 cache. Model loading is always
local-only with remote code disabled. The source cache stays outside the
checkout. The output and its two sidecars must use new paths and cannot be
written into the pinned model or SAE directories.

A rerun uses the same already-published inputs and is numerical reproduction,
not a new independent semantic test. A future hypothesis, feature choice, dose,
candidate universe, or validation objective requires its own declared protocol
and fresh data if independence from this result is claimed.
