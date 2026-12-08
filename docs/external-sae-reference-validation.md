# Real pretrained external SAE reference

This is an integration measurement using public GPT-2 weights and a public standard/ReLU sparse autoencoder. It checks that the new adapter can import the real files, preserve the supported source formula, run reconstruction and feature interventions, and restore the model afterward. It does **not** establish that this Hugging Face module reproduces the SAE's original TransformerLens activation space, that a feature has a particular meaning, or that a model ability improved.

The reproduction entry point is [`scripts/validate_external_sae_reference.py`](../scripts/validate_external_sae_reference.py). The published measurement is [`docs/evidence/v0.3.0-external-sae-summary.json`](evidence/v0.3.0-external-sae-summary.json). The script records every source hash, relevant implementation hashes, package versions, input strings, observed scores, and restoration checks.

## Observed result: 2026-12-08

The final fixed run completed on CPU float32 with two Torch threads, with unchanged implementation hashes verified before publication. It used Python 3.12.16, Torch 2.15.0+cpu, Transformers 4.57.6, SafeTensors 0.8.0, and NumPy 2.5.5. The full machine-readable values are in the linked evidence; the following values are rounded only for display.

After the release input/output and code-identity guards were finalized, the same four inputs and feature zero were rerun once. The numerical results were identical; the published JSON and costs describe that final verification run. The earlier output remains separate. This repetition adds no independent evaluation samples and did not change inputs, features or settings in response to effects. The English repository revision required a further actual invocation on 2026-12-08 because the runtime file hash changed. All scientific numeric results were again identical; the current JSON and costs come from this invocation. Earlier observed hashes remain identifiable through the [history and provenance record](history-and-language.md).

| Measurement | Observed value |
|---|---:|
| Executable model parameters | 124,439,808 |
| Stored checkpoint elements, including legacy buffers | 137,022,720 |
| Captured final-prompt activations | 4 × 768 |
| Dictionary feature count | 24,576 |
| Encoder maximum absolute error against independent source formula | 1.1920929 × 10⁻⁷ |
| Reconstruction maximum absolute error against independent source formula | 1.1920929 × 10⁻⁷ |
| Reconstruction MSE | 0.000125852445 |
| Squared reconstruction error relative to the decoder-bias reference | 0.00594819408 |
| Explained variance against that reference | 0.994051806 |
| Mean active features per sampled token | 10.5 |
| Features inactive on these four samples | 24,553 |
| Feature 0 activation on each input | 0, 0, 0, 0 |
| Feature 0 removal score change on each input | 0, 0, 0, 0 |
| Scale-one exact baseline score and full prompt-logit equality | All four inputs |
| Independent source-hook versus imported ablation score error | 0 |
| Measurement time, excluding downloads | 17.59 seconds |
| Observed process peak RSS | 2,347,507,712 bytes; approximately 2.19 GiB |

Feature 0 was inactive on all four inputs. Removing it therefore produced no observed effect. This run does not provide evidence that removing an **active** feature changes these prompts, and the feature was not replaced with one chosen after inspecting results. The independent nonzero-bias, active-feature fixture tests cover that mathematical intervention case separately; they are not presented as observations from this pretrained model. Likewise, 24,553 features being inactive on four samples does not establish that those features are globally dead.

Replacing the final prompt activation with the full SAE reconstruction changed the mean target-token log probability as follows:

| Authored example | Baseline score | Reconstruction score change |
|---|---:|---:|
| Ceramic cup / ` plate.` | −3.37657094 | +0.00230241 |
| Rover battery / ` empty.` | −2.67722106 | +0.00796509 |
| Library books / ` title.` | −2.30564356 | +0.01956844 |
| Rain-covered path / ` mud.` | −2.21038580 | +0.00399494 |
| Mean change | — | +0.00845772 |

These small positive changes on four selected continuations are not evidence of a general improvement. The sample is tiny, training overlap is unknown, and this binding's framework and BOS conventions are not verified against training. The run's value is that numerical conversion, measured output effects, and restoration can be checked against real public artifacts without silently equating reconstruction quality with model ability.

All executable parameter/buffer hashes and probe logits matched before and after. No forward hooks remained. Revision stayed 0, workspace history and patch were unchanged, and every model/tokenizer/source-SAE/imported-artifact file hash was preserved. The known-allocation import estimate was 1,158,973,772 bytes, while actual peak RSS was higher; the report intentionally distinguishes these measurements.

## Fixed artifacts

| Artifact | Immutable revision | File | Bytes |
|---|---|---|---:|
| `openai-community/gpt2` | `607a30d783dfa663caf39e06633721c8d4cfcd7e` | `model.safetensors` | 548,105,171 |
| `chanind/sae-lens-upload-demo` | `6544cd0850f3da0c0e57a746b815fec922acebe2` | `blocks.0.hook_resid_pre/sae_weights.safetensors` | 151,096,640 |
| Same SAE repository | Same revision | `blocks.0.hook_resid_pre/cfg.json` | 520 |

The model weights have SHA-256 `248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707`. The SAE weights have SHA-256 `0f59f9b8baa40b8ae042b731f801b41115e3aea38bb12d9ec304fd323e32c0a5`; its config has SHA-256 `da2bd812bc9d9b5aeed5a2f13027b1aa3a012d411e98c6540abbdde8d6057a3a`.

The Hugging Face model APIs supplied the immutable revisions, file sizes, and LFS SHA-256 values. The downloaded bytes were independently hashed. All smaller tokenizer/configuration files are also individually pinned in the script and evidence. The references are the [pinned GPT-2 files](https://huggingface.co/openai-community/gpt2/tree/607a30d783dfa663caf39e06633721c8d4cfcd7e) and [pinned SAE files](https://huggingface.co/chanind/sae-lens-upload-demo/tree/6544cd0850f3da0c0e57a746b815fec922acebe2/blocks.0.hook_resid_pre).

This SAE has an input width of 768 and 24,576 dictionary features, with float32 weights, ReLU, no activation normalization, and `apply_b_dec_to_input=true`. Its dictionary has 18,874,368 encoder coordinates, within the external-import budget. It is substantially larger than the small locally trained dictionaries used by the unit tests. The existing limits for local SAE training were not raised to import it. These settings come directly from the [pinned source config](https://huggingface.co/chanind/sae-lens-upload-demo/blob/6544cd0850f3da0c0e57a746b815fec922acebe2/blocks.0.hook_resid_pre/cfg.json).

### License and attribution

The pinned [GPT-2 model card](https://huggingface.co/openai-community/gpt2/blob/607a30d783dfa663caf39e06633721c8d4cfcd7e/README.md) declares MIT. The SAE weights have exactly the same SHA-256 as `blocks.0.hook_resid_pre/sae_weights.safetensors` in [`jbloom/GPT2-Small-SAEs-Reformatted` at `57d08a4fd333fbf18caf3fbea63ceeb88e2f50d9`](https://huggingface.co/jbloom/GPT2-Small-SAEs-Reformatted/tree/57d08a4fd333fbf18caf3fbea63ceeb88e2f50d9/blocks.0.hook_resid_pre). That original repository's [model card declares MIT](https://huggingface.co/jbloom/GPT2-Small-SAEs-Reformatted/blob/57d08a4fd333fbf18caf3fbea63ceeb88e2f50d9/README.md).

The modern `chanind` configuration repository does not declare a license in its model-card metadata. The import therefore uses `license_id="unknown"`, with the identical weights' MIT attribution recorded separately. This is not a blanket MIT claim for the modern config. The repository distributes only this script, authored evaluation inputs, hashes, aggregate/per-input measurements, and documentation; it does not distribute either downloaded configuration or pretrained weights.

## What the measurements mean

The declared mapping is `blocks.0.hook_resid_pre` to Hugging Face GPT-2's `transformer.drop` output. The importer probes the real model with `hello` and verifies an output width of 768. It stores `binding.status="user_declared_shape_checked"`.

An embedding-stream location and a matching width do not establish equal numerical coordinates. TransformerLens's original loading path can center writing weights, fold layer normalization, and center the unembedding. Its official [compatibility documentation](https://transformerlensorg.github.io/TransformerLens/content/compatibility_mode.html) explains why raw Hugging Face weights and processed TransformerLens weights can expose different activation spaces. This run does not execute TransformerLens or verify the source SAE's exact training loader. The source config also declares `prepend_bos=true`, while this runtime does not automatically prepend BOS to a nonempty prompt. That known input-convention difference is recorded explicitly.

The independent numerical reference is more narrowly defined: it feeds the **same captured Hugging Face activation** into the source formula using `torch.nn.functional.linear`, then compares it with the imported internal representation. The source formula was checked against the pinned SAELens implementation, [standard SAE](https://github.com/decoderesearch/SAELens/blob/16f5346208e084f518d362de2804f1918735d87e/sae_lens/saes/standard_sae.py) and [input processing](https://github.com/decoderesearch/SAELens/blob/16f5346208e084f518d362de2804f1918735d87e/sae_lens/saes/sae.py):

```text
features = ReLU(linear(x - source_b_dec, source_W_enc.T, source_b_enc))
reconstruction = linear(features, source_W_dec.T, source_b_dec)
```

The independent reference directly loads the original source tensors; it does not use the adapter's conversion or forward helper. This validates conversion on actual pretrained tensors and actual model activations. It is not an upstream SAELens-package execution test.

### Prespecified observations

The four authored prompts cover a cup, a rover, library books, and a rain-covered path. Their target continuations and complete text are included in the evidence. They were fixed before examining effects and were not used to fit or select an SAE. Because the external training examples and fingerprints are unavailable, both SAE and base-model training overlap remain unknown; the API's `is_sae_holdout` field must be `null`.

The script uses feature **0**, fixed in advance, at scales **1** and **0**. It never searches for a feature whose removal improves a selected target. Scale one must preserve the baseline target score and full prompt logits exactly. Scale zero removes that decoder component while preserving the reconstruction residual. A second hook, built directly from the original source tensors, independently checks the scale-zero score.

Reconstruction replacement and component scaling affect only the final prompt position. Later teacher-forced target positions are unchanged. Scores are mean target-token log probabilities with separately tokenized prompts and targets; they are not accuracy, an IQ measure, or a broad capability score. Zero feature activation, no effect from ablation, or degraded reconstruction are valid observations rather than reasons to change the feature or input selection.

The evidence records reconstruction MSE, error relative to the source decoder-bias reference, active-feature counts, exact per-input reconstruction score changes, feature-zero activations and effects, numerical errors, and restoration. The reported explained-variance reference is the source decoder bias; it is not an estimate from these evaluation inputs or a recovered training-data mean.

## Runtime compatibility finding

The initial attempt exposed a genuine format compatibility issue in the unmodified runtime. The official GPT-2 checkpoint names its transformer tensors `h.N.*`, `wte.weight`, `wpe.weight`, and `ln_f.*`, while `GPT2LMHeadModel` uses a `transformer.` prefix. It also contains twelve legacy float32 attention-mask buffers. Each mask is exactly a finite, binary lower-triangular matrix of shape `[1, 1, 1024, 1024]`. The checkpoint has 137,022,720 stored elements including these buffers; that is not the executable model's trainable parameter count.

The initial exact-name check rejected the file before any SAE experiment. The runtime now accepts exact names or an unambiguous addition of the model's declared `base_model_prefix`. It preserves complete parameter coverage, including the shared input-embedding/output-head storage. It validates each legacy GPT-2 mask against the exact architecture-derived causal mask and rejects edited mask values rather than pretending they affect every attention backend. The successful run used this checked mapping; the official checkpoint and all hash pins remained unchanged. Its provenance records the renamed parameters and twelve validated derived buffers.

## Reproduce

Install the project's research dependencies in a fresh environment, then run from the checkout:

```bash
python -m pip install -e '.[research]'
python scripts/validate_external_sae_reference.py \
  --cache-dir "$HOME/.cache/nwl-v03-reference" \
  --output /tmp/nwl-external-sae-reference.json \
  --download
```

`--download` authorizes downloading only the listed immutable public files. The script never downloads a pickle checkpoint, executes remote code, or reads the config's named training dataset. Its source cache must be outside the checkout, and the two source directories may contain only the pinned files. Existing files must match the exact size and SHA-256; the script will not overwrite a mismatched cache entry.

For a network-free rerun with those verified files, omit `--download` and choose a new output path:

```bash
python scripts/validate_external_sae_reference.py \
  --cache-dir "$HOME/.cache/nwl-v03-reference" \
  --output /tmp/nwl-external-sae-reference-rerun.json
```

Model execution always sets Hugging Face offline mode, uses local SafeTensors and tokenizer files, and disables remote code. The run uses CPU float32, two Torch threads, a 160-million stored-element runtime cap, and a 4,096 MiB planning budget. The planning budget is a preflight bound for known allocations, not a process-memory guarantee. Process peak RSS is measured separately where supported. A converted artifact is saved in a fresh `external-sae-imports` directory under the chosen cache; it is not written into the repository.

The summary is atomically created at a new path and is never overwritten. Its output path cannot be the cache root or lie inside the pinned `gpt2` or `external-sae` source directories. Relevant implementation files are hashed before measurement and checked again before publishing a completed result; a changed or unreadable implementation file blocks completion. A bounded compatibility or numerical failure likewise produces a summary with `status="blocked"` and exits unsuccessfully. The script does not silently change files, resource limits, features, prompts, or semantics to obtain a favorable result.

### Restoration checks

The successful path hashes all executable parameters and buffers before and after evaluation without making a model-sized copy. It also checks unchanged source-model/tokenizer/SAE file hashes, unchanged imported-artifact hashes, identical probe logits, unchanged workspace revision/history/patch, and restored hooks. These checks establish that the measurement left the loaded model and immutable files intact. They do not prove that a later weight edit will avoid side effects on unmeasured inputs.
