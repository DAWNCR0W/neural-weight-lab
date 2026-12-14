# Explicit SAELens import

The v0.3 adapter imports a **local SAELens standard/ReLU inference checkpoint** and makes it usable by the existing reconstruction and residual-preserving feature-intervention evaluator. It reads JSON and SafeTensors. It does not import Python from the artifact, download files, load pickle, or train a dictionary during import.

## Supported contract

The source directory contains `cfg.json` and `sae_weights.safetensors`. The configuration must explicitly specify:

- `architecture: "standard"`;
- `dtype: "float32"` or `"torch.float32"`;
- positive `d_in` and `d_sae` dimensions;
- `normalize_activations: "none"`;
- a boolean `apply_b_dec_to_input`;
- declared `model_name` and `hook_name`, either in the configuration or v6 `metadata`.

When supplied, `activation_fn` and `activation_fn_str` must be `relu`, with empty activation kwargs. A v6 standard configuration may omit these fields because that architecture fixes the activation. `reshape_activations` must be absent or `none`; head slicing and `hook_z` imports are rejected. Finetuning scale and error-term options cannot be enabled.

The weights must contain exactly four finite float32 tensors:

| Name | Shape |
|---|---|
| `W_enc` | `[d_in, d_sae]` |
| `b_enc` | `[d_sae]` |
| `W_dec` | `[d_sae, d_in]` |
| `b_dec` | `[d_in]` |

TopK, BatchTopK, JumpReLU, gated architectures, whitening, layer normalization, expected-average activation scaling, per-feature finetuning scales, and ambiguous legacy configurations require separate adapters or an explicit source-side inference export. Missing normalization settings are not filled by guessing. Training options that do not alter inference, such as the historical learning rate, remain in the preserved source configuration but are not executed.

The current adapter requires the model research runtime to use float32 as well. This keeps the advertised inference arithmetic aligned with the float32 source contract; it does not claim bitwise equality across devices or BLAS implementations.

## Conversion mathematics

For a row activation `x`, the supported source computes:

```text
shifted = x - b_dec     when apply_b_dec_to_input is true
shifted = x             otherwise
features = ReLU(shifted @ W_enc + b_enc)
reconstruction = features @ W_dec + b_dec
```

The existing internal evaluator uses `(x - center) / scale` before its encoder and applies `scale` and `center` after decoding. Import sets the scale to one. With input bias subtraction enabled, it stores the source decoder bias as `center` and a zero internal decoder bias. With subtraction disabled, it uses a zero center and retains the source decoder bias. Encoder and decoder matrices are unchanged.

The independent test reference uses `torch.nn.functional.linear` directly with the source matrices, both bias modes, and nonzero decoder bias. It also compares a real model feature intervention against a separately constructed output hook. Feature scale one is an exact no-op in the tested model because the intervention changes only the selected decoder component while preserving the reconstruction residual.

This contract was checked against the pinned upstream implementation:

- [SAELens v6.54.12 standard encoder/decoder](https://github.com/decoderesearch/SAELens/blob/16f5346208e084f518d362de2804f1918735d87e/sae_lens/saes/standard_sae.py)
- [SAELens input processing and configuration](https://github.com/decoderesearch/SAELens/blob/16f5346208e084f518d362de2804f1918735d87e/sae_lens/saes/sae.py)

These tests establish the implemented conversion's mathematical contract. They are not a SAEBench run or a reproduction of any published semantic-feature result.

## Import and binding

```python
from neural_weight_lab.runtime import ResearchRuntime
from neural_weight_lab.sae_adapters import import_saelens
from neural_weight_lab.tensors import TensorWorkspace
from neural_weight_lab.interpretability import evaluate_sae

with TensorWorkspace("models/my-model") as workspace:
    runtime = ResearchRuntime(workspace)
    imported = import_saelens(
        runtime,
        source_directory="models/my-sae-source",
        destination=".nwl/sae/my-import",
        module="transformer.h.0",
        source_url="https://huggingface.co/owner/sae-repository",
        source_revision="0123456789abcdef0123456789abcdef01234567",
        license_id="unknown",
        probe_prompt="A short prompt",
    )
    measured = evaluate_sae(
        runtime,
        ".nwl/sae/my-import",
        [{"prompt": "A separate evaluation prompt", "target": " answer"}],
        feature_index=0,
        feature_scale=0,
    )
```

The source URL, revision, module and license above are placeholders. Supply the actual immutable source revision and the module whose output is intended to represent that SAE's training activation. Import accepts a 40- or 64-digit hexadecimal revision, a credential-free HTTPS URL without query/fragment, and a bounded declared license identifier. The tool records these declarations; it does not independently authenticate a repository or determine a license from the identifier alone.

A prompt-only forward pass checks the actual selected module's activation width. The imported artifact is then bound to the active checkpoint's base fingerprint, current sparse edits, model/tokenizer metadata, runtime precision and workspace revision. Subsequent edits make that binding stale until the artifact is imported again for the intended state.

**A width match is not proof that two frameworks expose the same activation.** TransformerLens hooks and Hugging Face module outputs may differ because of layer choice, input/output placement, weight centering, layer-norm folding or other model preprocessing. The importer stores `binding.status: "user_declared_shape_checked"`. It never labels the source-model/hook equivalence as verified. Reconstruction and behavioral replacement measurements are required for the proposed binding.

## Training overlap is unknown for an external artifact

The tool does not have the external SAE's training prompt fingerprints. It therefore returns:

```json
{
  "training_overlap_indices": null,
  "is_sae_holdout": null,
  "training_overlap_status": "unknown_external_training_data"
}
```

This remains unknown even when a source config names a training dataset. An empty overlap list would assert a check that did not happen. Locally trained `nwl-relu-sae-v2` artifacts retain their existing text/token fingerprint checks and return true or false according to those checks.

For imported dictionaries, reconstruction variance is reported against an explicitly named reference center (`source decoder bias` or `zero`), rather than calling that reference a measured training-data mean. Feature IDs remain unverified dictionary coordinates.

## Saved files and provenance

The new destination contains:

- `nwl_sae.json`, using schema `nwl-external-sae-v1`;
- `sae.safetensors`, containing the converted six-tensor internal representation;
- `source_cfg.json`, the original source configuration bytes.

The manifest records original config and source-weight SHA-256 values, the converted-weight hash, the declared source revision/license, the source model/hook names, the exact adapter identifier, current model identity, bound revision, probe input-token fingerprint and memory planning quantities in the import result. Loading verifies the retained config bytes, its dimensions and semantics, the converted weight bytes, and the expected centering/unit-scale contract. Hashes detect changed bytes; they do not authenticate the declared author or license.

The source files and original model checkpoint are unchanged. Publication uses a temporary directory and a final rename. Failure or cooperative cancellation before publication removes the temporary directory. After publication the import is a completed artifact, including when a later cancellation request arrives. No existing destination is intentionally overwritten.

API jobs retain `committed: true`, the artifact ID and its directory if subsequent journal publication fails. They report `journal_status: "unconfirmed"` and a visible warning; a missing experiment ID does not mean the SAE was not saved. The CLI similarly exits with status 1 and structured stderr identifying the saved artifact when report publication fails after import. It never overwrites an existing report, including a competing file created after the initial path check. Inspect the existing artifact before repeating an import.

## Resource boundaries

| Resource | Limit |
|---|---:|
| Source JSON | 1 MiB |
| Source/converted SafeTensors file | 256 MiB each |
| Input width | 32,768, subject to the dictionary and activation budgets |
| Dictionary features | 65,536 |
| Encoder matrix coordinates | 32,000,000 |
| Existing evaluation sample limit | 64 |

The larger inference dictionary limit applies only to imported artifacts. Local SAE training remains bounded to 256 features and its original smaller dictionary limit.

SafeTensors names, shapes, float32 dtypes and tensor byte spans are inspected before tensor decoding. The configured `NWL_MEMORY_BUDGET_MB` planning check includes model storage, source bytes, CPU/conversion/device dictionary copies and bounded feature-sample buffers. Forward activations, allocator behavior and other runtime overhead remain outside the estimate, so it is not a peak-memory guarantee. Cancellation is checked around model work and publication, not inside a single operating-system file read or matrix kernel.

## Public artifact example and compatibility limits

The modern config at [chanind/sae-lens-upload-demo, revision `6544cd0`](https://huggingface.co/chanind/sae-lens-upload-demo/tree/6544cd0850f3da0c0e57a746b815fec922acebe2/blocks.0.hook_resid_pre) explicitly specifies the supported standard/ReLU, float32, no-normalization contract. Its 151,096,640-byte weight file has SHA-256:

```text
0f59f9b8baa40b8ae042b731f801b41115e3aea38bb12d9ec304fd323e32c0a5
```

The same weight hash is published in [Joseph Bloom's GPT2-Small-SAEs-Reformatted, revision `57d08a4`](https://huggingface.co/jbloom/GPT2-Small-SAEs-Reformatted/tree/57d08a4fd333fbf18caf3fbea63ceeb88e2f50d9/blocks.0.hook_resid_pre); that repository's model card declares MIT. The upload-demo card does not separately state a license. Preserve the original weight attribution and record the source configuration and weight provenance accurately when using this example. No external weights are bundled with Neural Weight Lab.

The original Bloom config is a legacy file missing several explicit inference settings, and this importer rejects it directly. The modern upload-demo config supplies those settings. This is a documented format difference, not permission to silently add guessed settings to any legacy checkpoint. Public SmolLM2 SAE artifacts using JumpReLU or TopK likewise remain unsupported by this adapter.
