# Choose an expert and edit its weights

Open **Weights** to choose a checkpoint component, preview a numerical change,
and apply it as one reversible operation. A native MoE checkpoint has a
**Layer → Expert → Component** selector. Dense checkpoints use a tensor selector
and the same preview/apply controls.

The [desktop capture](images/v0.9.0-expert-desktop.png) and
[mobile capture](images/v0.9.0-expert-mobile.png) show the v0.9.0 release
workbench using a small untrained Qwen3-MoE checkpoint. They illustrate controls
and exact numerical scope, not language quality or semantic expert identities.

## First manual edit

1. Open a complete local SafeTensors checkpoint on **Start**, then choose
   **Inspect weights**. Inspection and manual editing do not require
   loading the model for inference.
2. Choose a layer, an expert, and a component. **Output weights** is the initial
   component. **Input expansion** and **Input gate** are also available.
   **Exact checkpoint name, shape and storage** shows the precise tensor behind
   the selection.
3. Choose the scope: **Displayed window** or **One selected weight**. The window
   normally shows 16 × 16 values; its exact count and position are shown beside
   the component's total size. Select a matrix cell to choose one coordinate.
4. For a window, choose a percentage preset or enter a percentage. `+5%`
   multiplies every displayed value by `1.05`, including negative values. For
   one coordinate, enter its requested new value.
5. Choose **Preview change**. The server computes the actual dtype-rounded
   values without changing the workspace. Review the exact scope, changed-value
   count, and current/stored values. The main table shows up to three exact samples;
   the disclosure retains up to eight current/requested/stored samples. The
   count describes the complete selected window.
6. Choose **Apply**. The preview is bound to the model session, revision, tensor,
   coordinates and operation. Changing the form or model invalidates it. Apply
   recomputes the proposal and rejects a mismatched or stale preview.
7. Choose **Undo this change** to restore the entire operation, or **Compare
   effects** to evaluate original and edited answers on your examples. The
   comparison includes **all current edits**, including earlier changes in this
   model session. Export a separate checkpoint or patch to keep the result.

The original checkpoint bytes remain unchanged. Undo/Redo uses the existing
bounded sparse history. The API permits at most 65,536 values per window and
250,000 active/history cells under the existing workspace limits; these are
not whole-model editing controls.

## What an expert selection means

Expert IDs identify actual checkpoint structures. They are not names of
discovered abilities. The picker does not label an expert as a coding, Korean,
reasoning or safety expert, infer specialization from a heatmap, or show which
expert is active for a token.

The percentage control scales the **displayed weights**. It is not an entire
expert output multiplier or a routing probability. Input gate projections are
part of an expert's feed-forward computation; they are distinct from the MoE
router that chooses routed experts. Shared experts, where present, have their
own explicit entry rather than being assigned a routed expert number.

| Component label | Native tensor role | Interpretation |
| --- | --- | --- |
| Output weights | `down_proj`, or Mixtral `w2` | Projects intermediate activations back to the hidden dimension |
| Input expansion | `up_proj`, or Mixtral `w3` | Projects hidden activations into the intermediate dimension |
| Input gate | `gate_proj`, or Mixtral `w1` | The expert's internal gated-MLP projection |

Changing only a window of an output matrix cannot be interpreted as scaling the
whole expert. A measured effect on selected prompts does not establish a broad
ability change. Use independent target, preservation and evaluation examples
before deciding whether an edit is useful.

## Supported checkpoint layouts

The catalog validates configuration, exact tensor names, projection shapes,
router shapes, sparse-layer conditions and shared-expert structure. Discovery
uses SafeTensors headers and bounded configuration reads. It does not read
weight values, allocate a model, or execute a tokenizer.

| Native model type | Expert selection | Evidence in this release |
| --- | --- | --- |
| `mixtral` | Separate `w1/w3/w2` projections per routed expert | Native saved-checkpoint catalog tests; existing bounded inference/edit fixtures |
| `qwen2_moe` | Separate gate/up/down projections plus a shared expert | Native saved-checkpoint catalog tests; existing bounded inference/edit fixtures |
| `qwen3_moe` | Separate gate/up/down projections per routed expert | Native saved-checkpoint catalog tests, real-browser edit/compare flow and existing bounded inference/edit fixtures |
| `qwen3_next` | Separate gate/up/down projections plus a shared expert | Native saved-checkpoint catalog tests and a separate CPU fixture for generation, editing an output weight, and undo |
| `qwen3_5_moe_text` and `qwen4_moe_text` | Separate gate/up/down projections plus a shared expert | Stored coordinates, all three projection gradients, edited scores and undo compared with native packed parameters |

Transformers 5.27.1 can combine several files' projections in memory.
The workbench keeps each stored coordinate editable through its own view of
the native parameter. The [upstream conversion rules](https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/conversion_mapping.py)
specify the order of the projections. The [binding tests](../tests/test_native_bindings.py)
check edited predictions and gradients against a separate model.
The catalog uses the actual stored tensor layout. Execution, output-weight
formulas and internal search each have separate model requirements.
[Model families and verification](model-families.md)

Fused, stacked, packed, quantized, custom-code, incomplete or conflicting
layouts do not receive guessed expert slices. The interface explains the
limitation and keeps supported tensor inspection available. Dense and demo
checkpoints say that no MoE expert selector applies. Reopen a converted
checkpoint to check whether its reconstructed weights match a supported expert
layout. [Local checkpoint conversions](conversions.md)

Large catalogs expose layer summaries and fetch component details only for the
selected layer. Changing layers reads its catalog and chosen tensor before
relabeling the visible weights. A failed read preserves the previous target.

Raw tensor lists and selectors show at most 200 choices while keeping the
current target included. **Search all checkpoint tensors** searches the complete
metadata, so a tensor outside the displayed choices remains accessible. The
same search and selection behavior is available in Guided edit.

## Advanced controls and recovery

Use **Weight indices** to move to a zero-based tensor coordinate such as
`2, 3, 18`. The matrix flattens leading dimensions into rows. The selected
weight readout keeps the original indices and the full value. On narrow
screens, inspect the matrix first or use **Edit settings** to jump directly to
the preview controls. Statistics and direct edits are in separate disclosures.

If another tab changes the model or revision, a stale Apply is rejected. The UI
refreshes its numerical state without retrying the mutation. Reopening a model
starts a new session even if its revision is zero again. Changed source files
or metadata require reopening the checkpoint.

An unchanged invalid tokenizer can make execution unavailable while numeric
inspection and editing remain usable. It does not weaken inference provenance
checks or allow a changed checkpoint to reuse a preview.

For a supported MoE catalog, **Guided edit** keeps your selected tensor. If it exceeds a
gradient-analysis limit, the interface explains that limit and lets you choose
another tensor explicitly; it does not silently substitute an unrelated small
tensor for the expert you chose.

## Finite-value preview scope

The reviewed preview flow requires finite current values. It does not preview
repairs of NaN or infinity. The advanced direct single-value editor can replace
such a value with a finite number, and the existing Undo history remains
available. Arithmetic preview operations do not silently reinterpret non-finite
values. No new whole-expert multiplier or semantic expert labels are added.
