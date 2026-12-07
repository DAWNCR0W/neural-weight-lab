# Analysis design and reproducibility

## Data flow

```mermaid
flowchart TD
    A["Source SafeTensors"] --> B["mmap + sparse overlay"]
    B --> C["Partial weight views and editing"]
    B --> D["Synchronize execution model"]
    C --> B
    D --> E["Temporary interventions and measurements"]
    E --> F["Restore original state"]
    E --> G["Save inputs, results, fingerprints, and patches"]
    B --> H["Export a separate checkpoint"]
```

Each API process has one active checkpoint. An RLock serializes reads, edits, and experiments so another request cannot change weights during an experiment. When the revision changes, the runtime copies tensors with their overlays into the execution model.

The execution model uses float32 by default, or float64 throughout if the source checkpoint contains an F64 tensor. Storage dtype and execution dtype are treated separately. F16/BF16 weights also use float32 in reference execution, so results are not necessarily bitwise identical to low-precision kernels in other inference engines. Experiment records include the compute dtype and device in `runtime_provenance`.

## 1. Files and editing

SafeTensors consists of an 8-byte header length, JSON metadata, and contiguous tensor data. The engine validates dtype, shape, offsets, total file length, duplicate keys, overlaps, and gaps. Paths in a sharded index cannot escape the checkpoint directory.

The source is a read-only mmap. An edit stores a `{tensor: {flat_index: rounded_value}}` overlay and the values before and after the change. The interface and runtime read source + overlay. A change group commits only after every value has been validated, so overflow in the last cell cannot leave earlier cells partially changed.

BF16 conversion uses round-to-nearest, ties-to-even on float32 bits. Existing files may contain NaN/Infinity, but new edit values may not. Current-window statistics cover finite values only and state their scope.

Patches verify the source shard SHA-256 and pre-edit values. `apply_patch` stops on a conflict with an existing overlay. Constrained proposals use a separate `apply_changes` operation that validates current values and revision, then records the change as one Undo unit.

Source fingerprints include shard filenames, file sizes, and content SHA-256 values. Renaming checkpoint files therefore changes the fingerprint. The active overlay is limited to 250,000 cells; Undo history is limited to 250,000 cumulative changed cells and 1,000 change groups. Changes exceeding these limits are rejected without deleting existing history.

Export copies the source into a temporary file/directory, overwrites only the bytes at edited positions, then publishes to a new destination. It does not assemble the entire model into a single Python array. Only supported config/tokenizer assets are copied; arbitrary scripts and credential files are excluded.

A single `.safetensors` destination receives weights only. Directory exports preserve the shard structure and metadata on the explicit support list. Additional user files or tokenizer assets outside that list are not automatically copied, even if the model needs them. Remote model code and pickle checkpoint execution are unsupported.

## 2. Evaluation objective

For prompt `x` and target token sequence `y=(y₁,…,yₘ)`:

\[
S(\theta;x,y)=\frac1m\sum_{t=1}^{m}\log p_\theta(y_t\mid x,y_{<t}).
\]

This uses teacher forcing: each token receives the target prefix. Multiple examples are aggregated by averaging their per-example mean scores. Longer examples do not receive greater weight. Group aggregates summarize the same scores.

This score differs from generation accuracy, pass@1, or an ability score. Later work may integrate code execution or exact-answer benchmarks, but v0.1 does not claim to implement them.

## 3. Sensitivity and measurement

Compute the autograd gradient `g=∂S/∂w` for selected parameter `w`. Round the requested `δ` to the checkpoint dtype to obtain `δ_eff=cast(w+δ)-w`.

\[
\widehat{\Delta S}=g\delta_{eff},\quad
\Delta S_{measured}=S(w+\delta_{eff})-S(w).
\]

Store both values and the absolute error. A `finally` block restores the exact original execution-model tensor. Analysis does not change the active checkpoint overlay or Undo history.

The derivative of an output with respect to a weight is local to that input, target, and model state. It is not a ground-truth semantic interpretation. A zero effect is also a result for that particular example.

## 4. Candidates, ablation, and activations

- Candidate search: rank coordinates in the selected tensor by `|∂mean(S)/∂w|`. Return the sign as well: a large absolute gradient does not imply that increasing the weight is beneficial.
- Ablation: zero a specified 2D window and reevaluate the same examples. This measures the removal effect under those conditions; it does not prove a unique functional location or a sufficient condition.
- Activations: report the shape, mean, standard deviation, minimum, and maximum observed by actual forward hooks. Statistics are computed after conversion to float32 over the first at most 65,536 elements, with the sample scope stated. This sample limit does not bound the memory needed to produce the full activation tensor. No automatic semantic labels are assigned.
- SVD: show numerical singular directions and approximation errors of a weight matrix. This does not establish that the directions correspond to human concepts.

## 5. Constrained edit proposals

Select at most 4,096 coordinates with large target gradients in the chosen tensor. Let `g` be the target gradient and `A` contain one preservation-example score gradient per row. Use SVD to obtain a basis `V` for the row space of `A`.

\[
d = g - V^\top Vg,\qquad\Delta\theta=\eta\frac{d}{\|d\|_2}.
\]

Under ideal real arithmetic, `A d≈0`. Actual execution introduces dtype rounding, nonlinearity, and numerical error. Temporarily apply the proposal and measure target/preservation score changes, including the maximum absolute change across preservation examples. Return a failure reason if no feasible direction exists.

A proposal may fail to improve the target score or may damage the preservation set. The system reports the measurements directly and does not automatically declare success. `apply` is allowed only in the session/revision used for measurement. Users must supply an independent evaluation set.

This is not a reproduction of a specific paper such as AlphaEdit or CrispEdit. It implements the stated small constrained optimization problem and makes no claim to those papers' performance.

When multiple stored tensor names share one executable parameter, editing just one stored copy can differ from intervening on the shared execution parameter. The runtime rejects gradient-based interventions on parameters with these duplicate stored aliases. Resolve duplicate storage while preserving the model's sharing relationships first.

## 6. Experiment records and state identity

Each experiment records inputs, score definition, results, UTC timestamp, application version, model session, revision, source fingerprint, and weight snapshot SHA-256. A snapshot contains the source fingerprint, revision, and full sparse patch. Identical serialized contents reuse the same snapshot. Undo can restore earlier weight values while producing a separate snapshot if the revision has changed.

Retrieve a patch at `/api/snapshots/{id}` using `weight_snapshot_sha256` from the experiment JSON. Opening the same source checkpoint and applying that patch reconstructs the experiment's weights. Reproducing execution also requires matching model configuration and tokenizer, so `runtime_provenance` records SHA-256 values for tracked configuration/tokenizer files, compute dtype, and device. External changes to those files require reopening the session. Package versions, hardware, and floating-point kernels can also affect results; bitwise CPU/GPU agreement is not guaranteed.

The first snapshot computes checkpoint hashes, incurring read costs proportional to model size. On POSIX, they are cached while file stat identity remains unchanged. Because Windows `st_ctime` may denote creation time, patch creation/verification rechecks content SHA-256 when a cache exists. Windows checkpoint export prepares/verifies the source fingerprint before copying and verifies it again immediately before publication. Routine reads use inexpensive stat checks on all platforms, so they do not guarantee detection of external changes with restored mtime on every screen refresh. Do not modify source files concurrently in another program. Detected changes prevent further experiments in the existing session.

## Primary references

- [Official SafeTensors documentation](https://huggingface.co/docs/safetensors/index)
- [SafeTensors format specification](https://github.com/huggingface/safetensors)
- [PyTorch autograd](https://docs.pytorch.org/docs/stable/autograd.html)
- [Transformers AutoModel and local_files_only / trust_remote_code](https://huggingface.co/docs/transformers/model_doc/auto)

Implementation guarantees are limited to the tested code and its stated scope. These references do not validate the interpretability or performance of the project as a whole.
