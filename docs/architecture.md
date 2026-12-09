# Analysis design and reproducibility · v0.6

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

Each API process has one active checkpoint. The workspace's source files and sparse overlay define the current weights; the runtime synchronizes its execution model when the revision changes. Temporary experimental changes do not enter the overlay or Undo history.

The execution model uses float32 by default, or float64 throughout if the source checkpoint contains an F64 tensor. Storage dtype and execution dtype are treated separately. F16/BF16 weights also use float32 in reference execution, so results are not necessarily bitwise identical to low-precision kernels in other inference engines. Experiment records include the compute dtype and device in `runtime_provenance`.

## Execution and job state

| Route | Execution model |
|---|---|
| Existing `/api/predict`, `/api/evaluate`, `/api/sensitivity`, `/api/optimize`, and related routes | Synchronous APIs that measure within the request and return results plus an experiment ID |
| `/api/jobs` | Submit dataset evaluation, directional experiments, guarded editing, activation patching, contrastive profiles, SAEs, and linear-circuit bounds to a sequential worker |
| `/api/jobs/{id}` and `/cancel` | Read status and request cancellation without waiting for the model-operation lock |

`Lab.lock` serializes execution-model synchronization, temporary interventions, restoration, and recording. New jobs check the model session and revision both on submission and immediately before execution. Requests are not executed if another checkpoint or revision has made them stale. While jobs are queued or running, edits, model changes, and existing synchronous analyses are rejected with `409`. Model-state reads also respond rather than wait on lock contention, preventing edits or reads from silently accumulating behind long experiments.

The default queue allows at most 8 active jobs and retains at most 64 job states per session, with one worker. Cancellation is **cooperative**, checked between examples, generated tokens, experiment stages, and SAE steps. Running GPU kernels and threads are not forcibly killed. A job becomes `cancelled` only after temporary weights and hooks are cleaned up. Cancellation arriving after a complete result has been saved does not reclassify a successful experiment as cancelled.

Job states live in server memory and do not resume after a restart. Completed experiment journals, weight snapshots, and SAE artifacts remain on disk. Direct Python API callers must serialize concurrent operations on the same runtime.

## 1. Files and editing

SafeTensors consists of an 8-byte header length, JSON metadata, and contiguous tensor data. The engine validates dtype, shape, offsets, total file length, duplicate keys, overlaps, and gaps. Paths in a sharded index cannot escape the checkpoint directory.

The source is a read-only mmap. An edit stores a `{tensor: {flat_index: rounded_value}}` overlay and the values before and after the change. The interface and runtime read source + overlay. A change group commits only after every value has been validated, so overflow in the last cell cannot leave earlier cells partially changed.

BF16 conversion uses round-to-nearest, ties-to-even on float32 bits. Existing files may contain NaN/Infinity, but new edit values may not. Current-window statistics cover finite values only and state their scope.

Patches verify the source shard SHA-256 and pre-edit values. `apply_patch` stops on a conflict with an existing overlay. Constrained proposals use a separate `apply_changes` operation that validates current values and revision, then records the change as one Undo unit.

Source fingerprints include shard filenames, file sizes, and content SHA-256 values. Renaming checkpoint files therefore changes the fingerprint. The active overlay is limited to 250,000 cells; Undo history is limited to 250,000 cumulative changed cells and 1,000 change groups. Changes exceeding these limits are rejected without deleting existing history.

Export copies the source into a temporary file/directory, overwrites only the bytes at edited positions, then publishes to a new destination. It does not assemble the entire model into a single Python array. Only supported config/tokenizer assets are copied; arbitrary scripts and credential files are excluded.

A single `.safetensors` destination receives weights only. Directory exports preserve the shard structure and metadata on the explicit support list. Additional user files or tokenizer assets outside that list are not automatically copied, even if the model needs them. Remote model code and pickle checkpoint execution are unsupported.

## 2. Scores and independent evaluation

For prompt `x` and target token sequence `y=(y₁,…,yₘ)`:

\[
S(\theta;x,y)=\frac1m\sum_{t=1}^{m}\log p_\theta(y_t\mid x,y_{<t}).
\]

This uses teacher forcing: each token receives the target prefix. Multiple examples are aggregated by averaging their per-example mean scores. Longer examples do not receive greater weight. Group aggregates summarize the same scores.

The separate v0.2 evaluation module also measures `exact_match`, `normalized_exact_match`, and whitespace-token multiset `token_f1` on actual greedy-generated answers. These three metrics range from 0–1 and use different units from log probability. Generated answers are not truncated to the reference answer's length; generation length, stop strings, and normalization rules are fixed in the result.

Each JSON/JSONL example explicitly declares `edit`, `validation`, or `holdout`. Duplicate normalized prompts are rejected even across different splits or answers; alternative correct answers belong in `answers`. This only checks duplicates in the supplied data and cannot identify paraphrases or hidden pretraining examples. Known overlap with the demo training corpus is reported separately.

Compare the source checkpoint with **all current cumulative edits** on the same examples. During source measurement, only edited execution-model coordinates are temporarily restored, then returned to the current state in `finally`. Reports include per-example/per-group changes, worst changes, improved/degraded sample counts, and paired bootstrap intervals. They also explain small samples, degenerate intervals, and single-example groups. Cluster dependence among samples derived from the same document or conversation and multiple comparisons are not automatically resolved.

The optional `lm-evaluation-harness` adapter implements the actual `LM` interface for loglikelihood, rolling loglikelihood, and greedy generation. Harness log probabilities are **sums**; ordinary application scores are **means**. Tokenization boundaries, lengths, and generation options are explicitly validated, and the adapter is bound to the model revision. It does not provide a generated-code sandbox or complete execution of external benchmarks. See [evaluation design](evaluation.md) for formats, statistics, and compatibility.

## 3. Derivatives and directional measurements

Compute the autograd gradient `g=∂S/∂w` for selected parameter `w`. Round the requested `δ` to the checkpoint dtype to obtain `δ_eff=cast(w+δ)-w`.

\[
\widehat{\Delta S}=g\delta_{eff},\quad
\Delta S_{measured}=S(w+\delta_{eff})-S(w).
\]

Store both values and the absolute error. A `finally` block restores the exact original execution-model tensor. Analysis does not change the active checkpoint overlay or Undo history.

The derivative of an output with respect to a weight is local to that input, target, and model state. It is not a ground-truth semantic interpretation. A zero effect is also a result for that particular example.

The new `directional_sensitivity` measures the baseline, positive/negative probes, and test step with forward passes along a user-specified direction of at most 4,096 coordinates. It does not allocate a full selected-tensor gradient or full restoration copy. Dtype rounding may make actual steps asymmetric, so first- and second-order finite differences use effective steps. If rounding changes the direction or the probes fail to bracket the baseline, the prediction stays `null` and the measurement and reason are returned. Numerical curvature is not described as an exact Hessian.

Resource estimates account for model parameters and known analysis buffers, with `NWL_MEMORY_BUDGET_MB` and available CUDA-memory checks. They do not guarantee peak RAM/VRAM including activations, attention, loading intermediates, and allocator fragmentation. If model loading or revision synchronization fails, the partial execution model is discarded and rebuilt on the next request. See [editing design](editing.md) for equations, limits, and error recovery.

## 4. Candidates and internal activation interventions

- Candidate search: rank coordinates in the selected tensor by `|∂mean(S)/∂w|`. Return the sign as well: a large absolute gradient does not imply that increasing the weight is beneficial.
- Ablation: zero a specified 2D window and reevaluate the same examples. This measures the removal effect under those conditions; it does not prove a unique functional location or a sufficient condition.
- Activations: report the shape, mean, standard deviation, minimum, and maximum observed by actual forward hooks. Statistics are computed after conversion to float32 over the first at most 65,536 elements, with the sample scope stated. This sample limit does not bound the memory needed to produce the full activation tensor. No automatic semantic labels are assigned.
- SVD: show numerical singular directions and approximation errors of a weight matrix. This does not establish that the directions correspond to human concepts.

v0.2 adds the following input-dependent protocols.

| Protocol | Observation/intervention scope |
|---|---|
| Activation patching | Transfer activations obtained from the clean prompt alone into specified positions/features of the corrupted prompt; compare clean/corrupt/patched scores |
| Contrastive profile | Select feature candidates by association with discovery labels, then separately report holdout association and actual per-feature zero-ablation effects |
| ReLU SAE | Train a small dictionary on train activations, then measure reconstruction, sparsity, and actual model-replacement effects on a separate holdout |
| SAE feature intervention | Add only a selected decoder-component change to the original activation, preserving the reconstruction residual, and measure the output-score change |

Patching defaults to each prompt's last token and returns the actual mapping. Reference-answer token positions are not transferred. Normalized recovery is computed only when the clean score is meaningfully higher; negative or zero denominators are not presented as recovery rates. Holdout data do not select contrastive candidates, and changing holdout labels does not change discovery candidates.

The SAE is a small linear ReLU implementation restricted to activations collected at the final prompt token. Feature indices are not assigned verified semantic names. Low reconstruction error does not establish semantic separation or preserved model behavior; behavior changes are measured separately. All intervention hooks are removed after success, error, or cancellation. See [interpretability experiments](interpretability.md) for supported shapes, the training contract, and external SAE compatibility.

## 5. Constrained edit proposals

Select at most 4,096 coordinates with large target gradients in the chosen tensor. Let `g` be the target gradient and `A` contain one preservation-example score gradient per row. Use SVD to obtain a basis `V` for the row space of `A`.

\[
d = g - V^\top Vg,\qquad\Delta\theta=\eta\frac{d}{\|d\|_2}.
\]

Under ideal real arithmetic, `A d≈0`. Actual execution introduces dtype rounding, nonlinearity, and numerical error. Temporarily apply the proposal and measure target/preservation score changes, including the maximum absolute change across preservation examples. Return a failure reason if no feasible direction exists.

The original `optimize` returns this small projected proposal and its measurements. It does not automatically approve a proposal as satisfying improvement/preservation conditions.

The new `optimize_guarded` selects coordinates and directions using **target/preserve data only**, then backtracks within an L2 trust radius based on changes rounded to the actual dtype. It measures target gain and the maximum permitted drops for every preservation example/group. Only after selecting a candidate does it evaluate a separate holdout once; failure rejects the proposal without searching additional steps. Rejected proposals have empty `changes`, and the web apply route also rejects them.

A passing proposal only satisfies log-probability conditions on finite examples. Actual task accuracy requires a separate evaluation. Repeatedly inspecting the same holdout while adjusting settings removes its independence. `apply` requires the same model session, revision, and original values used for measurement, and records one Undo unit.

This is not a reproduction of a specific paper such as AlphaEdit or CrispEdit. It implements the stated small constrained optimization problem and makes no claim to those papers' performance.

When multiple stored tensor names share one executable parameter, editing just one stored copy can differ from intervening on the shared execution parameter. The runtime rejects gradient-based interventions on parameters with these duplicate stored aliases. Resolve duplicate storage while preserving the model's sharing relationships first.

## 6. Restricted linear-circuit proofs

`certify_frozen_head` applies only to the built-in demo's final untied `head`. It fixes the observed activation vector and bias at the current prompt's last position, then checks whether strict top-1 remains unchanged as selected weight coordinates vary independently within real intervals `±epsilon`.

The worst pairwise margin against every competing output is computed using exact binary rational arithmetic (`Fraction`). The result is `certified` only if every lower bound is strictly positive; a zero or negative bound yields `unknown`. Display-only floating-point approximations do not determine the verdict. Shared storage, existing hooks, and failure to meet terminal-output conditions are rejected.

This proves an **exact-real affine statement for one fixed activation**. It does not certify floating-point accumulation errors, upstream changes, other prompts, multi-token generation, general Transformers, or preservation of all abilities. Forward measurements and sample conditions from guarded editing are distinct from this mathematical proof. See the [linear-circuit bound in editing design](editing.md#a-bounded-proof-a-frozen-activation-linear-circuit-bound) for the exact statement, equations, and test scope.

## 7. Experiment records and state identity

Each experiment records inputs, score definition, results, UTC timestamp, application version, model session, revision, source fingerprint, and weight snapshot SHA-256. A snapshot contains the source fingerprint, revision, and full sparse patch. Identical serialized contents reuse the same snapshot. Undo can restore earlier weight values while producing a separate snapshot if the revision has changed.

Retrieve a patch at `/api/snapshots/{id}` using `weight_snapshot_sha256` from the experiment JSON. Opening the same source checkpoint and applying that patch reconstructs the experiment's weights. Reproducing execution also requires matching model configuration and tokenizer, so `runtime_provenance` records SHA-256 values for tracked configuration/tokenizer files, compute dtype, and device. External changes to those files require reopening the session. Package versions, hardware, and floating-point kernels can also affect results; bitwise CPU/GPU agreement is not guaranteed.

The first snapshot computes checkpoint hashes, incurring read costs proportional to model size. On POSIX, they are cached while file stat identity remains unchanged. Because Windows `st_ctime` may denote creation time, patch creation/verification rechecks content SHA-256 when a cache exists. Windows checkpoint export prepares/verifies the source fingerprint before copying and verifies it again immediately before publication. Routine reads use inexpensive stat checks on all platforms, so they do not guarantee detection of external changes with restored mtime on every screen refresh. Do not modify source files concurrently in another program. Detected changes prevent further experiments in the existing session.

Evaluation reports also include the dataset fingerprint, split, generation/scoring/bootstrap settings, and library versions. SAE artifacts are stored as `sae/<id>/nwl_sae.json` and `sae.safetensors`. Loading verifies model/overlay/metadata fingerprints, revision, layer, shape, normalization, training settings, data fingerprints, and the weight checksum. Artifacts are not automatically reused across revisions, and overlapping training samples are not labeled independent evaluation. See the [artifact contract](interpretability.md#5-artifact-contract-and-external-dictionaries).

## Additional execution contracts in v0.3

`multiple_choice.py` computes per-candidate conditional loglikelihood sums and explicit character/token normalizations. It rejects inputs with merges across the joint-tokenization boundary or distinct candidates that produce identical tokens. Source comparisons restore temporary values only in the execution model and preserve the current overlay, revision, and history. `benchmarks.py` maps official ARC answer labels to actual candidate indices and selects samples in SHA order under a fixed seed. The CLI records the original Parquet/JSON file hash; caller provenance declarations received by the Python importer are not described as remote-source authentication.

`campaigns.py` freezes the canonical plan hash and checks normalized-text and actual-token overlap across targets, preservation data, step holdouts, and the final audit. It stacks temporary sparse interventions, continues only accepted steps, and records previous-target scores throughout. Loss since acquisition is distinguished from loss relative to a previous best. The final candidate's audit is evaluated once after selection, with no search retries based on its result. Exceptions and cancellation restore temporary values and requires_grad flags. Actual application commits the accepted net changes at the current revision as one atomic change.

Audit reuse annotations inspect only the bounded saved journal in the same workspace. They distinguish evaluated audits from declarations, and compare token fingerprints only under compatible model/tokenizer identities. Normalized-text overlap is checked separately. Uses outside those records and pretraining contamination remain unknown.

`sae_adapters.py` converts the explicit standard/ReLU F32 contract into internal encoder/decoder parameters while preserving original-config/weight hashes and source declarations. `nwl-external-sae-v1` represents unknown external training overlap as `null`. Matching widths alone do not establish equivalence to the original hook. If journal/report writing fails after the SAE files' atomic rename, the result separately reports successful artifact storage and unconfirmed recording, retaining the artifact ID and path.

Additional job kinds are `multiple_choice`, `campaign`, and `sae_import`. Validation endpoints are `/api/datasets/validate-choices` and `/api/campaigns/validate`. They share the existing sequential queue, session, revision, and cancellation contracts. External SAE source paths are restricted to the configured models directory, and the source configuration can be downloaded.

HF checkpoint mapping uses an exact name or a unique name formed by adding `base_model_prefix` once. Every executable parameter must still be backed by actual workspace storage. Official GPT-2 legacy F32 causal masks are accepted only when their values exactly match the architecture's current boolean triangular mask; edited masks are rejected. These masks are not trainable parameters, so source element counts may differ from executable parameter counts. Source weight files are not modified.

## Primary references

- [Official SafeTensors documentation](https://huggingface.co/docs/safetensors/index)
- [SafeTensors format specification](https://github.com/huggingface/safetensors)
- [PyTorch autograd](https://docs.pytorch.org/docs/stable/autograd.html)
- [Transformers AutoModel and local_files_only / trust_remote_code](https://huggingface.co/docs/transformers/model_doc/auto)

Implementation guarantees are limited to the tested code and its stated scope. These references do not validate the interpretability or performance of the project as a whole.

## Model readiness and bounded synchronization in v0.5

`compatibility.py` inspects bounded local metadata and the installed native
causal-model registry. It returns actionable blockers and separates an eligible
load attempt from exact parameter binding and an explicit finite forward check.
`POST /api/models/check` opens a temporary workspace without replacing the active
session; `GET /api/compatibility` describes the current workspace. The latter
shares the normal model-read lock, so status and cancellation remain available
through the independent job endpoints when a long operation holds that lock.

The new `runtime_check` job follows the same session/revision queue contract as
other experiments. Its result is recorded before the UI attempts to refresh
current model metadata. If another job now holds the lock, the completed evidence
remains visible and metadata refresh is deferred until the queue is idle. A
journal failure preserves the completed check in its job with an unconfirmed
persistence status. CLI `check-model` prints a bounded failed report for ordinary
native loader exceptions, creates requested report files exclusively, and uses a
nonzero status when execution is unavailable or verification fails.

`TensorWorkspace.iter_tensor_chunks` yields owned flat arrays of at most
1,048,576 elements with the current sparse overlay applied. It checks the source
identity and workspace revision across iteration, including at exhaustion. A
consumer stopping iteration early has not established the final check. The
runtime consumes the whole iterator while copying into an already allocated
model. Contiguous tensors use direct slices; strided tensors use bounded logical
indices. Tied copies and GPT-2 derived causal masks still have to agree exactly.
Partial synchronization is discarded after failure or cooperative cancellation,
while the workspace edits remain intact. The standalone full-tensor read cap is
unchanged.

This transfer path does not stream or offload the entire native model constructor.
The resource report adds chunk-staging costs to known planning buffers and still
excludes upstream construction/loading temporaries, activation workspaces and
allocator overhead. Actual large GPU loading and recovery need separate evidence.

Basic score-gradient methods temporarily enable the selected parameter and restore
all preexisting `requires_grad` flags in `finally`. They do not accumulate into
existing gradient buffers. Explicit readiness checks also preserve the tested
random-state scope and reject existing forward hooks or non-evaluation modules.
See [the precise model contract](model-compatibility.md) and
[public source-bound validation](multimodel-reference-validation.md).
