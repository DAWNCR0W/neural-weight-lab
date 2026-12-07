# Nine goals: implementation status and next validation

Editing files, measuring outcomes under specific conditions, and guaranteeing properties across all inputs and abilities are different requirements.

| Goal | Working functionality in v0.1 | Remaining scope |
|---|---|---|
| Inspect and edit every weight value | Partial inspection, editing, and export of standard floating-point SafeTensors | GGUF, packed quantization, Float8, and universal format support |
| Output sensitivity of individual weights | Derivatives and measurements of specified target scores on executable models | Every possible input and every tensor size |
| Measure actual performance before and after edits | Target-string log probabilities, greedy generation, and group comparisons | Automated formal coding, mathematical, and language benchmarks |
| Extract candidates related to a particular ability | Within-tensor gradient ranking and ablation on user-supplied examples | Model-wide circuit discovery and causal separation of abilities |
| Automatically classify group semantics | Numerical SVD and activation observations | Validated SAE/VPD and circuit-level semantic hypothesis testing |
| Predict side effects | First-order approximations and measured intervention errors on supplied examples | Distribution changes on unseen inputs and long generations |
| Exact meaning of every weight | Not implemented | A formal definition is needed first, including whether a scalar can have an invariant meaning |
| Perfect prediction of arbitrary edit outcomes | Actual forward results on specified inputs | Exact analysis across all inputs and efficient global guarantees |
| Improve a particular intelligence without losing other abilities | Local constrained directions and measurements on supplied examples | Creating new abilities and guaranteeing no harm to every other ability |

## Priorities for the next phase

### 1. Expand validated evaluation

Add separate holdout JSONL data, isolated code execution, answer comparisons, and an lm-evaluation-harness adapter. Freeze the model revision, scoring rules, sampling seed, and inference settings for comparisons. Success requires reporting actual accuracy together with cost/memory. Higher scores on synthetic training examples must not be relabeled as ability improvements.

### 2. Larger real models

Implement blockwise/directional derivatives instead of full gradients of a selected tensor, CUDA memory budgets, activation checkpointing, a cancellable job queue, and chunked transfer of mmap tensors to devices. Validate peak memory and recovery after failures instead of simply removing conservative limits. Quantized models require separate adapters that preserve their scale/block metadata.

### 3. Input-dependent functional profiles

Measure location-specific effects with activation patching and contrastive datasets. Store feature correlations, removal effects, sufficiency, and replication on other inputs as separate fields. Explanation-generating AI may propose hypotheses, but these must not be labeled verified meanings before experiments are completed.

### 4. SAE / functional parameter decomposition adapters

Integrate external research implementations only after checking model versions, layers, activation shapes, licenses, and resource requirements. Evaluate reconstruction error, behavioral differences between original and replacement models, feature redundancy, and intervention generalization. Renaming an SVD implementation does not make it semantic decomposition.

### 5. Improve constrained editing

Measure the gap between differentiable surrogates and actual task metrics. Evaluate worst per-example/per-group changes, independent holdouts, and cumulative interference from repeated edits rather than only pooled preservation means. Local constraints can be extended with trust regions, directional curvature, line search, and rollback.

### 6. Restricted formal guarantees

First define provable statements over fixed input sets, small subcircuits, or bounded perturbation regions. Do not present bounded-domain guarantees as guarantees over unrestricted inputs. Merely running an edited model is not formal verification.

## UI principles for representing implementation limits

- Numbers must come from data and computation.
- Visualizations must be tied to actual checkpoints and revisions.
- Distinguish sample scores, approximations, measurements, and unverified semantic hypotheses.
- Unavailable analyses must explain their specific limits and reasons.
- Listing multiple algorithms in the UI does not establish completed integration or reproduction.

This repository provides an execution foundation for that research. It does not claim that the new scientific results themselves have already been achieved.
