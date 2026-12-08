# Nine goals: v0.3.0 implementation status and next validation

As of **2026-12-08**. This document distinguishes working repository features from research still needed. File editing, measuring effects on specific data, and guarantees across all inputs and abilities have different completion criteria. The statuses below do not mean that this program reproduces performance reported in papers.

## Current status of the nine original goals

| Goal | Working scope in v0.3.0 | Remaining scope and assessment |
|---|---|---|
| Inspect and edit every weight value | Partial inspection/editing of F16/BF16/F32/F64 in single and sharded SafeTensors, sparse overlays, undo/redo, patches, and separate checkpoint export | **Implemented within supported formats.** Integer/bool tensors are read-only. GGUF, packed 4/8-bit, Float8, and universal model-format support remain unavailable. |
| Calculate output sensitivity of individual weights | Derivatives of specified input/target scores, per-coordinate measurements, and directional finite-difference/curvature estimates using actual dtype-rounded changes | **Restricted analysis implemented.** No sensitivity map for every input across the full model, general blockwise differentiation of large tensors, or global approximation-error guarantee. |
| Measure actual performance before and after edits | Greedy exact/normalized answer match, token F1, target log probability on explicit splits, source versus cumulative edits, per-example/group/worst changes, paired bootstrap, an optional lm-evaluation-harness adapter, conditional multiple-choice scores, and a pinned ARC importer | **Evaluation foundation implemented.** Broad official public-benchmark runs, isolated code execution, and validation on large models are next steps. |
| Extract weight candidates related to a particular ability | Gradient ranking/ablation on supplied examples, clean/corrupt activation patching, and contrastive activation profiles with discovery/holdout splits | **Conditional candidate extraction implemented.** An activation effect does not establish an independent ability circuit or a scalar weight's unique meaning. |
| Automatically classify the semantics of weight groups | Actually train a small ReLU SAE separately from numerical SVD and measure feature activation, reconstruction, and intervention effects | **Some semantic-validation tools implemented.** SAE features are activation directions. Explicit SAELens standard/ReLU conversion has been added. Automatic semantic classification of weight groups and independent semantic-label validation remain unimplemented. |
| Predict side effects of edits | Local first-order approximations, directional numerical curvature, worst measured preservation-example/group changes, holdout approval of a selected candidate, and previous-target/preservation/final-audit checks for cumulative edits | **Partially implemented within supplied conditions.** Cannot predict every interaction under new distributions, long generations, or cumulative edits. |
| Assign an exact meaning to every weight | An experimental foundation linking inputs, model revisions, interventions, and measurements for testing semantic hypotheses | **Unsolved.** First define what counts as an exact meaning and which statements should survive representational transformations. There is no algorithm assigning invariant meanings to every scalar. |
| Perfectly predict arbitrary weight-edit outcomes | Actual forward comparisons on specified inputs. Separately, exact rational certification of top-1 stability over selected coordinate intervals in a small linear output layer with a fixed activation | **Global goal unsolved.** Certification applies only to the restricted real-valued linear expression, not the full model, floating-point inference, other inputs, or generated sentences. |
| Improve one intelligence without losing other abilities | Projection onto per-example preservation-score tangent constraints, trust radius/backtracking, worst-change criteria, holdout approval or rejection of one candidate, and cumulative constraints/retention matrices for frozen sequential campaigns | **Empirically constrained editing implemented; the general goal remains research.** No guarantee of preserving abilities outside the sample, creating new intelligence, or avoiding harm to every ability. |

See [evaluation](evaluation.md), [editing](editing.md), and [interpretability](interpretability.md) for execution instructions and schemas. The [research notes](research-notes.md) connect the design to the research.

## Next steps completed in v0.3

- **Multiple-choice evaluation:** Distinguish summed, character-normalized, and token-normalized conditional candidate loglikelihood; report accuracy, gold margin, wins/losses, and paired bootstrap. Preserve scientifically meaningful capitalization and reject actual token aliases. [ARC validation](arc-reference-validation.md) uses 64 test questions selected from an official revision with file hashes and a fixed seed. It does not claim preprocessing equivalent to the full official ARC score.
- **Cumulative editing:** Freeze plans of at most 8 steps before measurement; measure previous-target score matrices, loss since acquisition, and cumulative preservation. Only the final candidate that passed step conditions is submitted to final-audit approval, without search retries after rejection. Proposal measurement restores the workspace; application is a separate atomic change. See the [campaign contract](campaigns.md).
- **External SAEs:** Provide a standard/ReLU converter validating original configuration and weight hashes, explicit formulas, and model/module/revision binding. Unknown training overlap is reported as `null`. The [public GPT-2 SAE measurement](external-sae-reference-validation.md) checks formula parity and results on the captured HF activations, not equivalence to the original TransformerLens execution.
- **Real checkpoint compatibility:** Resolve base-model prefixes unambiguously and check that official GPT-2 legacy causal masks exactly match the architecture. Do not pretend that edited derived masks affect execution. Do not convert or overwrite source files.

Next priorities are (1) replicate campaign accuracy/preservation measurements across multiple seeds and tensors, (2) validate external SAEs with hooks, BOS, and centering matched to the original framework, and (3) measure memory, time, cancellation, and OOM behavior for larger models on actual GPUs. Do not invent numbers or completed statuses without the required inputs and environment.

## Progress and next acceptance criteria by priority

### 1. Expand validated evaluation — core implemented; external validation needs expansion

**Implemented in this version**

- Explicitly validate JSON/JSONL `edit`, `validation`, and `holdout` splits. Reject duplicate IDs and repeated normalized prompts even within one split. Group alternative answers to the same input in one example's `answers`.
- Measure exact match, normalized exact match, and whitespace-token F1 under fixed greedy generation settings. Keep mean target-token log probability as a separate metric.
- Compare the source checkpoint with the current cumulative overlay. Restore the edited execution state even if errors or cancellation occur during temporary source-value restoration, without changing workspace revision or edit history.
- Save per-example, per-group, overall, and worst-drop changes. Provide seeded paired-example bootstrap intervals, while declining to construct an interval for a single sample and explaining small-sample/degenerate-interval limits.
- Record model, dataset, patch, and protocol identities, elapsed time, token counts, and forward-pass counts. Separately report literal overlap with known demo training sentences.
- Implement the optional `lm-evaluation-harness` adapter through the actual `LM` interface. Validate summed loglikelihood, rolling scores, and greedy generation contracts, with a regression test running a download-free local task through the full evaluator.

**Next acceptance criteria**

Add external language, mathematical, and reasoning data after checking redistribution terms. Report accuracy, cost, and group-level regressions on model-specific holdouts excluded from editing. String duplicate checks cannot detect semantically equivalent paraphrases or pretraining contamination, so separate data auditing is required. Example files demonstrate functionality; they are not evidence of generalization.

Coding accuracy evaluation requires a separately reviewed execution sandbox. This version does not run model-generated code on the host. Reproducible experiments must also pin language-specific scoring rules, chat templates, and public harness-task preprocessing, versions, and licenses. A holdout repeatedly used for tuning cannot later serve as independent validation.

### 2. Larger real models — small public model validated; GPU and scale expansion pending

**Implemented in this version**

- Measure directional finite differences on selected coordinates without constructing a gradient for the entire selected tensor. Account for different effective positive/negative steps after dtype rounding.
- Provide preflight checks with `NWL_MEMORY_BUDGET_MB`, memory estimates for known buffers, and CUDA memory status when available. On model-loading OOM, clean up the partially loaded execution model while preserving workspace edits.
- Run research jobs with one worker and a bounded queue. Bind them to model sessions/revisions, prevent conflicts with model changes, and check cancellation during long loops. Cancellation completes only after intervention contexts and hooks are restored.
- Retain limits on dataset size, coordinate count, activation size, SAE dictionary size, and generation length. Job states exist within the server session and are separate from completed experiment journals.

**Next acceptance criteria**

CPU generation, edit comparisons, directional analysis, patching, and SAE workflows were run on a pinned **SmolLM2-135M-Instruct with 134,515,008 parameters**. Source hashes and state restoration were checked; increased log probability without higher accuracy and poor small-SAE holdout reconstruction were also recorded. The [real-model validation record](real-model-validation.md) supports integration with a small pretrained model and does not replace the scale-expansion validation below.

Measure peak allocated/reserved memory, time, cancellation latency, and loading/analysis OOM recovery on real GPUs and larger models. Current buffer estimates do not bound peaks including all activations and library intermediates. Cancellation does not forcibly interrupt a running GPU kernel or Python thread.

Blockwise differentiation, activation checkpointing, chunked mmap-to-device transfer, and distributed model execution are not implemented. GGUF and packed quantization require separate adapters and round-trip validation of scales, blocks, and requantization errors. Raising existing size limits alone does not complete large-model support.

### 3. Input-dependent functional profiles — interventions and separate evaluation implemented

**Implemented in this version**

Activation patching connects specified modules, tokens, and features between clean/corrupt inputs. Save clean, corrupted, and patched scores, recovery ratios, and actual position mappings. Clean activations come from prompt-only execution, and interventions are restricted to prompt positions to prevent target-answer token leakage. Recovery ratios with nearly zero denominators are treated as undefined.

Contrastive profiles accept user-supplied binary labels. Candidate features are selected on discovery data, then association and zero-ablation effects are measured separately on a disjoint holdout. Temporary hooks are removed on success, failure, and cancellation.

**Next acceptance criteria**

Compare multiple corruption methods and score definitions, semantically equivalent inputs, and feature-addition interventions. Test necessity, sufficiency, and independent replication separately, and obtain fresh data to validate semantic labels after selecting features. Current associations and removal effects do not establish complete circuits or universal meanings.

### 4. SAE / functional decomposition — small trainer and explicit external ReLU conversion implemented

**Implemented in this version**

Actually optimize a small ReLU SAE on final-prompt-position activations from a specified module. Separate training and holdout inputs, and evaluate reconstruction error, sparsity, dead features, and output changes when replacing original activations with reconstructions. Individual feature interventions change one component while preserving the reconstruction residual.

Save SAEs as SafeTensors plus a manifest. Loading checks the model and edit state, module, shape, feature specification, and provenance metadata. Numerical SVD remains a separate feature.

**Next acceptance criteria**

Explicit SAELens standard/ReLU F32 conversion is implemented, and formula parity, reconstruction, and interventions were measured on a public GPT-2 SAE. Equivalence between the user-selected HF module and the original hook, BOS/centering/folding preprocessing, and external training overlap are not automatically established. Other distribution formats and full equivalence to original frameworks still need validation. TopK/JumpReLU, cross-layer transcoders, functional decomposition of parameters themselves, attribution graphs, and circuit tracing are not implemented.

Next acceptance criteria include formal SAEBench evaluation, stability across dictionary sizes/seeds/models, counterexamples to semantic labels, and intervention generalization on data not used for discovery. Training an SAE alone does not validate every feature's meaning.

### 5. Improve constrained editing — frozen cumulative campaigns and final audits implemented

**Implemented in this version**

Separate normalized target/preserve/holdout prompts. Project directions onto local tangent constraints of per-example preservation scores, and apply the trust radius to effective changes rounded to the dtype. Backtracking checks target improvement and worst-drop conditions across preservation examples/groups, recording every attempt.

Send **only the one selected candidate to the holdout**. Reject it if the holdout conditions fail; do not search another step after seeing that result. The result is a revision-bound proposal, and measurement does not overwrite the checkpoint. Directional numerical-curvature analysis and existing undo/redo remain available.

**Next acceptance criteria**

Evaluate the relationship between the approval log-probability surrogate and actual accuracy. Campaigns that recheck previous goals after every edit are implemented. Next, measure group regressions, long generations, and cumulative interference on larger independent datasets, longer edit sequences, and multiple seeds/tensors/models. The one-candidate rule does not remove selection bias from reusing holdouts across calls. Saved records in the same workspace distinguish overlap with evaluated audits from declared-only overlap, but cannot establish usage outside those records, in deleted records, or in failed runs.

Current projection imposes local constraints on example-score gradients. It does not reproduce ROME/MEMIT editing formulas, AlphaEdit's preserved-knowledge null space, or CrispEdit's curvature operator. Comparisons require separate implementations of each formula, dataset, and evaluation contract.

### 6. Restricted formal guarantees — fixed-activation linear certification implemented

[certificates.py](../neural_weight_lab/certificates.py) **fixes the observed activation `h`** in `z = W h + b` and checks whether every pairwise margin for a selected output remains positive as specified `W` coordinates vary independently within `±epsilon`. Inputs converted to float64 are interpreted as exact binary rationals, and certification decisions use `fractions.Fraction`. Results include exact fractional bounds and assumptions. If the condition cannot be proved, return `unknown`.

The model-connected path supports only the **built-in character demo's final, unshared Linear head**. It binds the current prompt's final-position observation to the revision and rejects shared weights, existing hooks, and other conditions that may invalidate fixed-activation assumptions.

**Next acceptance criteria**

This does not prove robustness to floating-point rounding, upstream weight edits, other prompts, multi-token generation, or loss of abilities. Broader circuits need explicit input domains, error models, and shared-parameter effects, with appropriate verifiers and independent cross-checks. Complete guarantees for all inputs and arbitrary edits remain unsolved.

## Completion and reporting principles

v0.3 results are linked to the [validation record](validation-v0.3.md), [multiple-choice tests](../tests/test_multiple_choice.py), [campaign tests](../tests/test_campaigns.py), and [external SAE tests](../tests/test_sae_adapters.py). Existing implementation validation is linked to [evaluation tests](../tests/test_evaluation.py), [editing tests](../tests/test_runtime_v02.py), [interpretability tests](../tests/test_interpretability.py), [queue tests](../tests/test_jobs.py), and [certification tests](../tests/test_certificates.py). These tests check the specified computations, restoration, and boundaries; they do not establish improved general intelligence or replace large-scale research results.

- Bind numerical results and visualizations to actual checkpoints, revisions, datasets, and computation settings.
- Distinguish sample measurements, numerical approximations, certificates under finite assumptions, and unverified semantic hypotheses.
- Make failures, cancellations, unsupported models, and resource limits visible in results.
- Distinguish introducing a research algorithm's name from completing its implementation and reproduction experiment.
- Judge the next release by reproducible evidence on external data/models, not feature counts or arbitrary progress percentages.
