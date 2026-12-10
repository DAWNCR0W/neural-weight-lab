# Nine goals: v0.9.0 implementation status and next validation

As of **2026-12-10**. This document distinguishes working repository features from research still needed. File editing, measuring effects on specific data, and guarantees across all inputs and abilities have different completion criteria. The statuses below do not mean that this program reproduces performance reported in papers. The completed v0.7 linked-reference study retains a SmolLM2 complete-answer regression and unchanged Qwen2.5 outputs; neither model demonstrates an accuracy gain.

## Current status of the nine original goals

| Goal | Working scope in v0.9.0 | Remaining scope and assessment |
|---|---|---|
| Inspect and edit every weight value | Partial inspection/editing of F16/BF16/F32/F64 in single and sharded SafeTensors, sparse overlays, undo/redo, patches, and separate checkpoint export | **Implemented within supported formats.** Integer/bool tensors are read-only. GGUF, packed 4/8-bit, Float8, and universal model-format support remain unavailable. |
| Calculate output sensitivity of individual weights | Derivatives of specified input/target scores, per-coordinate measurements, and directional finite-difference/curvature estimates using actual dtype-rounded changes | **Restricted analysis implemented.** No sensitivity map for every input across the full model, general blockwise differentiation of large tensors, or global approximation-error guarantee. |
| Measure actual performance before and after edits | Greedy exact/normalized answer match, token F1, separate target log probability, fixed task suites with native raw/chat identities, independent-task or explicit linked-case uncertainty, case regressions, source versus cumulative edits, partial evidence, an optional lm-evaluation-harness adapter, conditional multiple-choice scores, a pinned ARC importer, and fixed-cell replication | **Bounded multi-task and linked-case evaluation implemented.** Public linked-reference results, broad official benchmark runs, validated paraphrases, isolated code execution, and validation on large models remain next steps. |
| Extract weight candidates related to a particular ability | Gradient ranking/ablation on supplied examples, clean/corrupt activation patching, and contrastive activation profiles with discovery/holdout splits | **Conditional candidate extraction implemented.** An activation effect does not establish an independent ability circuit or a scalar weight's unique meaning. |
| Automatically classify the semantics of weight groups | Train a small ReLU SAE separately from numerical SVD; convert a supported external SAE; test declared feature hypotheses with discovery-only calibration, held-out counterexamples, component removal/addition and controls | **Bounded semantic-hypothesis validation implemented.** SAE features are activation directions. Labels remain unverified hypotheses; automatic invariant semantic classification of weight groups remains unimplemented. |
| Predict side effects of edits | Local first-order approximations, directional numerical curvature, worst measured preservation-example/group changes, holdout approval of a selected candidate, and previous-target/preservation/final-audit checks for cumulative edits | **Partially implemented within supplied conditions.** Cannot predict every interaction under new distributions, long generations, or cumulative edits. |
| Assign an exact meaning to every weight | An experimental foundation linking inputs, model revisions, interventions, and measurements for testing semantic hypotheses | **Unsolved.** First define what counts as an exact meaning and which statements should survive representational transformations. There is no algorithm assigning invariant meanings to every scalar. |
| Perfectly predict arbitrary weight-edit outcomes | Actual forward comparisons on specified inputs. Separately, exact rational certification of top-1 stability over selected coordinate intervals in a small linear output layer with a fixed activation | **Global goal unsolved.** Certification applies only to the restricted real-valued linear expression, not the full model, floating-point inference, other inputs, or generated sentences. |
| Improve one intelligence without losing other abilities | Projection onto per-example preservation-score tangent constraints, trust radius/backtracking, worst-change criteria, holdout approval or rejection of one candidate, and cumulative constraints/retention matrices for frozen sequential campaigns | **Empirically constrained editing implemented; the general goal remains research.** No guarantee of preserving abilities outside the sample, creating new intelligence, or avoiding harm to every ability. |

See [evaluation](evaluation.md), [editing](editing.md), and [interpretability](interpretability.md) for execution instructions and schemas. The [research notes](research-notes.md) connect the design to the research.

## v0.9 expert editing that is usable and precisely scoped

- **Direct expert navigation:** Exact native split-projection layouts for
  Mixtral, Qwen2-MoE, Qwen3-MoE and Qwen3-Next expose layer, expert and component
  choices. Shared experts remain separate. Metadata discovery reads no weight
  values and returns details for one layer at a time. Unknown layouts retain
  supported tensor inspection without guessed expert indices.
- **Reviewed numerical edits:** A cell or displayed window has a server-computed
  preview of stored values, exact count and scope. Apply binds the preview to
  its current session/revision and commits one reversible operation. Stale
  requests refresh the UI without retrying a mutation.
- **A simpler main path:** Selection, Preview, Apply, Undo and Compare remain
  visible; tensor internals and direct edit tools are collapsed. Guided edit
  retains the user's tensor instead of silently choosing an unrelated one.
- **Separate evidence:** Native catalog fixtures, real MoE browser edits and
  a fresh full-source public-model reference verify these paths. Qwen3-Next
  coverage is storage-only. No expert receives a claimed coding/language role;
  window scaling is not an entire-expert gain control or a capability result.

See the [expert workflow](expert-workbench.md), [validation record](validation-v0.9.md)
and [reference contract](v0.9-runtime-reference.md). Whole-expert intervention
semantics, token-level routing visualization, semantic identification, pretrained
MoE scale and useful capability gains remain separate future acceptance gates.

## v0.8 reliability, broader native models and visible termination

- **Tracked executable inputs:** A reproduced external-tokenizer override could
  change input IDs without entering provenance. Declared tokenizer data now binds
  to regular local files, with mutation detection and byte-preserving export.
  This fixes the interpretation of subsequent measurements rather than adding
  a new editing algorithm.
- **Eleven tested native families:** Mixtral, Qwen2-MoE and Qwen3-MoE join the
  eight dense fixtures. Routed and unrouted experts receive independent native
  routing checks, effective edits and restoration. Pretrained MoE scale and GPU
  performance remain separate unfinished gates.
- **Termination evidence beside answers:** Single-dataset and suite comparisons
  expose actual original/edited strings and distinguish observed EOS/stop,
  token limits and unknown historical metadata. Paired stopping transitions and
  score-up/answer-down counts supplement unchanged answer metrics, fingerprints
  and statistics. This addresses the previously observed format/length failures
  without retroactively changing historical scores or claiming a new gain.
- **Editor correctness and browser verification:** Context-bound drafts and
  focus survive harmless redraws. Rendered Chromium verification complements
  backend/DOM tests with native forms, keyboard flows and four viewport widths.
- **Current-source engineering evidence:** A fixed authored reference repeats
  three public checkpoint integrations and checks the new diagnostics. Inputs,
  edits and source identities are frozen before execution; prior observations
  remain historical. This does not satisfy independent semantic paraphrase,
  broader capability or large-GPU acceptance criteria below.

See [validation](validation-v0.8.md), [reference contract](v0.8-runtime-reference.md)
and [research decisions](v0.8-research-sources.md). The next experiments retain
fixed policies, independent input validation and actual generated-answer
outcomes; more software checks do not substitute for those research gates.

## Related-input evaluation implemented in v0.7

- **An explicit sampling unit:** The new v2 suite requires stable authored
  example IDs and a balanced case map with exactly one selected example per
  task in each case. Every selected example belongs to exactly one case. No
  relationship is inferred from text, descriptive group labels or row order.
  Existing independent-task v1 behavior and fingerprints remain unchanged.
- **Joint uncertainty and visible regressions:** Each case averages its fixed
  task members' paired correctness changes. Bootstrap resampling carries all
  members of a case together. Case counts stay separate from answer-pair counts;
  correlated task duplication does not create extra independent observations.
  All-correct cases, individual regressions, worst cases and complete answer
  changes remain visible. Correctness consistency can include entirely wrong
  answers and does not establish truth or semantic agreement.
- **A bounded acceptance gate completed:** Tests check correlated duplication,
  opposite changes within each case, identity/order invariance, authored-ID
  requirements, incomplete evidence and restoration. The existing UI/API/CLI
  paths support the new contract. The full optional Python environment passes
  **978 tests with no skips in 81.92 seconds**, including **6 dedicated API/CLI
  integration tests**. The web suite passes **50 named DOM groups**
  against the actual backend, including explicit case setup, metadata
  preservation, a real linked comparison, history and exact downloads. Visual
  rendering and assistive-technology validation remain separate work.
- **A simple optional workflow:** **Compare effects → Task suite → Related
  inputs** adds case IDs inside a collapsed section. Added inputs remain
  unassigned, removing inputs explicitly removes their links, and invalid maps
  remain available for correction. A linked suite uses the existing model
  compatibility and generation runtime; it adds no new checkpoint format or
  large-model execution guarantee.
- **Completed fixed-instruction measurement:** The [source-bound study](linked-reference-validation.md#completed-linked-reference-attempt01)
  reuses each fixed prior policy on 20 cases excluded from recorded prior
  IDs/passages/token contexts. SmolLM2 changes from 15/40 to 14/40 strict matches
  (-2.5 percentage points, 95% case interval [-7.5, 0]); Qwen2.5 stays at 25/40
  with identical completions and a degenerate [0, 0] interval. Both pass full
  declared restoration checks. Models remain separate, and wordings are kept
  together during resampling. The two authored forms preserve the original
  question and passage but have not been validated as semantic paraphrases or
  entity-level knowledge portability probes.
- **Verifiable publication:** The bounded linked bundle preserves redacted
  task/case observations and source/policy provenance with exact reconstruction
  hashes. Release acceptance also requires the three original hosted artifact
  ZIPs in a separate attributed archive, alongside the wheel, source archive
  and checksum manifest. Raw model weights and caches are excluded.

The [linked-suite contract](linked-evaluation.md) states the statistical
assumptions and bounds; the [v0.7 source review](v0.7-research-sources.md) explains
the research choices. This completes the software gate and one bounded
public-model measurement for shared-case evaluation. Larger disjoint cohorts,
independently validated semantic probes and additional public models remain
distinct acceptance gates. Case IDs
do not prove independence, and a newly worded previously observed case does not
become a fresh holdout.

## Generated-answer suites and input integrity in v0.6

- **Several fixed tasks, one explicit comparison:** Declare up to eight tasks and 256 selected examples, with at most 1,024 declared rows. Prepare every task before scientific scores; compare original weights with the same initial current overlay. Keep task-level accuracy and regressions visible. The primary interval resamples paired questions within each fixed task; it does not estimate uncertainty over all abilities or model architectures.
- **Explicit native chat:** Raw stays the default. Generated-answer evaluation can use a local native chat template, optional system message, named template and supported thinking option. Freeze exact rendered inputs and token IDs. Preserve named-template source files on export. Reject known stochastic tokenization and do not duplicate special tokens or silently truncate inputs.
- **Consistent decoding:** Actual evaluation honors the native generation-config EOS list. Source and current receive the same frozen input and decoding settings. Changed format, correct-label likelihood and generated-answer correctness remain distinct quantities.
- **Retained observations:** Failures and cancellation preserve completed tasks and available current-task baseline evidence with no suite aggregate. Completed observations remain available if journal/output persistence fails. The UI keeps task setup under Compare effects, with collapsed format settings, progress and downloadable incomplete evidence.
- **Source-bound public study:** The [generated-answer reference protocol](generation-suite-reference-validation.md) freezes two public tasks, two pinned models, a campaign and two controls before final outcomes. Historical ARC IDs are excluded, and exact executed sources are archived before inference. Completed hosted recovery-attempt03 retains the SmolLM2 policy regression (1/32 to 0/32), unchanged Qwen2.5 answers (11/32), controls and complete restoration checks. The immutable [v0.6 predeclaration](evidence/v0.6.0-scientific-predeclaration.json) explicitly excludes universal preservation and task/model-population claims.
- **Auditable recovery and distribution:** The unavailable original generation record, preserved original integration summary and incomplete local attempt02 remain distinct from completed hosted attempt03. The corrected source passes all eight recorded integration checks for each of GPT-2, SmolLM2 and Qwen2.5. A shared 17-file pre-inference archive covers the exact 11-file integration subset. The [recovery record](v0.6-recovery.md) binds the 14-part numerical bundle and six original artifact ZIPs, retained with attribution in a separate release asset beyond Actions' 30-day expiration.

The [v0.6 source review](v0.6-research-sources.md) links native input protocols,
autoregressive evaluation, locality metrics and portability to concrete
implementation decisions. A completed software path or a higher continuation
score does not by itself establish improved generated-answer ability. The
current recovery preserves that distinction: SmolLM2's likelihood improves
while a complete-answer formatting regression lowers its measured accuracy.
The intended cohort was already observed; recovery attempts are not new
independent holdouts and are never pooled to increase the sample size.

## Practical execution and workflow work in v0.5

- **Truthful model readiness:** Metadata preflight, exact parameter-binding state and the explicit one-token forward result are separate. Preview a candidate without changing the active session; expose actionable dependency, tokenizer, architecture, device and resource blockers. Inference failures leave checkpoint inspection accessible.
- **Multiple native causal families:** Dedicated real upstream fixtures cover GPT-2, Llama, Qwen2, Qwen3 dense, Gemma2, OPT, GPT-NeoX and Phi-3. Validate score parity, generation, a nonzero gradient, temporary interventions, actual sparse edit propagation, undo and source restoration. This is architecture integration, not pretrained quality evidence. See [model compatibility](model-compatibility.md).
- **Simpler user flows:** Start, Weights, Compare effects and Guided edit provide the main routes. Common evaluation and guarded-edit inputs use structured rows. Advanced protocols remain grouped by purpose, with explicit capability restrictions, persistent errors, queued cancellation and downloadable evidence. The [UI record](ui-workflows.md) separates actual backend/DOM checks from unavailable visual-browser verification.
- **Runtime state correctness:** Restore preexisting gradient flags, honor native generation EOS lists and declared context limits, and normalize runtime output structure without changing source configurations. Explicit checks preserve tested RNG state and reject existing hooks or training-mode modules.
- **Additional pretrained and editing evidence:** The [multi-model reference protocol](multimodel-reference-validation.md) pins GPT-2, SmolLM2 and Qwen2.5 sources and separates integration measurements from a fixed Qwen/ARC policy-versus-control study. Original attempts and failures remain visible. Historical v0.4 records retain their original source identities.

All three public checkpoints complete actual generation, sensitivity, sparse-edit propagation and exact within-run restoration. The initial Qwen failure exposed a large-embedding materialization defect; bounded synchronization fixes that path while complete model loading remains required. The fixed Qwen editing study accepts one of two campaign steps, but baseline, policy and matched opposite-sign control all retain 23/32 primary-score answers. Its gold-margin interval spans zero and some individual scores regress. This neutral result motivates the next task/decoding comparisons; it does not demonstrate a capability gain.

The [v0.5 primary-source review](v0.5-research-sources.md) connects real decoding, preservation, multi-fact probes and response-subspace work to explicit acceptance gates. Citing SEED, PRISM or UltraEdit does not implement those methods or reproduce their results.

## Next steps completed in v0.4

- **Fixed-condition replication:** Freeze 1–12 campaign conditions before common multiple-choice outcomes. Keep every rejected cell as an unchanged-baseline policy; failed/cancelled studies preserve partial evidence and have no aggregate. The paired interval resamples shared question IDs for the fixed-cell mean. Actual [SmolLM2/ARC replication](replication-reference-validation.md) uses three data-selection seeds, two tensors and fresh test IDs excluding the previous 64; it does not claim six independently trained models.
- **Independent framework execution:** Run pinned actual TransformerLens beside local CPU float32 HF GPT-2, compare exact BOS/token IDs, raw/centered layer-zero residuals, full log probabilities and a fixed intervention. Preserve source values, gradients, hooks, tokenizer configuration and RNG. The [public measurement](framework-alignment-reference-validation.md) retains a strict failed tolerance, and original external SAE training coordinates remain unknown.
- **Declared semantic hypotheses:** Fix the feature before held-out capture; fit optional threshold and injection only on discovery examples. Record confusion/counterexamples, exact sham, decoder-component removal/addition, matched random controls, preservation effects and re-encoded drift. The [public authored study](semantic-reference-validation.md) preserves negative results and lexical confounds. It is not automatic semantic labeling or an official SAEBench evaluation.
- **Failure and reuse evidence:** Retain bounded failed/cancelled replication reports in jobs and attempt journal persistence; never average surviving cells. Include returned replication audits in later reuse annotations. Compare new semantic discovery/holdout prompts with previously evaluated semantic holdouts under explicit text/token identity rules. Cancelled queued closures are removed immediately from a bounded physical queue.
- **User-facing integration:** Add all three protocols to API, CLI and English UI, including visible partial failures. Add a separate actual optional-framework CI gate alongside core and harness verification. Package reproduction scripts and aggregate evidence without source weights or raw ARC question text.

## Prior steps completed in v0.3

- **Multiple-choice evaluation:** Distinguish summed, character-normalized, and token-normalized conditional candidate loglikelihood; report accuracy, gold margin, wins/losses, and paired bootstrap. Preserve scientifically meaningful capitalization and reject actual token aliases. [ARC validation](arc-reference-validation.md) uses 64 test questions selected from an official revision with file hashes and a fixed seed. It does not claim preprocessing equivalent to the full official ARC score.
- **Cumulative editing:** Freeze plans of at most 8 steps before measurement; measure previous-target score matrices, loss since acquisition, and cumulative preservation. Only the final candidate that passed step conditions is submitted to final-audit approval, without search retries after rejection. Proposal measurement restores the workspace; application is a separate atomic change. See the [campaign contract](campaigns.md).
- **External SAEs:** Provide a standard/ReLU converter validating original configuration and weight hashes, explicit formulas, and model/module/revision binding. Unknown training overlap is reported as `null`. The [public GPT-2 SAE measurement](external-sae-reference-validation.md) checks formula parity and results on the captured HF activations, not equivalence to the original TransformerLens execution.
- **Real checkpoint compatibility:** Resolve base-model prefixes unambiguously and check that official GPT-2 legacy causal masks exactly match the architecture. Do not pretend that edited derived masks affect execution. Do not convert or overwrite source files.

Next priorities after the v0.7 linked-case implementation and fixed study are:

| Priority | Concrete next experiment or implementation | Acceptance criterion |
|---|---|---|
| 1. Portability and broader editing evidence | Expand the completed fixed-instruction study to independently validated same-entity/paraphrase probes, longer outputs and disjoint cohorts using linked cases where appropriate | Retain fixed policies, every condition, complete-answer correctness, format/termination effects, regressions, cost and case-level uncertainty. Validate semantic relationships independently and never retune or select a winner on the final test |
| 2. Identifiable SAE training space | Obtain an artifact with explicit original training BOS/hook/folding/centering metadata or train a small matched artifact | Execute that exact pipeline, compare activations and interventions independently, and bind the artifact only if the predefined contract passes |
| 3. Semantic replication | Use independently authored/curated labels, paraphrases and negative controls across layers and dictionary sizes | Freeze candidate selection before holdout; reproduce detection and target/preservation effects across disjoint inputs; retain absorption and counterexamples; measure metric repeatability |
| 4. Numerical alignment diagnosis | Isolate attention/softmax rounding causes of the raw GPT-2 maximum-error miss | Keep existing failed evidence immutable. A new protocol may declare different kernels/metrics before new inference, but must not retroactively widen the old tolerance |
| 5. Actual GPU scale | Measure larger-model load/analysis memory, cancellation latency and OOM recovery | Record device, driver, kernels, dtype, context, peak allocated/reserved memory and restored state from real hardware. This environment exposed no CUDA device |

These are unfinished acceptance gates, not claims about results that have already occurred. Algorithm names or larger configured limits do not satisfy them.

## Progress and next acceptance criteria by priority

### 1. Expand validated evaluation — core implemented; external validation needs expansion

**Implemented in this version**

- Explicitly validate JSON/JSONL `edit`, `validation`, and `holdout` splits. Reject duplicate IDs and repeated normalized prompts even within one split. Group alternative answers to the same input in one example's `answers`.
- Measure exact match, normalized exact match, and whitespace-token F1 under fixed greedy generation settings. Keep mean target-token log probability as a separate metric.
- Compare the source checkpoint with the current cumulative overlay. Restore the edited execution state even if errors or cancellation occur during temporary source-value restoration, without changing workspace revision or edit history.
- Save per-example, per-group, overall, and worst-drop changes. Provide seeded paired-example bootstrap intervals, while declining to construct an interval for a single sample and explaining small-sample/degenerate-interval limits.
- For explicitly linked fixed tasks, resample complete cases and retain case-level outcomes under the balanced v2 contract. Decline an interval for one case regardless of how many related answers it contains. Keep failed/cancelled membership attached to partial results without treating surviving tasks as a complete design.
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
- Retain limits on dataset size, coordinate count, activation size, SAE dictionary size, and generation length. Job states exist within the server session. Complete experiments and incomplete replication evidence are persisted separately when journal writes succeed; an unconfirmed write remains explicit.

**Next acceptance criteria**

Historical CPU generation, edit comparisons, directional analysis, patching, and SAE workflows were run on a pinned **SmolLM2-135M-Instruct with 134,515,008 parameters**. Source hashes and state restoration were checked; increased log probability without higher accuracy and poor small-SAE holdout reconstruction were also recorded. The [real-model validation record](real-model-validation.md) supports integration with a small pretrained model and does not replace the scale-expansion validation below.

Measure peak allocated/reserved memory, time, cancellation latency, and loading/analysis OOM recovery on real GPUs and larger models. Current buffer estimates do not bound peaks including all activations and library intermediates. Cancellation does not forcibly interrupt a running GPU kernel or Python thread.

v0.5 synchronizes checkpoint-backed execution tensors in owned chunks of at most 1,048,576 elements, including dtype conversion, sparse overlays, tied aliases, derived masks and bounded strided copies. The original 100-million-element full-materialization limit remains in place. This solves large individual tensors during workspace-to-runtime synchronization; the native Hugging Face constructor still loads the complete execution model and has separate temporary allocations. Blockwise differentiation, activation checkpointing, complete model streaming/offloading, and distributed execution are not implemented. GGUF and packed quantization require separate adapters and round-trip validation of scales, blocks, and requantization errors. Raising size limits alone does not complete large-model support.

### 3. Input-dependent functional profiles — interventions and separate evaluation implemented

**Implemented in this version**

Activation patching connects specified modules, tokens, and features between clean/corrupt inputs. Save clean, corrupted, and patched scores, recovery ratios, and actual position mappings. Clean activations come from prompt-only execution, and interventions are restricted to prompt positions to prevent target-answer token leakage. Recovery ratios with nearly zero denominators are treated as undefined.

Contrastive profiles accept user-supplied binary labels. Candidate features are selected on discovery data, then association and zero-ablation effects are measured separately on a disjoint holdout. Temporary hooks are removed on success, failure, and cancellation.

**Next acceptance criteria**

The v0.4 semantic protocol adds residual-preserving component removal/addition, exact sham, matched random controls, counterexamples and preservation scores after discovery-only calibration. Next compare semantically equivalent inputs, corruption methods and independent labeling. Local component effects do not establish complete necessity/sufficiency, complete circuits or universal meanings.

### 4. SAE / functional decomposition — small trainer and explicit external ReLU conversion implemented

**Implemented in this version**

Actually optimize a small ReLU SAE on final-prompt-position activations from a specified module. Separate training and holdout inputs, and evaluate reconstruction error, sparsity, dead features, and output changes when replacing original activations with reconstructions. Individual feature interventions change one component while preserving the reconstruction residual.

Save SAEs as SafeTensors plus a manifest. Loading checks the model and edit state, module, shape, feature specification, and provenance metadata. Numerical SVD remains a separate feature.

**Next acceptance criteria**

Explicit SAELens standard/ReLU F32 conversion is implemented, and formula parity, reconstruction, and interventions were measured on a public GPT-2 SAE. v0.4 adds actual independent GPT-2/TransformerLens comparisons for explicit raw and centered profiles. Original external SAE training metadata still omits the preprocessing choice, so successful finite numerical comparisons do not establish the correct original training-space binding or training overlap. Other distribution formats and full equivalence to original frameworks still need validation. TopK/JumpReLU, cross-layer transcoders, functional decomposition of parameters themselves, attribution graphs, and circuit tracing are not implemented.

Next acceptance criteria include carefully versioned SAEBench evaluation with metric-reliability checks, stability across dictionary sizes/seeds/models, and independent intervention generalization. Counterexamples to declared labels are now reported explicitly; the bounded authored study does not substitute for those broader benchmarks. Training an SAE alone does not validate every feature's meaning.

### 5. Improve constrained editing — frozen cumulative campaigns and final audits implemented

**Implemented in this version**

Separate normalized target/preserve/holdout prompts. Project directions onto local tangent constraints of per-example preservation scores, and apply the trust radius to effective changes rounded to the dtype. Backtracking checks target improvement and worst-drop conditions across preservation examples/groups, recording every attempt.

Send **only the one selected candidate to the holdout**. Reject it if the holdout conditions fail; do not search another step after seeing that result. The result is a revision-bound proposal, and measurement does not overwrite the checkpoint. Directional numerical-curvature analysis and existing undo/redo remain available.

**Next acceptance criteria**

Evaluate the relationship between the approval log-probability surrogate and actual accuracy. Campaigns that recheck previous goals after every edit are implemented. v0.4 adds fixed multiple-seed/tensor replication on a new common ARC subset. Next measure group regressions, long generations and cumulative interference on larger independently selected datasets, longer edit sequences and additional models. The one-candidate rule does not remove selection bias from reusing holdouts across calls. Saved records in the same workspace distinguish overlap with evaluated audits from declared-only overlap, but cannot establish usage outside those records, in deleted records, or in unreported portions of failed runs.

Current projection imposes local constraints on example-score gradients. It does not reproduce ROME/MEMIT editing formulas, AlphaEdit's preserved-knowledge null space, or CrispEdit's curvature operator. Comparisons require separate implementations of each formula, dataset, and evaluation contract.

### 6. Restricted formal guarantees — fixed-activation linear certification implemented

[certificates.py](../neural_weight_lab/certificates.py) **fixes the observed activation `h`** in `z = W h + b` and checks whether every pairwise margin for a selected output remains positive as specified `W` coordinates vary independently within `±epsilon`. Inputs converted to float64 are interpreted as exact binary rationals, and certification decisions use `fractions.Fraction`. Results include exact fractional bounds and assumptions. If the condition cannot be proved, return `unknown`.

The model-connected path supports only the **built-in character demo's final, unshared Linear head**. It binds the current prompt's final-position observation to the revision and rejects shared weights, existing hooks, and other conditions that may invalidate fixed-activation assumptions.

**Next acceptance criteria**

This does not prove robustness to floating-point rounding, upstream weight edits, other prompts, multi-token generation, or loss of abilities. Broader circuits need explicit input domains, error models, and shared-parameter effects, with appropriate verifiers and independent cross-checks. Complete guarantees for all inputs and arbitrary edits remain unsolved.

## Completion and reporting principles

v0.7 implementation evidence is linked to the [validation record](validation-v0.7.md),
[linked-case tests](../tests/test_linked_suites.py), [API/CLI tests](../tests/test_v07_api_cli.py),
[reference-driver tests](../tests/test_linked_reference.py), and [UI workflows](ui-workflows.md).
The separate [public linked-reference study](linked-reference-validation.md)
records the measured negative/unchanged outcomes, exact source identities and
restoration evidence. Software acceptance and measured ability remain distinct.

Historical v0.6 results are linked to the [validation record](validation-v0.6.md),
[completed generated-answer recovery](generation-suite-reference-validation.md),
[recovery provenance and artifact verification](v0.6-recovery.md),
[suite contract](evaluation-suites.md) and [native input contract](prompt-formats.md).
Their current-at-execution source identities, 46 DOM groups and retained
unavailable/incomplete attempts remain distinct from v0.7 verification.

Historical v0.5 results are linked to the [v0.5 validation record](validation-v0.5.md), [model compatibility contract](model-compatibility.md), [native-family tests](../tests/test_model_compatibility.py), [readiness API/CLI tests](../tests/test_model_readiness_api_cli.py), and [public-model protocol](multimodel-reference-validation.md).

Historical v0.4 results are linked to the [v0.4 validation record](validation-v0.4.md), [replication tests](../tests/test_replication.py), [semantic tests](../tests/test_semantic_validation.py), [actual framework tests](../tests/test_framework_alignment.py), and [API/CLI integration](../tests/test_v04_api_cli.py).

Historical v0.3 results are linked to the [validation record](validation-v0.3.md), [multiple-choice tests](../tests/test_multiple_choice.py), [campaign tests](../tests/test_campaigns.py), and [external SAE tests](../tests/test_sae_adapters.py). Existing implementation validation is linked to [evaluation tests](../tests/test_evaluation.py), [editing tests](../tests/test_runtime_v02.py), [interpretability tests](../tests/test_interpretability.py), [queue tests](../tests/test_jobs.py), and [certification tests](../tests/test_certificates.py). These tests check the specified computations, restoration, and boundaries; they do not establish improved general intelligence or replace large-scale research results.

- Bind numerical results and visualizations to actual checkpoints, revisions, datasets, and computation settings.
- Distinguish sample measurements, numerical approximations, certificates under finite assumptions, and unverified semantic hypotheses.
- Make failures, cancellations, unsupported models, and resource limits visible in results.
- Distinguish introducing a research algorithm's name from completing its implementation and reproduction experiment.
- Judge the next release by reproducible evidence on external data/models, not feature counts or arbitrary progress percentages.
