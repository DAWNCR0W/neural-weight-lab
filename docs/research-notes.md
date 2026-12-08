# Research notes: evidence, implementation choices and remaining validation

Initial review: **2026-12-07**; additional v0.3 review: **2026-12-08**. The sources below are limited to original papers, public materials from the research teams and official API documentation. This records which implementation choices they informed and what has been implemented, rather than claiming to reproduce their research results. In particular, performance figures from the original papers are not Neural Weight Lab performance figures.

## Additional v0.3 review — 2026-12-08

v0.3 reviewed the primary sources below to extend **reproducible measurement and bounded conversion contracts**. Reviewing a newly introduced algorithm is distinct from implementing or reproducing it.

| Source | What informed this implementation | Remaining boundaries |
|---|---|---|
| [Official AI2 ARC dataset card and pinned revision](https://huggingface.co/datasets/allenai/ai2_arc/blob/210d026faf9955653af8916fad021475a3f00453/README.md), [original paper](https://arxiv.org/abs/1803.05457) | Map choice labels to answerKey, preserve SHA-based sampling, provenance and CC-BY-SA-4.0 attribution. Separate conditional candidate sum/character/token scores from actual changes in answer correctness | A 64-question subset with its own prompt/normalization; no claim of the same protocol as official full ARC results. Model pretraining contamination is unknown |
| [Gupta et al., Model Editing at Scale leads to Gradual and Catastrophic Forgetting](https://arxiv.org/abs/2401.07453), ACL Findings 2024 | Record prior-target score matrices, losses relative to acquisition and cumulative preservation in addition to immediate editing success | Small finite campaigns, not reproduction of thousands of ROME/MEMIT edits |
| [Ma et al., More Edits, More Stable](https://proceedings.mlr.press/v306/ma26f.html), ICML 2026 | Examine the need to distinguish repeated-edit stability from single-edit success and freeze the same order and conditions | StableEdit's running-statistics normalization, whitening and warm-up are not implemented; a candidate algorithm for future comparison |
| [Wang et al., The Labyrinth and the Thread](https://proceedings.mlr.press/v306/wang26ki.html), ICML 2026 | Examine the need for evaluation that considers cumulative constraints | Do not apply the paper's optimization-equivalence assumptions or preservation properties to the current projected-gradient implementation |
| [Liu et al., SCAN](https://arxiv.org/abs/2603.15226), 2026 preprint | Examine why circuit-based editing claims require actual interventions together with knowledge/general-performance preservation checks | Sparse transcoders, circuit tracing, the SCAN editing algorithm and paper performance are not reproduced |
| [SAELens standard SAE implementation, pinned commit](https://github.com/decoderesearch/SAELens/blob/16f5346208e084f518d362de2804f1918735d87e/sae_lens/saes/standard_sae.py), [shared input processing](https://github.com/decoderesearch/SAELens/blob/16f5346208e084f518d362de2804f1918735d87e/sae_lens/saes/sae.py) | Explicitly convert standard/ReLU encoder, decoder and input-bias formulas and compare with an independent `functional.linear` reference | Only the width of a user-selected HF hook is checked. Equivalence to the original framework's BOS, centering, folding and other behavior, and external training overlap, remain unverified |
| [Transformers base_model_prefix](https://huggingface.co/docs/transformers/v4.57.1/en/main_classes/model), [PyTorch nonpersistent-buffer contract](https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html) | Explicitly map original checkpoint names to executable parameters and check the actual values of legacy GPT-2 causal masks | No arbitrary name guessing or acceptance of arbitrary nonpersistent buffers. Modified derived masks are rejected for execution |

Implementation and measurements are linked in [multiple-choice evaluation](multiple-choice.md), [cumulative campaigns](campaigns.md), [external SAE conversion](sae-adapters.md), [ARC reference validation](arc-reference-validation.md) and [public SAE reference validation](external-sae-reference-validation.md). Actual public-model results retain metrics without improvement and inactive features.

## v0.2 primary sources and their relationship to the design

| Primary source | Question informing the design | Actual v0.2.0 implementation and boundaries |
|---|---|---|
| [ROME — Locating and Editing Factual Associations in GPT](https://arxiv.org/abs/2202.05262), Meng et al., 2022 | How can factual-association localization be connected to actual interventions? | Connect gradient candidates and activation patching to actual output scores. ROME's rank-one editing and CounterFact reproduction are not implemented. |
| [MEMIT — Mass-Editing Memory in a Transformer](https://arxiv.org/abs/2210.07229), Meng et al., 2022/2023 | How can individual success and preservation be measured together as edits accumulate? | Compare cumulative overlays against the original checkpoint. MEMIT's multiple-fact editing formulas and large editing campaigns are future work. |
| [AlphaEdit: Null-Space Constrained Knowledge Editing for Language Models](https://arxiv.org/abs/2410.02355), Fang et al., 2024/2025 | How can constraints on knowledge to preserve be incorporated into an editing direction? | Use tangent-space projection based on per-example preservation-score gradients. This differs from AlphaEdit's knowledge-representation nullspace and does not inherit its preservation properties. |
| [CrispEdit: Low-Curvature Projections for Scalable Non-Destructive LLM Editing](https://arxiv.org/abs/2602.15823), Ikram et al., 2026 | How can curvature beyond first-order constraints and the cost of capability preservation be considered? | Provide directional finite-difference curvature and measured acceptance conditions. This does not implement CrispEdit's Gauss–Newton/K-FAC operators or optimization procedure. |
| [Model Editing at Scale leads to Gradual and Catastrophic Forgetting](https://arxiv.org/abs/2401.07453), Gupta et al., 2024 | Are earlier successes and other capabilities retained during repeated editing? | Expose cumulative changes and worst losses, and maintain restorable history. Interference/recovery experiments over long edit sequences remain necessary. |
| [Towards Best Practices of Activation Patching in Language Models: Metrics and Methods](https://arxiv.org/abs/2309.16042), Zhang & Nanda, 2023/2024 | Does localization change with the corruption method and score definition? | Save clean/corrupt inputs, position mappings, original/corrupt/patched scores and recovery ratios. An effect under one configuration is not presented as universal circuit discovery. |
| [Sparse Autoencoders Find Highly Interpretable Features in Language Models](https://arxiv.org/abs/2309.08600), Cunningham et al., 2023 | Can features be separated from superposed activations and their causal effects checked? | Implement small-SAE training and feature interventions. Activation features are not reinterpreted as unique meanings of every scalar weight. |
| [Scaling and evaluating sparse autoencoders](https://arxiv.org/abs/2406.04093), Gao et al., 2024 | Can reconstruction, sparsity, dead features and behavioral effects be assessed together? | Report these metrics and output changes after reconstruction replacement separately. The current trainer is a small ReLU SAE and does not reproduce the paper's TopK training or scale. |
| [SAEBench: A Comprehensive Benchmark for Sparse Autoencoders in Language Model Interpretability](https://proceedings.mlr.press/v267/karvonen25a.html), Karvonen et al., 2025 | Do improvements in proxies such as reconstruction translate into useful interpretation? | Separate reconstruction metrics from behavioral intervention evaluation. No scores from running the full official SAEBench metrics/data are provided. |
| [Scaling Monosemanticity: Extracting Interpretable Features from Claude 3 Sonnet](https://transformer-circuits.pub/2024/scaling-monosemanticity/index.html), Templeton et al., 2024 | How can activation examples, interpretation hypotheses and behavioral interventions be distinguished? | Store feature artifacts bound to model/module identity and intervention results. No claim is made to reproduce Claude features, multilingual semantic classification or large dictionaries. |
| [Circuit Tracing: Revealing Computational Graphs in Language Models](https://transformer-circuits.pub/2025/attribution-graphs/methods.html), Ameisen et al., 2025 | How can the fidelity of replacement models explaining computation paths between features be validated? | A source of validation criteria for moving beyond the current single-module SAE/patching approach. Cross-layer transcoders, attribution graphs and circuit tracing are not yet implemented. |
| [EleutherAI lm-evaluation-harness model guide](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/docs/model_guide.md), official documentation | Does an adapter honor loglikelihood, rolling-likelihood, generation and token-boundary contracts? | Provide an actual `LM` subclass and full-evaluator regression tests on a local task. This does not imply automatic data downloading or completed validation of every public task. |
| [Statistical Significance Tests for Machine Translation Evaluation](https://aclanthology.org/W04-3250/), Koehn, 2004 | How should uncertainty be expressed when paired before/after results for the same examples are resampled? | Implement a paired percentile bootstrap for the mean per-example score difference. The original paper's complete metrics/tests are not reproduced, and no p-value or population guarantee is returned. |
| [Official Python fractions documentation](https://docs.python.org/3/library/fractions.html) | Can floating-point inputs be handled as exact rational values? | Convert the binary values of float64 inputs to exact fractions and calculate bounds for a small fixed linear expression. The library does not provide whole-neural-network verification. |

## What an evaluation improvement can establish

`evaluation.compare_evaluation` compares the original checkpoint with all current edits using the same examples and generation conditions. Reference-string matching and token F1 score generated outputs, while target log probability is a teacher-forced surrogate. These are separate fields; improvement in one does not establish improvement in the other. Detailed definitions are in the [evaluation documentation](evaluation.md).

Normalization uses Unicode NFKC, case folding and whitespace cleanup. Normalized match and whitespace-token F1 are not described as identical to official SQuAD metrics or Korean morphological metrics. Rejecting prompt reuse reduces the error of counting answer variants for one input as independent samples, but does not determine semantic dependence between different strings.

Bootstrap resampling keeps each example's two results together. No interval is produced for a single example, and small datasets or datasets with identical changes receive interpretation warnings. Intervals are conditional on the supplied data and resampling assumptions. Multiple-comparison correction for many groups, guarantees under distribution shift and correction for selection bias from repeated holdout use are not implemented. A narrow interval from a small sample does not establish broad preservation. This design applies Koehn's resampling idea to the current mean of per-example differences; it does not import that paper's statistical results as results of this code.

Synthetic repository examples are integration fixtures. Matching against the known demo training corpus identifies only literal overlap with that corpus. It must not be interpreted as detecting contamination in an external model's pretraining data or semantically equivalent questions.

## Boundaries from local editing to holdout evaluation

The preservation conditions in `optimize_guarded` are based on **score gradients and measured scores** for supplied examples. Search uses only target/preservation data, then approves or rejects one fully selected candidate using holdout data. A failed holdout does not trigger another step search within that call. Reusing the same holdout in repeated calls is not made independent by this protocol.

Directional curvature is a finite difference that accounts for dtype rounding. It is an estimate affected by numerical error and step choice, not a global Hessian bound or a complete decomposition of a low-curvature space. The implementation addresses preservation/curvature questions raised by AlphaEdit and CrispEdit within small experiments; it is not an equivalent implementation or guarantee of either algorithm. Further comparisons require experiments matching each paper's edit definition, preservation data and actual task metrics.

## Boundaries of SAE features and circuit explanations

The current SAE is a small reference implementation that reconstructs activations of one module. Low reconstruction error does not establish accurate feature semantics or a sufficient explanation of model behavior. This motivates measuring both replacement of original activations by reconstructions and feature interventions that preserve the residual. [SAEBench](https://proceedings.mlr.press/v267/karvonen25a.html) supports distinguishing proxy metrics from practical interpretability, while the [Circuit Tracing methodology](https://transformer-circuits.pub/2025/attribution-graphs/methods.html) indicates further work on replacement models and intervention validation.

Current feature interventions, contrastive associations and zero-ablation provide different forms of evidence. They do not establish the sufficiency of every feature or the completeness of a circuit. There is also no feature that stores automatically generated semantic explanations as verified labels. External SAE/transcoder integration first requires checks of model revision, module, activation contract, license and replacement fidelity.

## A small proposition that supports exact certification

The proposition in [certificates.py](../neural_weight_lab/certificates.py) is as follows. Consider the linear expression `z = W h + b`, with a fixed activation vector `h`, fixed bias `b` and selected coordinate set `S`. Only weights in `S` vary independently by at most `epsilon`; all other values remain fixed. A lower bound for the margin between selected output `c` and another output `j` is:

```text
m_j = (W_c - W_j) · h + b_c - b_j
r_i = epsilon × sum(|h_k| for (i, k) in S)
lower_j = m_j - r_c - r_j
```

If every `lower_j > 0`, `c` is the unique maximum throughout the specified intervals. This bound follows directly from the fixed linear expression and independent coordinate intervals. The implementation calculates every margin and inequality decision using the exact binary rational values of inputs converted to float64. Human-readable decimals are approximate displays; exact fraction strings are also retained. For example, input `0.1` is not assumed to equal decimal `1/10`. The conversion semantics follow the [official Python documentation](https://docs.python.org/3/library/fractions.html) cited above.

`certify_frozen_head` connects this proposition only to `h` observed at the built-in demo's unshared final Linear head. Results include the prompt, position, revision, whether the observed winner matches the maximum of the exact linear expression, assumptions and a circuit hash. A failed bound is reported as `unknown`, not as independent evidence of actual model failure.

**Excluded from the proposition:** rounding during floating-point inference, changes in `h` caused by upstream weight edits, shared embedding/output weights, other inputs, generation paths after the next token and whole-model capability preservation. This is exact certification under restricted conditions, not a guarantee of preserving the entire model.

## Conditions for follow-up experiments

| Next stage | Minimum conditions for publishable results |
|---|---|
| Actual GPUs and larger models | Record model, revision, device, actual peak memory and time; verify restoration after OOM/cancellation. Do not relabel current memory estimates as measured peaks |
| GGUF and packed quantization | Validate a decode/edit/requantize contract preserving scales/blocks, round-trip error and agreement with actual inference after editing |
| Coding accuracy evaluation | Establish a reviewed isolated runner, bounded resource/time/file/network permissions and reproducible scoring contract. Generated code is not executed on the current host |
| External SAEs and circuits | Verify artifact source, license and module contract; evaluate replacement-model fidelity and actual interventions before interpreting graphs |
| Semantic labels | Test semantic hypotheses on examples/counterexamples not used for discovery, across inputs, seeds and model states, and record uncertainty |
| Long-term editing and global guarantees | Require independent regression evaluation of repeated edits and precisely defined input/change regions. Preservation of every capability and perfect prediction of arbitrary edits remain unresolved |

See the [research roadmap](research-roadmap.md) for implemented capabilities and priorities, and the [validation record](validation.md) for specific tests and environments.
