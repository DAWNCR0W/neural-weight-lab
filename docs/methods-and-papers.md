# Methods and research behind Neural Weight Lab

Neural Weight Lab measures what happens when you change a named weight in a
specific checkpoint. A reproducible observation includes the tensor and index,
the effective replacement value, the model state, the prompt and target token
or continuation, and the method used to obtain the before-and-after result.

## From model files to editable weights

**An inspectable checkpoint** gives the workbench named tensors with known
shapes, data types, and accessible scalar values. SafeTensors supplies that
storage layer. A sharded Hugging Face checkpoint adds an index mapping tensor
names to files. The workbench opens those files as one workspace and keeps
edits as a sparse overlay. Export creates a separate copy. **An executable
checkpoint** additionally needs a supported native causal model architecture,
the matching local model configuration and tokenizer, complete parameter
binding, and enough memory on the selected device. A finite one-token forward
checks the currently loaded revision. [SafeTensors format](https://github.com/safetensors/safetensors#format) · [Hugging Face model loading](https://huggingface.co/docs/transformers/en/models) · [Compatibility checks](model-compatibility.md)

Conversion produces a separate editable floating-point SafeTensors copy. A
raw tensor conversion can be inspected on its own. To run inference, use an
eligible architecture mapping with matching configuration and tokenizer files
and run the same compatibility checks. A value expanded from quantized storage
is a reconstruction of the stored representation. Changing that value changes
the converted checkpoint. Floating-point precision, output behavior, memory
use, and kernel performance can differ from the quantized source and from the
original checkpoint used to create it. The compatibility report describes the
converted copy that the workbench actually opened. [Conversion guide](conversions.md)

| Source | What the representation means for import |
| --- | --- |
| GGUF | A container for metadata and tensors. Some tensor encodings use blocks of values and accompanying scale information. Reading those blocks and translating tensor names and layouts are separate steps. [GGUF specification](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md) · [GGML dequantizers](https://github.com/ggml-org/llama.cpp/blob/master/gguf-py/gguf/quants.py) · [GGUF import](gguf.md) |
| GPTQ | The paper uses approximate second-order information to quantize pretrained model weights. Reconstruction reads the packed integers, scale and group metadata, and the declared zero-point convention. GPTQ implementations can use several layouts. [GPTQ](https://arxiv.org/abs/2210.17323) · [GPTQModel format variants](https://github.com/ModelCloud/GPTQModel/wiki/GPTQ#relevant-export-enums) · [Packed import](packed-import.md) |
| AWQ | The paper uses activation statistics to guide weight quantization. Import follows the packing and scaling convention of the source. For example, the AWQ GEMM packing convention has a particular order for four-bit values within a word. [AWQ](https://arxiv.org/abs/2306.00978) · [AWQ packing implementation](https://github.com/ModelCloud/GPTQModel/blob/main/gptqmodel/quantization/awq/utils/packing_utils.py) · [Packed import](packed-import.md) |
| MLX | The MLX affine quantization format stores packed values with per-group scales and biases. MLX also defines other modes. Check the converter's layout and mode table for the exact input contract. [MLX quantization](https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.quantize.html) · [Packed import](packed-import.md) |
| Scaled FP8 and INT8 | The low-precision value must be interpreted using the scale convention and grouping declared by the layout. For example, FP8 has different choices of exponent and mantissa width. [FP8 formats](https://arxiv.org/abs/2209.05433) · [Hugging Face FP8 layouts](https://huggingface.co/docs/transformers/en/quantization/finegrained_fp8) · [Scaled import](scaled-import.md) |

## What a one-weight experiment measures

**Weight studio** records the next-token logits and, where the output layer
has a verified linear mapping, its input activations. The row `r` of the map
corresponds to a vocabulary token. The column `c` reads one hidden coordinate
`h[c]`. With the prefix and therefore `h` fixed, an edit to that scalar changes
only one logit. For the target token in that row the calculation is

```text
logit_after[r] = logit_before[r] + (effective_value − current_value) × h[c]
p_after[r] = exp(logit_after[r] − logsumexp(logits_after))
```

The softmax normalizes across the entire vocabulary. All other logits stay
fixed under these conditions, while their probabilities can still change.
With tied input embeddings and output projection weights, the fixed-prefix
shortcut requires the edited vocabulary row to be unused by the encoded input.
The studio also checks the runtime precision and the output mapping before it
offers the formula. The finite calculation follows directly from the linear
layer and softmax, and may differ numerically from a model forward because of
rounding and operator order. [PyTorch linear layer](https://docs.pytorch.org/docs/stable/nn#linear-layers) · [Press and Wolf on tied weights](https://arxiv.org/abs/1608.05859) · [Studio readout implementation](../neural_weight_lab/studio_readout.py)

**Full replay** temporarily replaces one storage-rounded scalar, measures
the output in the active model, and restores the previous value. The studio
reports the target probability, leading tokens, distribution shifts, and
optional greedy continuations. Inside supported dense MLPs it selects a
bounded shortlist from activation and weight evidence, then ranks those
trials by the absolute measured target log-probability change from zeroing
each scalar separately. A local activation times a weight describes an input's
contribution at that projection. A later layer can transform that contribution
before it reaches a token. [Studio replay](../neural_weight_lab/studio_replay.py) · [Internal candidate selection](../neural_weight_lab/studio_inner.py) · [Geva et al. on MLP vocabulary readouts](https://aclanthology.org/2022.emnlp-main.3/)

**A scan** can broaden coverage. The estimate-based Atlas uses local
derivatives to screen weights and can measure selected coordinates. Exact
analysis evaluates finite zeroing interventions using the output formula,
specialized final Qwen2 computations, or model replay as applicable. Its
continuation score is the mean target-token log probability with earlier
target tokens supplied to the model. The saved method tag, precision, and
pending status matter when comparing results. A user can replay a selected
case through the full model. [Estimate-based Atlas](atlas-precision.md) · [Exact analysis](exact-atlas.md)

## How research shaped the workflow

**Start with recognizable behavior.** Compare an original prompt with a
paraphrase or a nearby context and keep the baseline on screen. LIT uses a
pinned reference for interactive comparison. Distill's interpretability work
describes composing examples, feature views, and attribution so a person can
follow the evidence. Neuronpedia provides related workflows for exploring and
intervening on internal activations. The studio uses a scalar replacement and
observes its output on the supplied prompts. [LIT compare mode](https://pair-code.github.io/lit/documentation/ui_guide.html#comparing-datapoints) · [The Building Blocks of Interpretability](https://distill.pub/2018/building-blocks/) · [Neuronpedia](https://docs.neuronpedia.org/)

**Test what you intend to change.** ROME studies factual updates with a
rank-one update and separate efficacy, paraphrase, and specificity checks.
CounterFact+ shows how an edited answer can become more likely in an unrelated
context. Hase et al. found that causal-tracing localization did not identify
the best MLP layer for overriding a fact in their tests. These are design
references for using fresh examples and controls. The studio's one-scalar
replacement is a different intervention from the matrix update used by ROME.
[ROME](https://rome.baulab.info/) · [CounterFact+](https://aclanthology.org/2023.findings-acl.733/) · [Does Localization Inform Editing?](https://arxiv.org/abs/2301.04213)

**Treat a readable effect as a conditional result.** Components can represent
overlapping signals, and multiple components may participate in one behavior.
A vocabulary row gives a concrete token connection. More general claims about
an internal channel or weight require a pattern across examples and direct
interventions. Geva et al. analyze the vocabulary directions written by
feed-forward layers. Gurnee et al.'s Jacobian lens estimates downstream token
effects of intermediate directions, and Shone and Dunlap examine when
neurons contribute signed output directions. Weight studio uses the direct
linear readout at the head and actual scalar replays for internal candidates.
[Toy Models of Superposition](https://arxiv.org/abs/2209.10652) · [Jacobian lens](https://transformer-circuits.pub/2026/workspace/index.html) · [Signed neuron output analysis](https://alignment.anthropic.com/2026/neuron-basis-theory/)

## Activation experiments and framework alignment

**Activation patching** copies selected intermediate values from a clean
prompt into a run on a corrupted prompt and measures how the target score
moves. **Sparse autoencoders** reconstruct activation vectors from a sparse
set of learned feature coefficients. An SAE intervention can scale a
selected feature's decoder contribution while retaining the residual outside
the reconstruction. These are interventions on activations during a forward
pass. The experiment records module and positions, and the effect depends on
those choices and the test inputs. [Patching methods](https://arxiv.org/abs/2309.16042) · [Cunningham et al. on SAEs](https://arxiv.org/abs/2309.08600) · [Scaling Monosemanticity](https://transformer-circuits.pub/2024/scaling-monosemanticity/index.html) · [Local interpretability tools](interpretability.md)

The external SAE adapter accepts the documented subset of local, standard
float32 ReLU SAELens inference checkpoints. It checks the declared hook and
width binding and preserves source provenance. Equal activation width alone
cannot establish equivalence across frameworks. The optional independent
alignment protocol compares matching GPT-2 token IDs, a specified layer-zero
activation, full-vocabulary log probabilities, and a fixed intervention with
a pinned TransformerLens implementation. That experiment tests the specified
pair of frameworks and coordinate maps. [SAELens encoder and decoder](https://github.com/decoderesearch/SAELens/blob/16f5346208e084f518d362de2804f1918735d87e/sae_lens/saes/standard_sae.py) · [SAE import](sae-adapters.md) · [Framework alignment](framework-alignment.md)

## Generated answers and regression tests

A higher target score can leave the generated answer unchanged. Greedy
generation chooses the most likely next token at each step. The first
different choice creates a different prefix for later tokens. To measure
output behavior, the dataset and suite evaluators run the original checkpoint
and the same edited overlay under a fixed protocol. Keep the tokenizer, chat
template if used, stop rules, token limit, references, data split, and metrics
fixed for the comparison. Review answer match and why generation stopped
together. A token limit can conceal how an answer would end. Tests on fresh
examples and controls give more information about specificity than a single
prompt. [Transformers generation strategies](https://huggingface.co/docs/transformers/en/generation_strategies) · [Chat templates](https://huggingface.co/docs/transformers/en/chat_templating) · [CheckList behavioral testing](https://arxiv.org/abs/2005.04118) · [Generated-answer evaluation](evaluation.md) · [Frozen task suites](evaluation-suites.md)

The optional lm-eval adapter has a separate comparison contract. Multiple-choice
log likelihood, next-token probability, generated-answer match, and
activation-patching results answer different questions. The report from a
protocol should name the tested conditions and retain failed, unchanged, and
incomplete cases along with successful changes. [LM Evaluation Harness task guide](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/docs/task_guide.md) · [Multiple-choice evaluation](multiple-choice.md)
