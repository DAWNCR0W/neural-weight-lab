# Local model compatibility

**Check requirements** reads the checkpoint metadata. **Run execution check** then loads the local model and verifies one forward pass at the active edit revision. These checks cover a complete, standalone SafeTensors checkpoint with its local configuration and tokenizer. The runtime uses installed native Transformers implementations, disables repository-supplied model code, and blocks automatic PEFT adapter resolution.

The project has offline execution fixtures for **90 text decoder configurations**, including **79 additional layouts** in [the expanded verification matrix](../tests/test_model_expansion.py). A fixture checks loading, generation, scores for one or two target tokens, a scalar edit that changes the output, undo, and unchanged checkpoint bytes. The matrix compares scores with a separate native Transformers instance. The registry can recognize other text architectures, which can be checked individually using the same local workflow. [Native Transformers 5.27.1 mapping](https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/models/auto/modeling_auto.py)

## New in 0.11

The CPU matrix adds twenty model types. Each test checks the saved checkpoint against a separate decoder, compares single and paired target scores, generates tokens and verifies that undo restores the original score and file hashes.

| Decoder group | Model types |
| --- | --- |
| Qwen text | Qwen3.5, Qwen3.5 MoE, Qwen4 and Qwen4 MoE |
| Gemma text | Gemma 4 and Gemma 4 Unified |
| Other decoders | Apertus 1.5 text, CWM, Doge, EXAONE, Granite SWA, Helium, HyperCLOVA X, InternLM3, Jais 2, LFM3, Ministral 3, NanoChat, Persimmon and Seed-OSS |

Use the standalone text checkpoint. Multimodal containers, bidirectional attention and quantized storage require separate handling. Qwen4 MoE fixtures use no PLE layers. The OpenLlama case uses a local adapter with full key/value heads, optional embedding normalization and a shared or separate output. Scaled rotary positions are outside that adapter's scope.

For MoE checkpoints, Transformers can join separate matrices at load time. The workbench binds each original projection to its own region of the joined parameter and splits gradients along the same boundaries. See [the expert picker](expert-workbench.md) and the [independent gradient checks](../tests/test_native_bindings.py).

## Choose an analysis by what the model exposes

| Workflow | Coverage and evidence |
| --- | --- |
| Generate, compare, or test a chosen scalar | Uses real standalone forwards at the loaded revision. Weights can be picked by tensor and coordinate, including on architectures without an output formula or a dense MLP search. |
| Studio output-weight search and Exact Atlas formula | The expanded suite tests 62 additional architectures here. Examples include Qwen3.5 and Qwen4 text, Llama 4 text, DeepSeek V2/V3, Qwen3-Next, OLMo 3, GPT-OSS, StarCoder2, Mamba, and BLOOM. The active model must expose a recognized linear output whose captured values agree with the returned logits. The formula may require a full replay for low-precision execution or when the edited output row also occurs in that prompt's input. |
| Studio internal MLP weight search | The expanded suite tests this on 60 additional layouts. Studio shortlists weights from a named, independently stored dense projection and replays every displayed intervention. A hybrid model can expose some supported dense layers while placing others in routed experts or fused blocks. For those blocks, open an individual coordinate and run a full replay. |
| Models with transformed output logits | Gemma 3, Gemma 3n, Gemma 4, VaultGemma, RecurrentGemma, Cohere, Granite and Falcon-H1 fixtures deliberately exercise their output transforms or constrained layouts. For output edits on these models, the UI can compare actual logits and generated text through full replay. |

The fixture checkpoints are randomly initialized and run on CPU in FP32. For a pretrained checkpoint, check its actual files, device, available memory, precision, and supported kernel paths. Text-only Llama 4, Gemma 3, and Gemma 3n configurations are distinct from multimodal configurations. [Llama 4 text configuration](https://huggingface.co/docs/transformers/model_doc/llama4) · [Gemma 3 text configuration](https://huggingface.co/docs/transformers/model_doc/gemma3)

## Prepare a standalone checkpoint

- Put the model files, tokenizer, and any shard index together. Keep every shard listed in the index. For larger checkpoints, size the runtime parameter limit and memory budget before loading. [Runtime and device settings](model-compatibility.md)
- Use floating-point SafeTensors weights. Packed formats such as GGUF, AWQ, GPTQ, MXFP4, and the packed BitNet release require a separate supported conversion to a complete floating-point checkpoint before entering this runtime. The unquantized GPT-OSS and BitNet test fixtures verify the architecture only. [Transformers dequantization guide](https://huggingface.co/docs/transformers/quantization/dequantize) · [BitNet architecture](https://huggingface.co/docs/transformers/model_doc/bitnet)
- Use a standalone checkpoint if you need edits from an adapter. Save any merged weights separately before opening them here. The workbench does not resolve a separate base checkpoint during loading.

To reproduce the new model matrix offline after installing the project's `dev` and `research` extras, run the tests from the repository root. They create the checkpoints and vocabulary from scratch.

```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m pytest tests/test_model_expansion.py
```
