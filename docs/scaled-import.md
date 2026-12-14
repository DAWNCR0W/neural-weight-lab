# Import scaled quantized SafeTensors

Use **Convert models** with a local checkpoint folder that includes `config.json` and its SafeTensors file or complete shard index. Check the plan for format, expected output size, and local execution readiness. Choose **Float16** for smaller files or **Float32** to retain smaller differences. The output is a new set of ordinary SafeTensors files. Load it to edit its floating weights, then run the execution check before starting an analysis.

| Source | Supported weight storage |
| --- | --- |
| Fine-grained FP8 | E4M3 or E5M2 codes with a scalar or two-dimensional block grid. `weight_scale_inv` multiplies the weight codes. Floating scales and E8M0 scales are accepted. |
| FBGEMM FP8 | Two-dimensional matrices with one `weight_scale` per output row. |
| Compressed-tensors | Unpacked `int-quantized` and `float-quantized` 8-bit weights. Tensor, channel, input group, and 2D block scale layouts are accepted. Zero points are applied when present. |
| bitsandbytes INT8 | Rowwise signed weights and one `SCB` scale per row. |
| bitsandbytes NF4 and FP4 | Byte-packed weights with the serialized quantization state and the matching codebook. Nested scales with the serialized float32 codebook, block scales, and offset are supported. |

Each floating weight is restored from the stored codes and scales at the output precision. For example, the INT8 value 32, zero point 2, and scale 0.25 restore to 7.5. The reconstructed model uses ordinary floating-point operations. Outputs can differ from the quantized runtime, especially when it also quantizes activations or has fused kernels. Accuracy and behavior analysis apply to the reconstructed model at the chosen storage and execution precision.

Custom packing, unexpected scale shapes, non-row bitsandbytes INT8 storage, non-byte bitsandbytes 4-bit storage, reordered groups, compressed sparsity, and quantized caches are unsupported. Conversion reads data from recognized SafeTensors layouts without a GPU or any quantization backend. It copies local tokenizer assets and chat templates, and stops if decoded values cannot fit in the chosen output dtype.

The format conventions are documented by the serializers and inference implementations. [Fine-grained FP8](https://huggingface.co/docs/transformers/en/quantization/finegrained_fp8), [FBGEMM FP8](https://huggingface.co/docs/transformers/main/en/quantization/fbgemm_fp8), [compressed-tensors](https://docs.vllm.ai/projects/compressed-tensors/en/latest/compressors/), [bitsandbytes functional reference](https://huggingface.co/docs/bitsandbytes/main/en/reference/functional).
