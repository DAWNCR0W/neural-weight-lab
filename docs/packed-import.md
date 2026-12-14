# Packed checkpoint import

In **Convert models**, choose the complete local SafeTensors checkpoint folder and select **FP16** or **FP32**. Keep the configuration, tokenizer files, and all indexed shards in that folder. The plan reports the packing layout, dense tensor count and minimum space for the expanded tensor data. The import writes a separate SafeTensors checkpoint and copies its local tokenizer assets. [Conversion workflow](conversions.md)

| Layout | Required packing | Weight reconstruction |
| --- | --- | --- |
| AutoAWQ GEMM | 4-bit weights, explicit zero points, interleaved output nibbles | Reverse the output-column permutation and multiply each code minus its group zero point by its group scale |
| GPTQ and GPTQ v2 | Continuous 32-bit packing at 2, 3, 4 or 8 bits | Unpack weights along the input axis and zeros along the output axis. Respect the stored group indices. Legacy GPTQ adds one to each unpacked zero code. GPTQ v2 uses the stored zero codes |
| MLX affine | Unsigned 32-bit words at 1, 2, 3, 4, 5, 6 or 8 bits, with groups of 32, 64 or 128 | Multiply each code by its group scale and add the group's affine bias |

The decoder handles bit fields that cross word boundaries and reads bounded tiles from mapped SafeTensors data. You can run it on a CPU without installing a quantization runtime. Cancellation removes the unfinished output. Leave room for SafeTensors headers and copied assets in addition to the plan's payload estimate.

AWQ GEMV, Marlin and other repacked kernel formats, GPTQ planar, mixed per-layer GPTQ formats, activation quantization and MLX floating-point quantization modes require separate decoders. MLX affine import currently accepts two-dimensional HF-compatible tensors in Llama, Mistral, Qwen2 and Qwen3 checkpoints. GPTQ checkpoints with activation order enabled need explicit stored group indices. Conflicting metadata, orphan packed tensors and unsupported shapes cause the importer to stop.

Use the imported model for native inference, editing and weight interventions. This restores the values encoded in the packed file. The original higher-precision weights are unavailable from that file. FP16 reduces disk use. FP32 preserves more of the reconstructed values. Native matrix multiplication can round differently from the source quantization kernel, so comparisons should record the execution method and dtype. Opening the imported model still requires the usual local tokenizer and supported model architecture.

## Format references

- AutoAWQ GEMM and its interleaved output packing. [AutoAWQ implementation](https://github.com/casper-hansen/AutoAWQ/blob/main/awq/modules/linear/gemm.py), [Transformers AWQ guide](https://huggingface.co/docs/transformers/en/quantization/awq)
- AutoGPTQ continuous bit packing and activation-order groups. [AutoGPTQ implementation](https://github.com/AutoGPTQ/AutoGPTQ/blob/main/auto_gptq/nn_modules/qlinear/qlinear_cuda.py), [GPTQModel checkpoint formats](https://github.com/ModelCloud/GPTQModel/wiki/GPTQ)
- MLX affine field ordering and scale/bias formula. [MLX quantization](https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.quantize.html), [MLX dequantization](https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.dequantize.html)
