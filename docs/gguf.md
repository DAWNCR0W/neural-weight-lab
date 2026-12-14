# Convert a GGUF model

Install the conversion dependencies.

```sh
python -m pip install '.[quant]'
```

Add the `research` extra for local model execution and for conversion to native
Transformers model layouts.

```sh
python -m pip install '.[quant,research]'
```

1. Place a single little-endian `.gguf` file under the workbench's configured
   models directory.
2. In the model library, choose **Convert GGUF** and look at the conversion
   plan. The plan shows the destination size and whether the copy is ready for
   inference or for weight inspection.
3. Pick **Float32** to retain the unpacked single-precision values or
   **Float16** to save space. Enter a new output folder name and choose
   **Convert weights**.
4. Open the saved copy. A checkpoint with supported native configuration and
   tokenizer files can run in the model tools, including exact weight
   interventions when it fits available memory.

## Supported inputs

Conversion reads local GGUF versions 2 and 3 through the
[official GGUF Python package](https://pypi.org/project/gguf/0.19.0/).
It decodes the quantization types supported by that package, including Q4_0,
Q5_0, Q5_1, Q8_0, Q4_K, Q5_K, Q6_K, and the available IQ variants. Mixed
encodings in the same checkpoint are supported. The converter preserves
integer tensors and uses the selected output dtype for floating-point tensors.
The source file is left in place.

For native Llama, Qwen2, and Qwen3 imports, the converter uses the built-in
Transformers model schema and checks each tensor name and shape. It recovers
tokenizer files and model configuration from embedded metadata, including
special token IDs. Native conversion requires the full model and vocabulary.
Architectures without a compatible mapping, unsupported RoPE configurations,
and incomplete metadata produce an inspection copy with GGUF tensor names.
Native inference needs a verified architecture-specific conversion in those
cases, including compatible tensor layout, config, and tokenizer.

To import a split checkpoint, combine all shards into one GGUF using the
[`llama-gguf-split` tool](https://github.com/ggml-org/llama.cpp/tree/master/tools/gguf-split).
Check the plan for any unsupported encoding before starting the job.

## What precision means after conversion

GGUF stores quantized data with scales and encoding-specific metadata. Conversion
unpacks those values. It cannot recover the higher-precision checkpoint that
existed before quantization. Float16 rounds the unpacked values into a smaller
format. Float32 retains the precision produced by the decoder for ordinary
quantized blocks. The workbench analyzes the converted checkpoint and uses
its own inference backend, which can also differ numerically from a packed GGUF
runtime.

The converter streams bounded chunks and writes SafeTensors shards and a
standard weight index for large outputs. Expect the copied checkpoint to take
more disk space than the packed GGUF. Local analysis has a separate runtime
memory requirement. For example, 1.5 billion parameters use about 6 GB for
float32 values alone. Inference and measurement need room for additional
working memory.
