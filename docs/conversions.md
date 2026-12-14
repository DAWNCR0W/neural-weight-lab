# Convert a local quantized checkpoint

Open **Convert models**. Select a source under the configured models
directory, then choose FP16 or FP32 and enter a new folder name. The preview
shows the estimated output size and whether the converter can prepare files for
local model execution. When validation finishes, open the converted checkpoint
from the result.

FP16 saves roughly half the space of FP32 for the model weights. FP32 avoids
the additional rounding from writing the decoded values as FP16. Both choices
reconstruct the values encoded by the source checkpoint. Pre-quantization
values are unavailable, and numerical results can differ from inference with
the original quantized runtime. Run editing and intervention analyses against
the converted checkpoint whose weights you intend to study.

## Supported sources

| Source | Layouts the converter checks | Result |
| --- | --- | --- |
| GGUF | A single little-endian GGUF v2 or v3 file with supported tensor encodings | Editable weights. Compatible Llama, Qwen2 and Qwen3 layouts can include native config and tokenizer assets. |
| AWQ | AutoAWQ 4-bit GEMM with explicit packed zero points | A dense SafeTensors checkpoint using the source config and local tokenizer assets. |
| GPTQ | Standard continuous packing with supported GPTQ v1 or v2 zero-point conventions | A dense SafeTensors checkpoint. |
| MLX | Config-declared affine group quantization in SafeTensors | A dense SafeTensors checkpoint with transposed or repacked layouts handled where supported. |
| FP8 and compressed-tensors | Supported FP8 or INT8 weight tensors with recorded scales | A dense SafeTensors checkpoint. Unsupported formats and activation quantization combinations are checked in the preview. |
| bitsandbytes | Supported 8-bit row scales and single-level NF4/FP4 layouts | A dense SafeTensors checkpoint for supported layouts. |

The preview checks the checkpoint's actual tensor layout. A format label alone
cannot determine whether tensors, scales, packing, or tokenizer assets are
compatible. For GGUF decoding, install the optional dependency with
`pip install '.[quant]'`. Install
`.[research]` for local model execution and research tools.
GGUF files without a usable native layout still open for editing. To analyze
model behavior, use a result with compatible model config and tokenizer data.

Split GGUF requires a merged source file. Keep sharded SafeTensors and their
index together in one directory. The converter works from regular local files
and directories. Imported files with symbolic links must first be materialized
as regular files in the configured models directory.

## Progress, storage and source protection

Conversion can run in the background while the workbench is open. Polling
reports whether the job is preparing, converting, validating or publishing.
Cancel from the job panel to release the reserved output name and remove the
incomplete copy. Completed checkpoints appear through an atomic directory
publication. A name already in use requires a different destination.

The source stays readable during conversion. If its files change before
publication, the job ends and discards the incomplete copy. The source format
and requested output dtype determine storage and runtime memory requirements.
The preview reserves room for file metadata and checks for at least 64 MiB of
working disk space beyond the output estimate. Set
`NWL_IMPORT_MAX_INPUT_BYTES` and `NWL_IMPORT_MAX_OUTPUT_BYTES` to change
the independent source and output limits. Both default to 512 GiB.

## Local API

| Request | Response |
| --- | --- |
| `GET /api/import` | Catalog of recognized sources, allowed dtypes and available disk space |
| `POST /api/import/plan` with `source` and `dtype` | Conversion preview, estimated bytes and any blocker |
| `POST /api/import` with `source`, `dtype` and `destination` | Background job ID |
| `GET /api/import/jobs/{id}` | Status, progress and result |
| `POST /api/import/jobs/{id}/cancel` with `{}` | Cancellation request acknowledgement |

Use a models-relative path with forward slashes for `source`. Use one folder
name for `destination` and `float16` or `float32` for `dtype`.
POST requests require the workbench's local session token in
`X-NWL-Token` and an `application/json` content type.
