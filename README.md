![Neural Weight Lab — Edit one weight. See the answer change.](docs/images/banner.svg)

**English** · [한국어](README.ko.md) · [日本語](README.ja.md) · [简体中文](README.zh-CN.md) · [Español](README.es.md)

[![Verification](https://github.com/DAWNCR0W/neural-weight-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/DAWNCR0W/neural-weight-lab/actions/workflows/ci.yml)
[Quick start](#quick-start) · [Models](#bring-a-model) · [Quantization](#convert-quantized-weights) · [AI and MCP](#work-with-an-ai-assistant) · [Research](#how-it-works) · [Full reference](docs/workbench-reference.md)

# Neural Weight Lab

**Which weight changes the next word?** Pick a sentence, click a predicted token and try a new value. Weight Studio runs the model again, shows the new answer and checks what happened to other prompts. Apply one measured edit, undo it or export a separate checkpoint. The source weights stay intact.

The workbench follows your browser language and defaults to English when there is no match. Use **Language** in the top bar to save a choice on this device or return to **Automatic**. English, Korean, Japanese, Simplified Chinese and Spanish are available offline. Share a localized link with `?lang=ja` or `?lang=zh-CN`. Changing language preserves prompts, model output and weight values. The optional AI assistant uses the selected language for new replies.

![Chrome recording of finding a weight, entering 0.50, comparing text, applying and undoing one edit](docs/images/weight-studio.gif)

*Recorded in the local workbench. The tiny character model deliberately changes a familiar answer from 4 to 6. This is an in-sample demonstration of a single edit.*

## Quick start

Use Python 3.11 or 3.12 in a fresh environment. Run from the checkout to get the development features shown here.

```sh
git clone https://github.com/DAWNCR0W/neural-weight-lab.git
cd neural-weight-lab
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[research,hub,quant,mcp]"
nwl serve
```

On Windows PowerShell, use `.venv\Scripts\Activate.ps1` for activation. The UI ships with the Python package. No separate frontend build or service key is required.

1. Open [127.0.0.1:8765](http://127.0.0.1:8765/) and click **Try the demo**. It trains a tiny local model once and opens the first measured trial.
2. Drag the slider or enter `0.50` in **Trial value**. Check the winning token and its probability. **Compare text** generates paired continuations.
3. Read **Where else does it matter?** before applying. **Apply 1 weight** changes this session. **Undo this edit** restores the previous value. Use **Export** to keep changes.

Open **Quick search** with `⌘K` or `Ctrl+K`. Enter a tool or tensor name, or paste `head.weight[13, 1]` in the demo to select that cell. Choose **Try in studio** to test it.

For a wider search, **Experiments → Weight atlas** can index every stored coordinate, distinguish estimates from finite interventions and resume partial work. [Studio walkthrough](docs/why-edit-this-weight.md) · [Atlas and CLI](docs/workbench-reference.md#map-every-weight)

## A real example

In Qwen2.5-1.5B, setting `model.layers.27.mlp.down_proj.weight[752, 6305]` to zero reduced the selected Korean greeting token's probability from **73.94% to 55.35%**. It still ranked first. The generated texts diverged at the third token. [Reproduce this experiment](docs/why-edit-this-weight.md#run-the-qwen-example-locally)

![Actual Qwen2.5-1.5B run showing an internal scalar, its measured effect and comparison prompts](docs/images/weight-studio.png)

A second experiment used [Qwen2.5-0.5B-Instruct Q4_K_M](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67) converted to FP16. We changed `lm_head.weight[20, 85]` from `-0.0244598388671875` to `0.1771240234375`. The target was the digit `5`.

| Input | Top token before | Top token in replay | Change in probability of 5 |
| --- | --- | --- | --- |
| What is 2+2? | 4 | 5 | +51.32 percentage points |
| What is 3+3? | 6 | 6 | +0.16 percentage points |

Applying the edit produced `5` on the first prompt. Undo restored `4`. The control retained its answer even though its distribution moved. These observations concern the two formatted prompts. [Exact inputs, model hashes, probabilities, apply and undo](docs/evidence/qwen-gguf-studio.json)

## Bring a model

**Model library → Find and download** searches Hugging Face. Review the pinned commit, selected files, access requirements and disk usage. Track or cancel a transfer. **On this machine** opens local checkpoints and lets you move managed downloads to trash and restore them. Use a read token only when the repository requires one. [Hub setup and privacy](docs/hub.md)

<details>
<summary>See the model library in Chrome</summary>

![Real Hugging Face search in the workbench](docs/images/model-library.png)

</details>

Single and sharded SafeTensors support inspection. Execution also needs a compatible standalone text model, its tokenizer and sufficient memory. **Check requirements** previews metadata. **Verify execution** performs a real forward pass. The runtime uses installed model code and disables remote checkpoint code.

The default execution limit is **100 million stored values**. Browsing larger files remains available. If your machine has room, restart with an explicit limit. This example allows the Qwen 1.5B run above.

```sh
nwl serve --models-dir models --device cpu --execution-dtype reference --max-runtime-parameters 1600000000 --memory-budget-mb 15000
```

The memory budget checks known buffers. Leave room for activations, temporary copies and the OS. CUDA and MPS require compatible local PyTorch installations. [Device and precision guide](docs/model-compatibility.md)

**70 Transformers architectures** have small CPU execution fixtures. Examples include GPT-2, Llama, Qwen, Gemma, Mistral, DeepSeek, BLOOM, OLMo and Mamba. Fixtures check scores, generation, scalar editing and undo. Internal candidate search and output formulas depend on the actual layout. A full-size pretrained checkpoint can have additional requirements. [Model family matrix](docs/model-families.md) · [MoE expert navigation](docs/expert-workbench.md)

## Convert quantized weights

Open **Convert models**. Check the layout and required disk space, choose FP16 or FP32, then open the new SafeTensors folder. Conversion reconstructs the stored codes and scales. Original values lost during quantization cannot be recovered. All subsequent edits and measurements use the converted copy.

| Input | Supported path |
| --- | --- |
| [GGUF](docs/gguf.md) | Single little-endian v2/v3 file with supported encodings including Q4_K, Q5_K, Q8_0 and IQ4_NL. Compatible Llama, Qwen2 and Qwen3 layouts can also run. Other decodable layouts can be inspected. |
| [AWQ, GPTQ, MLX](docs/packed-import.md) | AutoAWQ GEMM 4-bit, GPTQ v1/v2 2/3/4/8-bit and MLX affine groups |
| [Scaled formats](docs/scaled-import.md) | Supported FP8 E4M3/E5M2, FBGEMM FP8, compressed-tensors 8-bit weights and bitsandbytes INT8, NF4 and FP4 layouts |

Exact packing and scale metadata matter. The preview reports unsupported variants. Dense storage can be much larger than the download. [Conversion API and limits](docs/conversions.md)

## Work with an AI assistant

**Inside Studio** use **Plan with AI** to turn a goal into editable prompts. After a model check, **Explain with AI** can help interpret a probability change. Choose OpenAI, Anthropic, Gemini or a local OpenAI-compatible endpoint. Preview the outgoing JSON and destination before sending. By default, explanation requests include the method, tensor name, coordinates, values and measurements. Including prompt and generated text is optional. Cloud calls can incur charges. Model measurements come from the local runtime. [Providers and key handling](docs/ai-assistant.md)

**From another AI host** keep the workbench running and configure the [stdio MCP server](docs/mcp.md). Use the absolute path to `.venv/bin/nwl-mcp` if needed. The default tools support inspection, prediction and temporary trials. An explicit `--allow-edits` enables committing a checked preview and undoing an owned change. Only connect hosts trusted with the prompts, model data and results.

```json
{
  "mcpServers": {
    "neural-weight-lab": {
      "command": "nwl-mcp",
      "args": ["--port", "8765"]
    }
  }
}
```

For Codex, copy [skills/neural-weight-lab](skills/neural-weight-lab/SKILL.md) into `~/.codex/skills/`. Then try “Use $neural-weight-lab to find a weight that changes this answer. Compare three values and test two controls. Keep the model unchanged.”

## How it works

For a linear output layer, the logit for token `t` includes `W[t,j] × h[j]`. If the input to that layer stays fixed, replacing one value `w` by `v` changes that logit by `(v − w) × h[j]`. Studio can update the probability curve directly. Rounding, shared embeddings and internal nonlinear paths matter. Before applying, Studio checks the stored replacement by running the full model, then restores the trial. The edit is bound to the session and model revision.

- [Geva et al.](https://aclanthology.org/2022.emnlp-main.3/) connect feed-forward outputs to vocabulary changes. The workbench pairs a coordinate with its input signal and observed token changes.
- [ROME](https://rome.baulab.info/), [CounterFact+](https://aclanthology.org/2023.findings-acl.733/) and [Hase et al.](https://arxiv.org/abs/2301.04213) motivate testing a proposed edit on paraphrases and unrelated prompts. A strong association can be a poor edit target.
- [Distill](https://distill.pub/2018/building-blocks/), [LIT](https://pair-code.github.io/lit/documentation/ui_guide.html) and [Neuronpedia](https://docs.neuronpedia.org/) informed the interaction design. A single scalar can affect several behaviors, and its measured role depends on the input.

The implementation uses FastAPI, PyTorch, Transformers, SafeTensors, NumPy and browser JavaScript. See [methods and papers](docs/methods-and-papers.md) for the formulas, code paths, evaluation limits and format references. The [workbench reference](docs/workbench-reference.md) preserves the detailed CLI, research protocols, validation history and optional adapters.

[Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [Changelog](CHANGELOG.md) · [License](LICENSE)
