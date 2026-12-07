# Validation on a public pretrained model

On 2026-12-07, loading, generation, edit comparison, directional analysis, activation patching, and SAE training/evaluation were run on the actual pretrained **HuggingFaceTB/SmolLM2-135M-Instruct** checkpoint. The values below were measured in that single CPU integration run. They are not a model-quality benchmark or a GPU performance comparison.

## Checkpoint and environment

The model and license were checked against the [official model card](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct), and the file layout against the [official file listing](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac).

| Item | Value used |
|---|---|
| Model | `HuggingFaceTB/SmolLM2-135M-Instruct` |
| Pinned revision | `12fd25f77366fa6b3b4b768ec3050bf629380bac` |
| Model license | Apache-2.0 |
| Actual checkpoint | BF16, 272 tensors, 134,515,008 parameters |
| Weight-file size | 269,060,552 bytes |
| Download including configuration/tokenizer files | 8 files, 272,437,573 bytes |
| Weight SHA-256 | `5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c` |
| Execution | CPU, float32 reference computation, 2 intra-op and 2 inter-op threads |
| Python / PyTorch | 3.12.16 / 2.15.0+cpu |
| Transformers / NumPy | 4.57.6 / 2.3.5 |
| Runtime settings | `NWL_MAX_RUNTIME_PARAMETERS=150000000`, `NWL_MEMORY_BUDGET_MB=2048` |

The downloaded weight hash matched the LFS object SHA-256 in the Hugging Face file metadata for that revision. Only `model.safetensors`, `config.json`, `generation_config.json`, `tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json`, `merges.txt` and `vocab.json` were downloaded. Checkpoint and SAE weights were not included in the code repository. Model execution used `trust_remote_code=False` and `local_files_only=True`, with offline environment variables set after downloading.

## Actual observations

### Generation and before/after edit comparison

The official tokenizer's chat template was given `What is the capital of France? Answer with only the city name.`, followed by greedy generation with at most 24 tokens. The actual output below used 8 generated tokens including EOS:

```text
The capital of France is Paris.
```

Two separate inputs were assigned to the `holdout` split to compare before and after a requested `+0.05` edit to `model.norm.weight[0]`. After BF16 storage rounding, the change was `1.7578125 → 1.8046875`, an actual displacement of `+0.046875`. It was evaluated and then undone. The comparison fixed greedy generation at at most 12 tokens, newline stop, 100 bootstrap samples and seed 1729.

| Main question in the synthetic input | Short answer reference | Actual generation before and after — identical |
|---|---|---|
| Capital of Germany | `Berlin` | `The capital of Germany is Berlin.` |
| two plus two | `4` | `Two plus two is a classic arithmetic operation that can be expressed` |

The second output stopped at the configured 12-token limit. Generation length was not fitted to the reference answer, and favorable substrings were not selectively extracted.

| Metric | Original | Edited | Difference |
|---|---:|---:|---:|
| Mean target-token log probability | -7.171186924 | -7.169119239 | +0.002067685 |
| Exact match | 0 | 0 | 0 |
| Normalized exact match | 0 | 0 | 0 |
| Whitespace-token F1 | 0 | 0 | 0 |

F1 here uses whitespace tokens and preserves punctuation. Consequently, `Berlin.` and `Berlin` are not treated as the same token. This is an integration example on a real model showing that **improved differentiable log probability need not improve the declared free-generation metrics**. Two examples and one arbitrary coordinate do not support conclusions about general capability improvement or preservation. In this document, holdout means data not used to learn that editing direction, not verified absence from model pretraining.

### Directional sensitivity

The same two examples used the positive unit direction of `model.norm.weight[0]`. The requested probes were `±0.02`, and the test step was `+0.04`.

| Item | Measured/calculated result |
|---|---:|
| Probe length after BF16 rounding | ±0.0234375 |
| Test-step length after BF16 rounding | +0.0390625 |
| Directional derivative approximation | 0.04418182373 |
| Directional curvature approximation | -0.002821180556 |
| Second-order predicted score change | +0.001723700100 |
| Actual score change | +0.001723647118 |
| Absolute prediction error in this experiment | 0.000000052982 |

Because there was only one coordinate, direction drift remained 0 after dtype rounding. The small error does not guarantee prediction accuracy for other coordinates, inputs or larger changes.

### Activation patching

- Clean prompt: `The capital of France is`
- Corrupt prompt: `The capital of Germany is`
- Target: ` Paris`
- Module: `model.layers.0.mlp`
- Changed feature indices: `[0, 1, 2, 3]`
- Last clean/corrupt prompt-token index: 4 for each; activation width: 576

| Score | Result |
|---|---:|
| Clean | -0.756457329 |
| Corrupt | -7.574081898 |
| Patched | -7.575792313 |
| Patched − corrupt | -0.001710415 |
| Normalized recovery | -0.0002508814 |

No recovery was observed with this selection. Negative recovery was not clipped to 0 to make it appear successful, and the result was not interpreted as discovering a specific factual circuit. All activation hooks were removed after intervention.

### Measuring the limitations of a small SAE

A small reference ReLU SAE was trained on the same `model.layers.0.mlp` last-prompt-position activations with **2 training examples and 2 holdout examples**, 8 features, 25 steps, L1 0.01 and seed 1729.

| Data | Prompt → target |
|---|---|
| Training 1 | `The sky above the garden is` → ` blue` |
| Training 2 | `A glass of water is` → ` clear` |
| Holdout 1 | `The grass in the field is` → ` green` |
| Holdout 2 | `A ripe banana is` → ` yellow` |

| Metric | Training | Holdout |
|---|---:|---:|
| MSE | 0.001803283 | 0.035971796 |
| Relative squared reconstruction error | 0.103570103 | 0.862495303 |
| Mean active features per sample | 4.0 | 3.5 |
| Features inactive on the measured sample | 0 | 1 |

Replacing holdout activations with SAE reconstructions changed the mean target score by **-0.031466126**, with a worst-example change of **-0.076794147**. Removing feature 0 while preserving the reconstruction residual produced a mean change of **-0.000297189**.

This small training run had poor holdout reconstruction and behavioral losses. Low training error alone is not interpreted as discovering meaningful features. The results demonstrate a working path for training, applying and reevaluating an SAE artifact bound to model identity, layer and shape on an actual pretrained model.

## Execution costs and restoration checks

| Stage | Observed wall time |
|---|---:|
| Downloading 8 files | 54.941 s |
| Model loading | 6.300 s |
| First generation | 1.111 s |
| Directional experiment | 1.005 s |
| Original/edited holdout comparison | 6.171 s |
| Activation patching | 0.256 s |
| SAE training and holdout reconstruction-replacement measurement | 0.564 s |
| SAE reload and feature-intervention evaluation | 0.523 s |
| Entire validation, excluding download but including hashes and additional restoration checks | 17.852 s |

The process's measured peak RSS was **1,572,626,432 bytes**. This is an observation for the Linux process covering imports, loading and all validation stages, not a guarantee from `resource_estimate`. These are CPU wall-clock timings in a shared execution environment; they do not predict identical values on a user's PC or GPU.

The final checks confirmed:

- SafeTensors file SHA-256: unchanged before and after execution.
- Remaining workspace edits: 0.
- Edited coordinate value and baseline evaluation score: restored exactly.
- The edit and Undo remained in the audit history, with revision increasing 0 → 1 → 2. History was not erased to make the session appear untouched.
- Remaining forward hooks / pre-hooks: 0.

## Reproduction procedure

First run `python -m pip install -e ".[research]"` from the repository. The following download stores only allowlisted files from the pinned revision in **`../nwl-validation-models`, outside the application repository**.

```python
from pathlib import Path
from urllib.request import urlopen
import hashlib

model_dir = Path("../nwl-validation-models/SmolLM2-135M-Instruct").resolve()
model_dir.mkdir(parents=True, exist_ok=True)
revision = "12fd25f77366fa6b3b4b768ec3050bf629380bac"
files = [
    "config.json", "generation_config.json", "tokenizer.json",
    "tokenizer_config.json", "special_tokens_map.json",
    "merges.txt", "vocab.json", "model.safetensors",
]
for name in files:
    target = model_dir / name
    if target.exists():
        raise FileExistsError(f"Use a fresh destination: {target}")
    url = f"https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/resolve/{revision}/{name}"
    with urlopen(url, timeout=30) as source, target.open("xb") as output:
        size = 0
        for chunk in iter(lambda: source.read(1_048_576), b""):
            size += len(chunk)
            if size > 300_000_000:
                raise ValueError("Download exceeds validation limit")
            output.write(chunk)

def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1_048_576), b""):
            digest.update(chunk)
    return digest.hexdigest()

assert sha256(model_dir / "model.safetensors") == (
    "5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c"
)
```

Next run the following in a new Python process. Set thread counts before starting other PyTorch operations. The SAE destination must be a path that does not yet exist.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import os

os.environ.update(
    NWL_DEVICE="cpu", NWL_MAX_RUNTIME_PARAMETERS="150000000",
    NWL_MEMORY_BUDGET_MB="2048", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
)
import torch
from neural_weight_lab.runtime import ResearchRuntime
from neural_weight_lab.tensors import TensorWorkspace
from neural_weight_lab.evaluation import compare_evaluation
from neural_weight_lab.interpretability import activation_patch, train_sae, evaluate_sae

torch.set_num_threads(2)
torch.set_num_interop_threads(2)
model_dir = Path("../nwl-validation-models/SmolLM2-135M-Instruct").resolve()
def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1_048_576), b""):
            digest.update(chunk)
    return digest.hexdigest()

source_hash = sha256(model_dir / "model.safetensors")
workspace = TensorWorkspace(model_dir)
runtime = ResearchRuntime(workspace)
try:
    runtime._ensure_model()
    def chat(text):
        return runtime.tokenizer.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=False, add_generation_prompt=True,
        )
    print(runtime.predict(chat(
        "What is the capital of France? Answer with only the city name."
    ), max_new_tokens=24))
    data = [
        {"id": "de-capital", "split": "holdout", "group": "geography",
         "prompt": chat("What is the capital of Germany? Answer with only the city name."),
         "target": "Berlin"},
        {"id": "two-plus-two", "split": "holdout", "group": "arithmetic",
         "prompt": chat("What is two plus two? Answer with only the number."),
         "target": "4"},
    ]
    examples = [{k: row[k] for k in ("prompt", "target", "group")} for row in data]
    baseline_score = runtime.evaluate(examples)["mean_score"]
    print(runtime.directional_sensitivity(
        examples, "model.norm.weight", [{"indices": [0], "direction": 1.0}],
        step_size=0.04, probe_size=0.02,
    ))
    old = float(workspace.read_tensor("model.norm.weight")[0])
    workspace.edit("model.norm.weight", [0], old + 0.05, expected_revision=workspace.revision)
    try:
        print(compare_evaluation(runtime, data, max_new_tokens=12,
                                 stop=["\n"], bootstrap_samples=100, seed=1729))
    finally:
        workspace.undo()
    print(activation_patch(
        runtime, "The capital of France is", "The capital of Germany is", " Paris",
        "model.layers.0.mlp", features=[0, 1, 2, 3],
    ))
    training = [
        {"prompt": "The sky above the garden is", "target": " blue"},
        {"prompt": "A glass of water is", "target": " clear"},
    ]
    heldout = [
        {"prompt": "The grass in the field is", "target": " green"},
        {"prompt": "A ripe banana is", "target": " yellow"},
    ]
    with TemporaryDirectory(prefix="nwl-sae-") as temp:
        destination = Path(temp) / "dictionary"
        print(train_sae(runtime, "model.layers.0.mlp", training, heldout,
                        destination, n_features=8, steps=25, l1=0.01, seed=1729))
        print(evaluate_sae(runtime, destination, heldout,
                           feature_index=0, feature_scale=0))
    assert workspace.summary()["edits"] == 0
    assert float(workspace.read_tensor("model.norm.weight")[0]) == old
    assert runtime.evaluate(examples)["mean_score"] == baseline_score
    assert sha256(model_dir / "model.safetensors") == source_hash
    assert all(not module._forward_hooks and not module._forward_pre_hooks
               for module in runtime.model.modules())
finally:
    workspace.close()
```

Different environments and library versions may change numerical values or generated outputs. This validation record applies to the pinned revision and actual measurement environment described above.
