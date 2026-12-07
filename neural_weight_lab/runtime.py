"""Measured, local interventions. Semantic explanations are deliberately not invented.

PyTorch and Transformers are optional: numerical SVD and checkpoint editing do
not require them. Research scores are teacher-forced target log probabilities,
not benchmark accuracy, knowledge, or a general measure of intelligence.
"""
from __future__ import annotations

import importlib.util
import hashlib
import json
import math
import os
from contextlib import contextmanager
from pathlib import Path

import numpy as np

SCORE_NAME = "mean_target_token_log_probability"
DEMO_FORMAT = "nwl-char-mlp-v1"
MAX_EXAMPLES = 64
MAX_TOKENS = 512
MAX_SVD_ELEMENTS = 262_144
MAX_ANALYSIS_PARAMETERS = 4_194_304


def _torch():
    try:
        import torch
        return torch
    except ImportError as exc:
        raise ValueError("Research runtime requires PyTorch: pip install 'neural-weight-lab[research]'") from exc


def _tiny_model(config):
    torch = _torch()
    vocabulary = config.get("vocabulary")
    if not isinstance(vocabulary, list) or not 4 <= len(vocabulary) <= 65_536 or any(not isinstance(v, str) for v in vocabulary):
        raise ValueError("Invalid demo vocabulary")
    if vocabulary[:4] != ["<pad>", "<bos>", "<unk>", "<eos>"] or len(set(vocabulary)) != len(vocabulary):
        raise ValueError("Demo vocabulary must have unique tokens and the expected special tokens")
    for key, maximum in (("context_length", 128), ("embedding_dim", 256), ("hidden_dim", 4096)):
        if type(config.get(key)) is not int or not 1 <= config[key] <= maximum:
            raise ValueError(f"Invalid demo {key}")
    estimated = len(vocabulary) * config["embedding_dim"] + config["hidden_dim"] * (config["context_length"] * config["embedding_dim"] + 1) + len(vocabulary) * (config["hidden_dim"] + 1)
    if estimated > int(os.getenv("NWL_MAX_RUNTIME_PARAMETERS", "100000000")):
        raise ValueError("Demo configuration exceeds the runtime parameter limit")

    class TinyCharMLP(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.context_length = int(config["context_length"])
            self.embed = torch.nn.Embedding(len(config["vocabulary"]), int(config["embedding_dim"]))
            self.mlp = torch.nn.Linear(self.context_length * int(config["embedding_dim"]), int(config["hidden_dim"]))
            self.head = torch.nn.Linear(int(config["hidden_dim"]), len(config["vocabulary"]))

        def forward(self, input_ids):
            # Output at t predicts token t+1, using only the preceding context.
            padded = torch.nn.functional.pad(input_ids, (self.context_length - 1, 0), value=0)
            windows = padded.unfold(1, self.context_length, 1)
            embedded = self.embed(windows).flatten(-2)
            return self.head(torch.nn.functional.silu(self.mlp(embedded)))

    return TinyCharMLP()


def create_demo(directory: Path) -> Path:
    """Train a tiny character predictor on a disclosed synthetic corpus offline.

    The checkpoint has real trained weights and autograd, but is not an LLM.
    Calling this repeatedly does not retrain or overwrite the demo checkpoint.
    """
    directory = Path(directory)
    config_path = directory / "nwl_model.json"
    if config_path.is_file() and (directory / "model.safetensors").is_file():
        if json.loads(config_path.read_text(encoding="utf-8")).get("format") != DEMO_FORMAT:
            raise ValueError("Existing demo directory has an unsupported model configuration")
        return directory
    if directory.exists() and any(directory.iterdir()):
        raise ValueError("Demo destination must be empty; existing files will not be overwritten")
    torch = _torch()
    from safetensors.torch import save_file

    examples = [
        {"prompt": "hello", "target": " world", "group": "greeting"},
        {"prompt": "good", "target": " morning", "group": "greeting"},
        {"prompt": "1 + 1 =", "target": " 2", "group": "arithmetic"},
        {"prompt": "2 + 2 =", "target": " 4", "group": "arithmetic"},
        {"prompt": "3 + 3 =", "target": " 6", "group": "arithmetic"},
        {"prompt": "the sky is", "target": " blue", "group": "facts"},
        {"prompt": "the sun is", "target": " bright", "group": "facts"},
        {"prompt": "def greet():", "target": " return hello", "group": "code"},
        {"prompt": "a Python function starts with", "target": " def", "group": "language"},
        {"prompt": "welcome", "target": " friend", "group": "language"},
    ]
    corpus = "\n".join(x["prompt"] + x["target"] for x in examples) + "\n"
    chars = ["<pad>", "<bos>", "<unk>", "<eos>"] + sorted(set(corpus))
    config = {
        "format": DEMO_FORMAT, "name": "Tiny character lab (synthetic training demo)",
        "vocabulary": chars, "context_length": 12, "embedding_dim": 16,
        "hidden_dim": 48, "seed": 1729, "training_steps": 180,
        "training_corpus": corpus,
        "disclaimer": "Trained on the included synthetic corpus. Evaluation on these examples is in-sample and is not an LLM capability benchmark.",
    }
    vocab = {v: i for i, v in enumerate(chars)}
    tokens = torch.tensor([1] + [vocab[c] for c in corpus] + [3], dtype=torch.long)
    # Independent context windows make training quick and deterministic on CPU.
    padded = torch.nn.functional.pad(tokens[:-1], (11, 0), value=0)
    windows = padded.unfold(0, 12, 1)
    targets = tokens[1:]
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(min(threads, 2))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(config["seed"])
            model = _tiny_model(config)
            optimizer = torch.optim.Adam(model.parameters(), lr=0.012)
            for _ in range(config["training_steps"]):
                optimizer.zero_grad(set_to_none=True)
                logits = model(windows)[:, -1, :]
                loss = torch.nn.functional.cross_entropy(logits, targets)
                loss.backward()
                optimizer.step()
            config["training_loss"] = float(loss.detach())
            directory.mkdir(parents=True, exist_ok=True)
            save_file({k: v.detach().contiguous() for k, v in model.state_dict().items()}, str(directory / "model.safetensors"))
    finally:
        torch.set_num_threads(threads)
    config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (directory / "examples.json").write_text(json.dumps(examples, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return directory


class ResearchRuntime:
    """One executable view of a workspace; caller serializes all operations.

    Loading is lazy. Temporary experiments change only the loaded model and
    restore the exact tensor in a finally block. Workspace edits remain the
    single source of truth and are synchronized on revision change.
    """
    def __init__(self, workspace):
        self.workspace = workspace
        self.model = None
        self.tokenizer = None
        self._loaded_revision = None
        self._config = None
        self._backend = None
        self._params = {}
        self._tensor_meta = {x["name"]: x for x in workspace.list_tensors()}
        source = Path(workspace.summary()["source"])
        self._source_name = source.name
        self._source_is_file = source.is_file()
        self.directory = source if source.is_dir() else source.parent
        self._metadata = self._metadata_signature()
        self._metadata_hashes = None
        self._execution_dtype_name = "float64" if any(x["dtype"] in {"F64", "float64"} for x in self._tensor_meta.values()) else "float32"

    def _metadata_signature(self):
        names = {"nwl_model.json", "config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
                 "special_tokens_map.json", "added_tokens.json", "vocab.json", "vocab.txt", "merges.txt", "chat_template.jinja",
                 "model.safetensors.index.json"}
        result = {}
        for path in sorted(self.directory.iterdir()):
            if path.name not in names and path.suffix not in {".model", ".tiktoken"}:
                continue
            if not path.is_file():
                continue
            stat = path.stat()
            result[path.name] = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        return result

    def _check_provenance(self):
        if self._metadata_signature() != self._metadata:
            raise ValueError("Model architecture or tokenizer files changed on disk. Reopen the checkpoint before running or applying experiments.")

    def provenance(self):
        """Reproducibility information independent of mutable model revisions."""
        self._check_provenance()
        if self._metadata_hashes is None:
            entries = []
            for name, signature in self._metadata.items():
                digest = hashlib.sha256()
                with (self.directory / name).open("rb") as stream:
                    for chunk in iter(lambda: stream.read(1_048_576), b""):
                        digest.update(chunk)
                entries.append({"name": name, "bytes": signature[2], "sha256": digest.hexdigest()})
            self._check_provenance()
            self._metadata_hashes = entries
        return {"backend": self._backend or self.info().get("backend"), "compute_dtype": self._execution_dtype_name,
                "device": str(getattr(self, "_device", os.getenv("NWL_DEVICE", "auto"))), "metadata": self._metadata_hashes,
                "tokenization": "Character IDs for the demo; prompt and target encoded separately for Hugging Face.",
                "precision_policy": "Reference execution uses float32, or float64 when a source tensor is F64. Proposed values are rounded to each checkpoint tensor's storage dtype."}

    @property
    def revision(self):
        return self.workspace.summary()["revision"]

    def info(self):
        summary = self.workspace.summary()
        result = {"available": False, "backend": None, "model_type": "checkpoint-only", "parameters": summary["parameters"],
                  "capabilities": ["decompose"], "score_name": SCORE_NAME, "revision": self.revision, "compute_dtype": self._execution_dtype_name}
        try:
            self._check_provenance()
        except (OSError, ValueError) as exc:
            result["reason"] = str(exc)
            return result
        if not importlib.util.find_spec("torch"):
            result["reason"] = "Install the research extra for autograd and executable model experiments."
            return result
        config = self.directory / "nwl_model.json"
        if config.is_file():
            try:
                parsed = json.loads(config.read_text(encoding="utf-8"))
            except (ValueError, OSError):
                result["reason"] = "Invalid nwl_model.json"
                return result
            if parsed.get("format") == DEMO_FORMAT:
                result.update(available=True, backend="torch-demo", model_type="tiny-char-mlp", demo=True,
                              limitations=[parsed.get("disclaimer", "Synthetic demo, not an LLM."), "Semantic labels are unverified; scores measure the supplied examples only."])
        elif (self.directory / "config.json").is_file():
            if self._source_is_file and self._source_name != "model.safetensors":
                result["reason"] = "Hugging Face execution requires the checkpoint directory or its exact model.safetensors file. Custom single-file names are editable but cannot be executed."
                return result
            if self._source_is_file and (self.directory / "model.safetensors.index.json").is_file():
                result["reason"] = "Open the checkpoint directory to execute a sharded model; a single shard is incomplete."
                return result
            if importlib.util.find_spec("transformers"):
                result.update(available=True, backend="transformers", model_type="local-causal-lm", demo=False,
                              limitations=["Runtime support is confirmed on first load. Architecture and tokenizer must be supported locally.",
                                           "No remote code or remote model downloads. Target log probabilities use separately tokenized prompt and target."])
            else:
                result["reason"] = "Install transformers using the research extra to execute a local Hugging Face causal LM."
        else:
            result["reason"] = "Weights can be edited, but inference needs nwl_model.json or a local Hugging Face config.json and tokenizer."
        if result["available"]:
            limit = int(os.getenv("NWL_MAX_RUNTIME_PARAMETERS", "100000000"))
            if summary["parameters"] > limit:
                result.update(available=False, reason=f"Runtime limit is {limit:,} parameters. Increase NWL_MAX_RUNTIME_PARAMETERS only when sufficient memory is available.")
            else:
                result["capabilities"] = ["predict", "evaluate", "sensitivity", "rank", "ablate", "activations", "decompose", "optimize"]
        return result

    def _ensure_model(self):
        self._check_provenance()
        torch = _torch()
        if self.model is None:
            info = self.info()
            if not info["available"]:
                raise ValueError(info.get("reason", "Runtime unavailable"))
            self._backend = info["backend"]
            requested = os.getenv("NWL_DEVICE", "auto")
            device = "cuda" if requested == "auto" and torch.cuda.is_available() else "cpu" if requested == "auto" else requested
            if device not in {"cpu", "cuda", "mps"} and not device.startswith("cuda:"):
                raise ValueError("NWL_DEVICE must be auto, cpu, cuda, cuda:N, or mps")
            execution_dtype = getattr(torch, self._execution_dtype_name)
            if self._backend == "torch-demo":
                self._config = json.loads((self.directory / "nwl_model.json").read_text(encoding="utf-8"))
                self.model = _tiny_model(self._config).to(device=device, dtype=execution_dtype)
            else:
                from transformers import AutoModelForCausalLM, AutoTokenizer
                self.tokenizer = AutoTokenizer.from_pretrained(str(self.directory), local_files_only=True, trust_remote_code=False)
                model, loading = AutoModelForCausalLM.from_pretrained(str(self.directory), local_files_only=True, trust_remote_code=False,
                                                                     use_safetensors=True, torch_dtype=execution_dtype, output_loading_info=True)
                if loading.get("missing_keys") or loading.get("mismatched_keys") or loading.get("error_msgs"):
                    raise ValueError("Local checkpoint is incomplete or incompatible with its model architecture; randomly initialized replacements are not allowed")
                self.model = model.to(device)
                if getattr(self.model.config, "is_encoder_decoder", False):
                    self.model = None
                    raise ValueError("This runtime supports causal language models, not encoder-decoder checkpoints")
            self.model.eval()
            self._params = dict(self.model.named_parameters(remove_duplicate=False))
            self._device = next(self.model.parameters()).device
        if self._loaded_revision != self.revision:
            state = self.model.state_dict()
            if self._backend == "torch-demo" and set(state) != set(self._tensor_meta):
                raise ValueError("Demo checkpoint tensors do not match the declared architecture")
            unexpected = set(self._tensor_meta) - set(state)
            if unexpected:
                raise ValueError(f"Checkpoint contains tensors not present in the executable model: {', '.join(sorted(unexpected)[:5])}")
            for name, meta in self._tensor_meta.items():
                if tuple(meta["shape"]) != tuple(state[name].shape):
                    raise ValueError(f"Model shape mismatch for {name}")
            # Every executable parameter must be sourced from this workspace,
            # not from a neighboring checkpoint that HF happened to load.
            # Tied aliases may legitimately be deduplicated by SafeTensors.
            def storage_key(tensor):
                return (tensor.untyped_storage().data_ptr(), tensor.storage_offset(), tuple(tensor.shape), tuple(tensor.stride()), tensor.dtype)
            covered = {storage_key(state[name]) for name in self._tensor_meta}
            uncovered = [name for name, parameter in self._params.items() if storage_key(parameter) not in covered]
            if uncovered:
                raise ValueError(f"Workspace does not cover all executable model parameters: {', '.join(uncovered[:5])}. Open the complete checkpoint directory.")
            aliases = {}
            with torch.no_grad():
                for name in self._tensor_meta:
                    value = torch.as_tensor(np.array(self.workspace.read_tensor(name), copy=True), device=self._device).to(state[name].dtype)
                    if value.shape != state[name].shape:
                        raise ValueError(f"Model shape mismatch for {name}")
                    ptr = (state[name].untyped_storage().data_ptr(), state[name].storage_offset(), tuple(state[name].shape))
                    if ptr in aliases and not torch.equal(value, state[name]):
                        raise ValueError(f"Tied checkpoint tensors disagree: {aliases[ptr]} and {name}. Update both consistently before running experiments.")
                    state[name].copy_(value)
                    aliases[ptr] = name
            self._loaded_revision = self.revision
        return self.model

    def _encode(self, text):
        if self._backend == "torch-demo":
            vocab = {v: i for i, v in enumerate(self._config["vocabulary"])}
            return [vocab.get(char, 2) for char in text]
        return self.tokenizer.encode(text, add_special_tokens=False)

    def _decode(self, ids):
        if self._backend == "torch-demo":
            vocab = self._config["vocabulary"]
            return "".join(vocab[i] if i >= 4 else "�" if i == 2 else "" for i in ids)
        return self.tokenizer.decode(ids, skip_special_tokens=True)

    def _bos(self):
        if self._backend == "torch-demo":
            return 1
        token = self.tokenizer.bos_token_id
        if token is None:
            token = self.tokenizer.eos_token_id
        if token is None:
            raise ValueError("An empty prompt requires a tokenizer BOS or EOS token")
        return token

    def _context_limit(self):
        configured = getattr(getattr(self.model, "config", None), "max_position_embeddings", MAX_TOKENS)
        return min(MAX_TOKENS, int(configured))

    def _logits(self, ids):
        if self._backend == "torch-demo":
            return self.model(ids)
        return self.model(input_ids=ids, use_cache=False).logits

    def _validate_examples(self, examples):
        if not isinstance(examples, list) or not 1 <= len(examples) <= MAX_EXAMPLES:
            raise ValueError(f"Provide between 1 and {MAX_EXAMPLES} examples")
        validated = []
        for item in examples:
            if not isinstance(item, dict) or not isinstance(item.get("prompt"), str) or not isinstance(item.get("target"), str):
                raise ValueError("Every example needs string prompt and target")
            if not item["target"]:
                raise ValueError("Target must not be empty")
            if len(item["prompt"]) + len(item["target"]) > 8192:
                raise ValueError("Example text exceeds 8192 characters")
            group = item.get("group", "default")
            if not isinstance(group, str) or len(group) > 80:
                raise ValueError("Example group must be a string of at most 80 characters")
            validated.append({"prompt": item["prompt"], "target": item["target"], "group": group})
        return validated

    def _score(self, prompt, target):
        torch = _torch()
        prompt_ids = self._encode(prompt) or [self._bos()]
        target_ids = self._encode(target)
        if not target_ids:
            raise ValueError("Target must encode to at least one token")
        tokens = prompt_ids + target_ids
        context_limit = self._context_limit()
        if len(tokens) > context_limit:
            raise ValueError(f"Example exceeds the {context_limit}-token research limit; shorten prompt or target")
        inputs = torch.tensor([tokens[:-1]], dtype=torch.long, device=self._device)
        logits = self._logits(inputs)[0, len(prompt_ids) - 1:, :]
        if logits.dtype != torch.float64:
            logits = logits.float()
        expected = torch.tensor(target_ids, dtype=torch.long, device=self._device)
        selected = torch.log_softmax(logits, -1).gather(1, expected[:, None]).squeeze(1)
        score = selected.mean()
        if not torch.isfinite(score):
            raise ValueError("Model produced a non-finite score; inspect the active edits")
        return score, len(target_ids)

    def _parameter(self, tensor):
        self._ensure_model()
        if tensor not in self._params:
            raise ValueError(f"{tensor} is not an executable model parameter")
        param = self._params[tensor]
        stored_aliases = [name for name, value in self._params.items() if value is param and name in self._tensor_meta]
        if len(stored_aliases) > 1:
            raise ValueError(f"Parameter is tied to multiple separately stored tensors ({', '.join(stored_aliases)}). Export a checkpoint with deduplicated tied tensors before parameter interventions.")
        if not param.is_floating_point():
            raise ValueError("Only floating-point parameters support gradients")
        if param.numel() > MAX_ANALYSIS_PARAMETERS:
            raise ValueError(f"Selected tensor exceeds the {MAX_ANALYSIS_PARAMETERS:,}-parameter analysis limit")
        for candidate in self.model.parameters():
            candidate.requires_grad_(candidate is param)
        return param

    @staticmethod
    def _indices(param, indices):
        if not isinstance(indices, list) or len(indices) != param.ndim or any(type(i) is not int for i in indices):
            raise ValueError("Indices must contain one integer per tensor dimension")
        if any(i < 0 or i >= n for i, n in zip(indices, param.shape)):
            raise ValueError("Parameter index is out of range")
        return tuple(indices)

    def _quantized(self, tensor, value):
        if not math.isfinite(value):
            raise ValueError("Values and deltas must be finite")
        torch = _torch()
        dtype = self._tensor_meta[tensor]["dtype"]
        types = {"F16": torch.float16, "float16": torch.float16, "BF16": torch.bfloat16, "bfloat16": torch.bfloat16,
                 "F32": torch.float32, "float32": torch.float32, "F64": torch.float64, "float64": torch.float64}
        if dtype not in types:
            raise ValueError(f"Runtime intervention is unsupported for dtype {dtype}")
        result = float(torch.tensor(value, dtype=types[dtype]))
        if not math.isfinite(result):
            raise ValueError("Requested value overflows the checkpoint dtype")
        return result

    @contextmanager
    def _temporary(self, parameter, changed):
        torch = _torch()
        saved = parameter.detach().clone()
        try:
            with torch.no_grad():
                parameter.copy_(changed)
            yield
        finally:
            with torch.no_grad():
                parameter.copy_(saved)

    def _gradient(self, examples, parameter):
        torch = _torch()
        total = torch.zeros_like(parameter)
        for example in examples:
            score, _ = self._score(example["prompt"], example["target"])
            if not score.requires_grad:
                # A selected expert/branch can be completely unused for an
                # input. With all other parameters frozen there is no graph.
                continue
            grad, = torch.autograd.grad(score, parameter, allow_unused=True)
            if grad is not None:
                total.add_(grad.detach() / len(examples))
        if not torch.isfinite(total).all():
            raise ValueError("Gradient contains non-finite values")
        return total

    def predict(self, prompt, max_new_tokens=32):
        self._ensure_model()
        torch = _torch()
        if not isinstance(prompt, str) or len(prompt) > 8192:
            raise ValueError("Prompt must be a string of at most 8192 characters")
        if type(max_new_tokens) is not int or not 1 <= max_new_tokens <= 128:
            raise ValueError("max_new_tokens must be between 1 and 128")
        ids = self._encode(prompt) or [self._bos()]
        context_limit = self._context_limit()
        if len(ids) + max_new_tokens > context_limit:
            raise ValueError(f"Prompt plus generation exceeds the {context_limit}-token limit")
        generated, scores = [], []
        eos = 3 if self._backend == "torch-demo" else self.tokenizer.eos_token_id
        with torch.no_grad():
            for _ in range(max_new_tokens):
                logits = self._logits(torch.tensor([ids], dtype=torch.long, device=self._device))[0, -1]
                if logits.dtype != torch.float64:
                    logits = logits.float()
                if not torch.isfinite(logits).all():
                    raise ValueError("Model produced non-finite logits")
                token = int(logits.argmax())
                scores.append(float(torch.log_softmax(logits, -1)[token]))
                generated.append(token)
                ids.append(token)
                if token == eos:
                    break
        completion = self._decode(generated)
        return {"text": prompt + completion, "completion": completion, "token_scores": scores, "backend": self._backend,
                "revision": self.revision, "decoding": "greedy", "generated_tokens": len(generated)}

    def evaluate(self, examples):
        self._ensure_model()
        examples = self._validate_examples(examples)
        torch = _torch()
        measured = []
        groups = {}
        with torch.no_grad():
            for example in examples:
                score, count = self._score(example["prompt"], example["target"])
                value = float(score)
                measured.append({**example, "score": value, "target_tokens": count})
                groups.setdefault(example["group"], []).append(value)
        return {"score_name": SCORE_NAME, "mean_score": float(np.mean([x["score"] for x in measured])),
                "groups": {k: {"mean_score": float(np.mean(v)), "examples": len(v)} for k, v in groups.items()},
                "examples": measured, "revision": self.revision, "higher_is_better": True,
                "aggregation": "Mean of per-example mean target-token log probabilities; groups are user labels, not inferred capabilities."}

    def sensitivity(self, prompt, target, tensor, indices, delta):
        examples = self._validate_examples([{"prompt": prompt, "target": target}])
        parameter = self._parameter(tensor)
        index = self._indices(parameter, indices)
        delta = float(delta)
        if not math.isfinite(delta):
            raise ValueError("Delta must be finite")
        original = float(parameter[index].detach())
        new_value = self._quantized(tensor, original + delta)
        effective_delta = new_value - original
        baseline = self.evaluate(examples)["mean_score"]
        gradient = float(self._gradient(examples, parameter)[index])
        changed = parameter.detach().clone()
        changed[index] = new_value
        with self._temporary(parameter, changed):
            edited = self.evaluate(examples)["mean_score"]
        actual = edited - baseline
        predicted = gradient * effective_delta
        return {"baseline_score": baseline, "gradient": gradient, "delta": delta, "effective_delta": effective_delta,
                "predicted_change": predicted, "actual_change": actual, "edited_score": edited,
                "absolute_error": abs(predicted - actual), "original_value": original, "new_value": new_value,
                "tensor": tensor, "indices": indices, "score_name": SCORE_NAME, "revision": self.revision,
                "method": "Autograd first-order approximation versus a temporary, dtype-rounded intervention.",
                "interpretation": "Local sensitivity of this prompt-target score, not a semantic label or global capability prediction."}

    def rank(self, examples, tensor, top_k=12):
        examples = self._validate_examples(examples)
        parameter = self._parameter(tensor)
        if type(top_k) is not int or not 1 <= top_k <= 128:
            raise ValueError("top_k must be between 1 and 128")
        gradient = self._gradient(examples, parameter).cpu().numpy()
        flat = gradient.reshape(-1)
        count = min(top_k, flat.size)
        selected = np.argsort(-np.abs(flat), kind="stable")[:count]
        return {"tensor": tensor, "score_name": SCORE_NAME, "revision": self.revision,
                "candidates": [{"indices": [int(x) for x in np.unravel_index(int(i), gradient.shape)],
                                "gradient": float(flat[i]), "score": float(abs(flat[i]))} for i in selected],
                "method": "Absolute gradient of the mean example score, within the selected tensor only.",
                "interpretation": "Candidates require intervention testing. High gradient is not a semantic explanation or guaranteed beneficial edit."}

    @staticmethod
    def _window(parameter, row, col, rows, cols):
        if any(type(v) is not int for v in (row, col, rows, cols)) or min(row, col) < 0 or min(rows, cols) <= 0:
            raise ValueError("Window coordinates must be nonnegative integers and sizes must be positive")
        shape = (math.prod(parameter.shape[:-1]), parameter.shape[-1]) if parameter.ndim > 1 else (1, parameter.numel())
        if row >= shape[0] or col >= shape[1] or row + rows > shape[0] or col + cols > shape[1]:
            raise ValueError("Ablation window is outside the tensor")
        if rows * cols > 65_536:
            raise ValueError("Ablation window exceeds 65,536 values")
        return shape

    def ablate(self, examples, tensor, row=0, col=0, rows=1, cols=1):
        examples = self._validate_examples(examples)
        parameter = self._parameter(tensor)
        matrix_shape = self._window(parameter, row, col, rows, cols)
        baseline = self.evaluate(examples)
        changed = parameter.detach().clone()
        changed.reshape(matrix_shape)[row:row + rows, col:col + cols] = 0
        with self._temporary(parameter, changed):
            modified = self.evaluate(examples)
        return {"baseline": baseline, "modified": modified, "difference": modified["mean_score"] - baseline["mean_score"],
                "group_differences": {k: modified["groups"][k]["mean_score"] - v["mean_score"] for k, v in baseline["groups"].items()},
                "tensor": tensor, "window": {"row": row, "col": col, "rows": rows, "cols": cols},
                "revision": self.revision, "score_name": SCORE_NAME,
                "interpretation": "Measured zero ablation on the supplied examples. Necessity under ablation does not establish sufficiency or semantic identity."}

    def activations(self, prompt, module=None):
        self._ensure_model()
        torch = _torch()
        if not isinstance(prompt, str) or len(prompt) > 8192:
            raise ValueError("Prompt must be a string of at most 8192 characters")
        modules = dict(self.model.named_modules())
        if module is not None and module not in modules:
            raise ValueError("Unknown module")
        selected = [(module, modules[module])] if module else [(n, m) for n, m in modules.items() if n and not list(m.children())][:32]
        results, handles = [], []
        def hook(name):
            def capture(_module, _inputs, output):
                value = output[0] if isinstance(output, tuple) else output
                if not isinstance(value, torch.Tensor):
                    return
                data = value.detach().float()
                # Bounded summary. Never retains the computation graph.
                sample = data.reshape(-1)[:65_536]
                if not sample.numel():
                    return
                if not torch.isfinite(sample).all():
                    raise ValueError("Activation contains non-finite values")
                results.append({"module": name, "shape": list(value.shape), "mean": float(sample.mean()),
                                "std": float(sample.std(unbiased=False)), "min": float(sample.min()), "max": float(sample.max()),
                                "sampled_elements": sample.numel(), "scope": "first 65,536 elements maximum"})
            return capture
        try:
            for name, layer in selected:
                handles.append(layer.register_forward_hook(hook(name)))
            ids = self._encode(prompt) or [self._bos()]
            if len(ids) > self._context_limit():
                raise ValueError("Prompt exceeds research token limit")
            with torch.no_grad():
                self._logits(torch.tensor([ids], dtype=torch.long, device=self._device))
        finally:
            for handle in handles:
                handle.remove()
        return {"activations": results, "revision": self.revision, "interpretation": "Measured activation statistics; semantic role is unverified."}

    def decompose(self, tensor, rank=6):
        if tensor not in self._tensor_meta:
            raise ValueError("Unknown tensor")
        meta = self._tensor_meta[tensor]
        if len(meta["shape"]) != 2:
            raise ValueError("SVD currently requires a matrix (rank-2 tensor)")
        if meta["count"] > MAX_SVD_ELEMENTS:
            raise ValueError(f"SVD is bounded to {MAX_SVD_ELEMENTS:,} elements; select a smaller matrix")
        if type(rank) is not int or not 1 <= rank <= 64:
            raise ValueError("Rank must be between 1 and 64")
        values = np.asarray(self.workspace.read_tensor(tensor), dtype=np.float64)
        if not np.isfinite(values).all() or min(values.shape) == 0:
            raise ValueError("SVD requires a nonempty finite matrix")
        scale = float(np.max(np.abs(values)))
        u, scaled_s, vt = np.linalg.svd(values / scale if scale else values, full_matrices=False)
        with np.errstate(over="ignore", invalid="ignore"):
            s = scaled_s * scale if scale else scaled_s
        if not np.isfinite(s).all():
            raise ValueError("Singular values exceed finite float64 range; rescale the matrix before SVD")
        count = min(rank, len(s))
        # Ratios are invariant to scale. Squaring original F64 singular values
        # can overflow even when every source element and singular value is finite.
        energy = np.square(scaled_s / scaled_s[0]) if scaled_s[0] else np.zeros_like(scaled_s)
        total = float(energy.sum())
        return {"tensor": tensor, "method": "SVD (numerical, not semantic)", "rank": count, "revision": self.revision,
                "singular_values": s[:count].tolist(), "explained_energy": float(energy[:count].sum() / total) if total else 1.0,
                "relative_reconstruction_error": float(np.sqrt(energy[count:].sum() / total)) if total else 0.0,
                "components": [{"index": i, "singular_value": float(s[i]), "energy_fraction": float(energy[i] / total) if total else 0.0,
                                "top_input_indices": np.argsort(-np.abs(vt[i]))[:8].tolist(),
                                "top_output_indices": np.argsort(-np.abs(u[:, i]))[:8].tolist()} for i in range(count)],
                "interpretation": "Singular directions describe matrix geometry. They are not VPD, SAE features, or proven semantic functions."}

    def optimize(self, target_examples, preserve_examples, tensor, step_size=0.01, max_parameters=4096):
        """Propose a measured, bounded edit with a per-example tangent constraint.

        Constraints preserve scalar surrogate scores only to first order. They
        do not preserve all outputs, all tasks, or performance outside the data.
        """
        torch = _torch()
        targets = self._validate_examples(target_examples)
        preserve = self._validate_examples(preserve_examples)
        parameter = self._parameter(tensor)
        step_size = float(step_size)
        if not math.isfinite(step_size) or not 0 < step_size <= 1:
            raise ValueError("step_size must be finite, greater than 0, and at most 1")
        if type(max_parameters) is not int or not 1 <= max_parameters <= 4096:
            raise ValueError("max_parameters must be between 1 and 4096")
        g = self._gradient(targets, parameter).reshape(-1)
        count = min(max_parameters, g.numel())
        chosen = torch.topk(g.abs(), count, sorted=True).indices
        target_gradient = g[chosen].double()
        rows = [self._gradient([example], parameter).reshape(-1)[chosen].double() for example in preserve]
        a = torch.stack(rows)
        # SVD yields a stable row-space projection, including rank-deficient A.
        _u, s, vh = torch.linalg.svd(a, full_matrices=False)
        threshold = float(s.max()) * max(a.shape) * torch.finfo(torch.float64).eps if s.numel() else 0
        active = s > threshold
        basis = vh[active]
        direction = target_gradient - basis.T @ (basis @ target_gradient)
        norm = float(torch.linalg.vector_norm(direction))
        target_norm = float(torch.linalg.vector_norm(target_gradient))
        if norm <= max(1e-12, target_norm * 1e-8):
            raise ValueError("No usable target-improving direction remains under these local preservation constraints")
        delta = direction / norm * step_size
        saved = parameter.detach().clone()
        changed = saved.clone()
        changes = []
        flat = changed.reshape(-1)
        for index, d in zip(chosen.cpu().tolist(), delta.cpu().tolist()):
            old = float(flat[index])
            new = self._quantized(tensor, old + d)
            flat[index] = new
            if new != old:
                changes.append({"tensor": tensor, "indices": [int(v) for v in np.unravel_index(index, tuple(parameter.shape))],
                                "old_value": old, "new_value": new})
        before_target, before_preserve = self.evaluate(targets), self.evaluate(preserve)
        with self._temporary(parameter, changed):
            after_target, after_preserve = self.evaluate(targets), self.evaluate(preserve)
        group_differences = {k: after_preserve["groups"][k]["mean_score"] - v["mean_score"] for k, v in before_preserve["groups"].items()}
        return {"tensor": tensor, "revision": self.revision, "score_name": SCORE_NAME, "applied": False, "changes": changes,
                "target_before": before_target["mean_score"], "target_after": after_target["mean_score"],
                "target_change": after_target["mean_score"] - before_target["mean_score"],
                "preserve_before": before_preserve["mean_score"], "preserve_after": after_preserve["mean_score"],
                "preserve_change": after_preserve["mean_score"] - before_preserve["mean_score"], "preserve_group_changes": group_differences,
                "max_preserve_example_change": max(abs(y["score"] - x["score"]) for x, y in zip(before_preserve["examples"], after_preserve["examples"])),
                "constraint_rank": int(active.sum()), "proposed_parameters": len(changes), "step_l2": float(torch.linalg.vector_norm(changed - saved)),
                "retained_gradient_fraction": norm / target_norm,
                "method": "Selected-coordinate gradient ascent projected onto the nullspace of per-example preservation-score gradients.",
                "interpretation": "Measured proposal, not applied. First-order constraints and these examples provide no global preservation guarantee. Validate on held-out data before applying."}
