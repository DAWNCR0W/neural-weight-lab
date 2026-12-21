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
import random
import re
import unicodedata
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from .compatibility import EXECUTION_DTYPE_BYTES, FLOAT_DTYPES, execution_dtype
from .tensors import (
    _declared_tokenizer_assets, _named_chat_template_assets,
    _hash_declared_tokenizer_asset, _read_named_chat_template,
)

SCORE_NAME = "mean_target_token_log_probability"
DEMO_FORMAT = "nwl-char-mlp-v1"
MAX_EXAMPLES = 64
MAX_TOKENS = 512
MAX_SVD_ELEMENTS = 262_144
MAX_ANALYSIS_PARAMETERS = 4_194_304
MAX_DIRECTION_COORDINATES = 4096
MAX_SYNC_CHUNK_ELEMENTS = 1_048_576
MAX_SPARSE_SYNC_CELLS = 4_096

# Legacy text-only Gemma 3n saves a language-model prefix also used in the
# multimodal checkpoint. Bind this exact prefix on the installed text class.
_CHECKPOINT_PREFIX_ALIASES = {
    ("transformers.models.gemma3n.modeling_gemma3n", "Gemma3nForCausalLM"):
        ("model.language_model", "model"),
}


class _NonFiniteScoreError(ValueError):
    """Unusable score evidence must never pass a measured acceptance gate."""


def _finite_mean(values):
    values = [float(value) for value in values]
    if not values or not all(math.isfinite(value) for value in values):
        raise _NonFiniteScoreError("Score aggregation requires nonempty finite values")
    # A finite mean must not overflow merely because its unscaled sum does.
    scale = max(abs(value) for value in values)
    return math.fsum(value / scale for value in values) / len(values) * scale if scale else 0.0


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
    def __init__(self, workspace, *, execution_precision=None):
        self.workspace = workspace
        self.model = None
        self.tokenizer = None
        self._loaded_revision = None
        self._sync_bindings = {}
        self._sync_versions = {}
        self._config = None
        self._backend = None
        self._params = {}
        self._checkpoint_name_map = {}
        self._native_aliases = {}
        self._derived_buffers = set()
        self._execution_check = None
        self._last_load_error = None
        self._tensor_meta = {x["name"]: x for x in workspace.list_tensors()}
        source = Path(workspace.summary()["source"])
        self._source_name = source.name
        self._source_is_file = source.is_file()
        self.directory = source if source.is_dir() else source.parent
        self._chat_template_assets_error = None
        self._tokenizer_assets_error = None
        self._declared_tokenizer_files = set()
        self._metadata = self._metadata_signature()
        self._initial_chat_template_assets_error = self._chat_template_assets_error
        self._initial_tokenizer_assets_error = self._tokenizer_assets_error
        self._metadata_hashes = None
        self._execution_precision = execution_precision or os.getenv("NWL_EXECUTION_DTYPE", "reference")
        self._execution_dtype_error = None
        try:
            self._execution_dtype_name = execution_dtype(
                (item["dtype"] for item in self._tensor_meta.values()), self._execution_precision
            )
        except ValueError as exc:
            self._execution_dtype_name = None
            self._execution_dtype_error = str(exc)

    def for_precision(self, policy):
        """Select a job-local precision without retaining two model copies.

        The caller owns the model lock. Drop only the reloadable inference
        cache. Workspace revisions, edits and the session policy stay intact.
        """
        self._check_provenance()
        if policy in ("current", self._execution_precision):
            return self
        if policy not in ("reference", "native"):
            raise ValueError("Choose reference or native execution.")
        alternate = ResearchRuntime(self.workspace, execution_precision=policy)
        if alternate._execution_dtype_error:
            raise ValueError(alternate._execution_dtype_error)
        if self.model is not None:
            self.model, self.tokenizer, self._params = None, None, {}
            self._loaded_revision, self._backend = None, None
            self._checkpoint_name_map, self._derived_buffers = {}, set()
            self._native_aliases = {}
            self._execution_check = None
        return alternate

    def _metadata_signature(self):
        names = {"nwl_model.json", "config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
                 "special_tokens_map.json", "added_tokens.json", "vocab.json", "vocab.txt", "merges.txt", "chat_template.jinja",
                 "model.safetensors.index.json", "adapter_config.json"}
        result = {}
        for path in sorted(self.directory.iterdir()):
            if path.name not in names and path.suffix not in {".model", ".tiktoken"}:
                continue
            if not path.is_file():
                continue
            stat = path.stat()
            result[path.name] = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        self._tokenizer_assets_error = None
        try:
            assets, _kwargs = _declared_tokenizer_assets(self.directory)
            result.update(assets)
            self._declared_tokenizer_files = set(assets)
        except (ValueError, OSError) as exc:
            self._tokenizer_assets_error = str(exc)
        self._chat_template_assets_error = None
        try:
            result.update(_named_chat_template_assets(self.directory))
        except (ValueError, OSError) as exc:
            # Keep byte inspection available for unsupported metadata layouts.
            # Loading, provenance and directory export surface the blocker.
            self._chat_template_assets_error = str(exc)
        return result

    def _check_provenance(self):
        signature = self._metadata_signature()
        tokenizer_error = self._tokenizer_assets_error or self._initial_tokenizer_assets_error
        if tokenizer_error is not None:
            raise ValueError(f"Invalid declared tokenizer assets: {tokenizer_error}; reopen after correcting them")
        assets_error = self._chat_template_assets_error or self._initial_chat_template_assets_error
        if assets_error is not None:
            raise ValueError(f"Invalid local named chat template assets: {assets_error}; reopen after correcting them")
        if signature != self._metadata:
            raise ValueError("Model architecture or tokenizer files changed on disk. Reopen the checkpoint before running or applying experiments.")

    def provenance(self):
        """Reproducibility information independent of mutable model revisions."""
        self._check_provenance()
        if self._metadata_hashes is None:
            entries = []
            for name, signature in self._metadata.items():
                digest = hashlib.sha256()
                declared_digest = None
                if name.startswith("additional_chat_templates/"):
                    digest.update(_read_named_chat_template(self.directory, name, signature))
                elif name in self._declared_tokenizer_files:
                    declared_digest = _hash_declared_tokenizer_asset(self.directory, name, signature).hex()
                else:
                    with (self.directory / name).open("rb") as stream:
                        for chunk in iter(lambda: stream.read(1_048_576), b""):
                            digest.update(chunk)
                entries.append({"name": name, "bytes": signature[2], "sha256": declared_digest or digest.hexdigest()})
            self._check_provenance()
            self._metadata_hashes = entries
        precision_policy = (
            "Native execution uses the uniform floating-point checkpoint storage dtype. Individual operators may accumulate in a different dtype."
            if self._execution_precision == "native" else
            "Reference execution uses float32, or float64 when a source tensor is F64."
        )
        return {"backend": self._backend or self.info().get("backend"), "compute_dtype": self._execution_dtype_name,
                "execution_precision": self._execution_precision,
                "device": str(getattr(self, "_device", os.getenv("NWL_DEVICE", "auto"))), "metadata": self._metadata_hashes,
                "tokenization": "Character IDs for the demo; prompt and target encoded separately for Hugging Face.",
                "precision_policy": precision_policy + " Proposed values are rounded to each checkpoint tensor's storage dtype.",
                "forward_policy": "Native causal execution uses structured outputs, no KV cache, and no optional attention/hidden-state outputs. Runtime configuration overrides return_dict=True without changing source files.",
                "checkpoint_binding": {"renamed_parameters": sum(a != b for a, b in self._checkpoint_name_map.items() if a not in self._derived_buffers),
                                       "validated_derived_buffers": sorted(self._derived_buffers),
                                       "rule": "Exact names, verified native aliases or disjoint expert projections. Legacy GPT-2 causal masks must match the architecture exactly."}}

    @property
    def revision(self):
        return self.workspace.summary()["revision"]

    def compatibility(self):
        """Inspect local metadata without loading a model or reading weight values."""
        from .compatibility import inspect_compatibility
        return inspect_compatibility(self, max_tokens=MAX_TOKENS)

    def info(self):
        report = self.compatibility()
        result = {key: report[key] for key in ("available", "backend", "model_type", "parameters", "capabilities",
                                               "revision", "compute_dtype", "execution_precision", "demo", "status")}
        result.update(score_name=SCORE_NAME, compatibility=report,
                      limitations=[item["message"] for item in report["warnings"]])
        if report["blockers"]:
            result["reason"] = report["blockers"][0]["message"]
        return result

    def verify(self, cancel_check=None):
        """Check exact weight binding and one finite forward, without changing edits.

        This check establishes bounded execution only, not model quality or the
        compatibility of every optional analysis, prompt or hardware kernel.
        """
        torch = _torch()
        python_state, numpy_state = random.getstate(), np.random.get_state()
        cuda_devices = list(range(torch.cuda.device_count())) if torch.cuda.is_initialized() else []
        try:
            with torch.random.fork_rng(devices=cuda_devices):
                return self._verify_execution(cancel_check)
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)

    def _assert_probe_hooks_absent(self):
        from torch.nn.modules import module as global_hooks
        if global_hooks._global_forward_hooks or global_hooks._global_forward_pre_hooks:
            raise ValueError("Execution check requires no global forward hooks")
        if self.model is not None and any(module._forward_hooks or module._forward_pre_hooks
                                          for module in self.model.modules()):
            raise ValueError("Execution check requires no existing model forward hooks")

    def _verify_execution(self, cancel_check):
        self._cancel(cancel_check)
        self._execution_check = None
        self._assert_probe_hooks_absent()
        self._ensure_model(cancel_check=cancel_check)
        self._cancel(cancel_check)
        self._assert_probe_hooks_absent()
        if any(module.training for module in self.model.modules()):
            raise ValueError("Execution check requires evaluation mode on every module")
        torch = _torch()
        if self._backend == "torch-demo":
            token, vocabulary_size = 1, len(self._config["vocabulary"])
        else:
            vocabulary_size = self.model.get_input_embeddings().num_embeddings
            candidates = (self.tokenizer.bos_token_id, self.tokenizer.eos_token_id, 0)
            token = next(value for value in candidates if type(value) is int and 0 <= value < vocabulary_size)
        self._execution_check = None
        with torch.no_grad():
            logits = self._logits(torch.tensor([[token]], dtype=torch.long, device=self._device))
            if logits.ndim != 3 or tuple(logits.shape[:2]) != (1, 1) or logits.shape[-1] < 1:
                raise ValueError("Execution check expected a [1, 1, vocabulary] causal logits tensor")
            if not torch.isfinite(logits).all():
                raise ValueError("Execution check produced non-finite logits; inspect the active edits")
            self._cancel(cancel_check)
            self._execution_check = {"status": "passed", "revision": self.revision, "checked_revision": self.revision, "input_tokens": 1,
                                     "input_token_id": token, "output_vocabulary": int(logits.shape[-1]),
                                     "compute_dtype": str(logits.dtype).removeprefix("torch."),
                                     "device": str(logits.device), "finite_logits": True,
                                     "scope": "Exact checkpoint parameter binding and one token forward only; no model-quality or general analysis guarantee."}
        return self.compatibility()

    def _ensure_model(self, cancel_check=None):
        """Load/synchronize atomically with respect to the runtime's usability.

        An incomplete copy or failed device transfer must not leave a partly
        initialized model that a later request mistakes for a valid revision.
        The workspace itself is never mutated here.
        """
        torch = _torch()
        try:
            return self._ensure_model_impl(cancel_check=cancel_check)
        except Exception as exc:
            self._execution_check = None
            self._last_load_error = str(exc)[:2000]
            self.model, self.tokenizer, self._params = None, None, {}
            self._loaded_revision, self._backend = None, None
            self._checkpoint_name_map, self._derived_buffers = {}, set()
            self._native_aliases = {}
            if isinstance(exc, (MemoryError, torch.OutOfMemoryError)):
                raise ValueError("Model loading ran out of memory; the executable runtime was discarded and workspace edits were retained. Use a smaller model or a larger memory budget.") from exc
            raise

    def _ensure_model_impl(self, cancel_check=None):
        self._check_provenance()
        torch = _torch()
        if self.model is None:
            info = self.info()
            if not info["available"]:
                raise ValueError(info.get("reason", "Runtime unavailable"))
            self._backend = info["backend"]
            device = self._requested_device()
            self._preflight_resources()
            execution_dtype = getattr(torch, self._execution_dtype_name)
            if self._backend == "torch-demo":
                self._config = json.loads((self.directory / "nwl_model.json").read_text(encoding="utf-8"))
                self.model = _tiny_model(self._config).to(device=device, dtype=execution_dtype)
            else:
                from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerFast
                from .compatibility import read_config
                from .native_bindings import bind_native

                _assets, declared = _declared_tokenizer_assets(self.directory)
                tokenizer_files = {key: str(self.directory / name) for key, name in declared.items()}
                # v5 AutoTokenizer can override an explicitly generic backend with
                # family-specific preprocessing, even for a complete tokenizer.json.
                token_config = self.directory / "tokenizer_config.json"
                declared_class = read_config(token_config).get("tokenizer_class") if token_config.is_file() else None
                serialized = "tokenizer_file" in declared or (self.directory / "tokenizer.json").is_file()
                if serialized and declared_class in ("PreTrainedTokenizerFast", "TokenizersBackend"):
                    self.tokenizer = PreTrainedTokenizerFast.from_pretrained(
                        str(self.directory), local_files_only=True, **tokenizer_files
                    )
                else:
                    self.tokenizer = AutoTokenizer.from_pretrained(
                        str(self.directory), local_files_only=True, trust_remote_code=False, **tokenizer_files
                    )
                self._check_provenance()
                adapter_path = self.directory / "adapter_config.json"
                if adapter_path.exists() or adapter_path.is_symlink():
                    raise ValueError("Automatic adapter and base-model resolution are disabled.")
                if info["model_type"] == "open-llama":
                    from .open_llama import load_open_llama as load_model
                else:
                    load_model = AutoModelForCausalLM.from_pretrained
                model, loading = load_model(
                    self.directory, local_files_only=True, trust_remote_code=False,
                    use_safetensors=True, weights_only=True, use_kernels=False,
                    dtype=execution_dtype, output_loading_info=True, return_dict=True,
                )
                if loading.get("missing_keys") or loading.get("mismatched_keys") or loading.get("error_msgs"):
                    raise ValueError("Local checkpoint is incomplete or incompatible with its model architecture; randomly initialized replacements are not allowed")
                self.model = model.to(device)
                self._native_aliases = bind_native(self.model, self._tensor_meta)
                if getattr(self.model.config, "is_encoder_decoder", False):
                    self.model = None
                    raise ValueError("This runtime supports causal language models, not encoder-decoder checkpoints")
            self.model.eval()
            self._params = dict(self.model.named_parameters(remove_duplicate=False))
            self._device = next(self.model.parameters()).device
        if self._loaded_revision != self.revision:
            if self._backend == "torch-demo" and set(self.model.state_dict()) != set(self._tensor_meta):
                raise ValueError("Demo checkpoint tensors do not match the declared architecture")
            state = self._checkpoint_state()
            parameters = dict(self.model.named_parameters(remove_duplicate=False))
            self._params = dict(parameters)
            self._params.update({source: parameters[target] for source, target in self._checkpoint_name_map.items()
                                 if target in parameters})
            for name, meta in self._tensor_meta.items():
                if name in self._derived_buffers and name not in state:
                    continue
                if tuple(meta["shape"]) != tuple(state[name].shape):
                    raise ValueError(f"Model shape mismatch for {name}")
                if meta["dtype"] not in FLOAT_DTYPES and name in self._params and self._params[name].is_floating_point():
                    raise ValueError(f"{name} stores integer or packed data for a floating-point parameter. "
                                     "Open a standalone unquantized checkpoint.")
                if (self._execution_precision == "native" and meta["dtype"] in FLOAT_DTYPES
                        and state[name].dtype != getattr(torch, self._execution_dtype_name)):
                    raise ValueError(
                        f"The installed architecture loaded {name} in {state[name].dtype} instead of "
                        f"{self._execution_dtype_name}. Restart with NWL_EXECUTION_DTYPE=reference."
                    )
            # Every executable parameter must be sourced from this workspace,
            # not from a neighboring checkpoint that HF happened to load.
            # Tied aliases may legitimately be deduplicated by SafeTensors.
            bindings = {name: self._storage_key(value) for name, value in state.items()}
            covered = set(bindings.values())
            uncovered = [name for name, parameter in self._params.items() if self._storage_key(parameter) not in covered]
            if uncovered:
                raise ValueError(f"Workspace does not cover all executable model parameters: {', '.join(uncovered[:5])}. Open the complete checkpoint directory.")
            sync_revision = self.revision
            with torch.no_grad():
                if not self._sync_changes(state, bindings, cancel_check):
                    aliases = {}
                    for name in self._tensor_meta:
                        if name not in state and name in self._derived_buffers:
                            self._validate_mask(name, sync_revision, cancel_check)
                            continue
                        target = state[name]
                        ptr = (target.untyped_storage().data_ptr(), target.storage_offset(), tuple(target.shape))
                        previous_alias = aliases.get(ptr)
                        self._sync_checkpoint_tensor(name, target, sync_revision, previous_alias, cancel_check)
                        aliases[ptr] = name
            self._cancel(cancel_check)
            self._check_provenance()
            if self.revision != sync_revision:
                raise ValueError("Workspace revision changed during executable model synchronization")
            self._sync_bindings = bindings
            self._sync_versions = self._versions(state, bindings)
            self._loaded_revision = sync_revision
            self._execution_check = None
            self._last_load_error = None
        return self.model

    @staticmethod
    def _storage_key(tensor):
        return (tensor.untyped_storage().data_ptr(), tensor.storage_offset(), tuple(tensor.shape),
                tuple(tensor.stride()), tensor.dtype, tensor.device)

    @staticmethod
    def _versions(state, bindings):
        try:
            return {bindings[name]: tensor._version for name, tensor in state.items()}
        except (AttributeError, RuntimeError):
            # Inference tensors have no mutation counter. Never guess.
            return {}

    def _sync_changes(self, state, bindings, cancel_check):
        """Apply one small revision only to a previously verified, unmodified model."""
        if not self._sync_versions or bindings != self._sync_bindings:
            return False
        changes = self.workspace._changes_since(self._loaded_revision, MAX_SPARSE_SYNC_CELLS)
        if not changes or self._versions(state, bindings) != self._sync_versions:
            return False
        # Multiple source tensors backed by one allocation (including tied
        # weights and packed expert views) need the full alias checks.
        counts = Counter(key[0] for key in bindings.values())
        if any(name not in self._params or name in self._derived_buffers or
               counts[bindings[name][0]] != 1 or not state[name].is_contiguous()
               or not state[name].is_floating_point() for name in changes):
            return False
        torch = _torch()
        for name, edits in changes.items():
            self._cancel(cancel_check)
            target = state[name]
            positions, values = zip(*edits)
            indices = torch.tensor(positions, dtype=torch.long, device=target.device)
            target.view(-1).index_copy_(0, indices, torch.tensor(values, dtype=target.dtype, device=target.device))
        return True

    @staticmethod
    def _flat_indices(parameter, start, count):
        """Bounded logical indices for a strided tensor; never flatten-copy it."""
        torch = _torch()
        remaining = torch.arange(start, start + count, dtype=torch.long, device=parameter.device)
        indices = []
        for dimension in reversed(parameter.shape):
            indices.append(remaining.remainder(dimension))
            remaining = torch.div(remaining, dimension, rounding_mode="floor")
        return tuple(reversed(indices))

    def _validate_mask(self, name, revision, cancel_check):
        width = self.model.config.max_position_embeddings
        for start, values in self.workspace.iter_tensor_chunks(name, chunk_elements=MAX_SYNC_CHUNK_ELEMENTS):
            self._cancel(cancel_check)
            if self.revision != revision:
                raise ValueError("Workspace revision changed during executable model synchronization")
            positions = np.arange(start, start + len(values))
            if not np.array_equal(values, positions % width <= positions // width):
                raise ValueError(f"Legacy GPT-2 causal mask {name} differs from the architecture; edited derived buffers cannot be executed")

    def _sync_checkpoint_tensor(self, name, target, revision, previous_alias, cancel_check):
        """Copy one source tensor using bounded, dtype-preserving transfers."""
        torch = _torch()
        contiguous = target.is_contiguous()
        flat = target.view(-1) if contiguous else None
        compare_as = None
        if (self._execution_precision == "native" and contiguous and target.device.type == "cpu"
                and target.dtype in {torch.float16, torch.bfloat16}):
            compare_as = torch.int16
        for start, values in self.workspace.iter_tensor_chunks(name, chunk_elements=MAX_SYNC_CHUNK_ELEMENTS):
            self._cancel(cancel_check)
            if self.revision != revision:
                raise ValueError("Workspace revision changed during executable model synchronization")
            # SafeTensors byte order is fixed; Torch expects native-endian
            # NumPy arrays. Any endian conversion remains confined to a chunk.
            values = values.astype(values.dtype.newbyteorder("="), copy=False)
            source = torch.as_tensor(values, device=target.device)
            key = slice(start, start + len(values)) if contiguous else self._flat_indices(target, start, len(values))
            current = flat[key] if contiguous else target[key]
            if name in self._derived_buffers:
                width = target.shape[-1]
                positions = torch.arange(start, start + len(values), dtype=torch.long, device=target.device)
                expected = positions.remainder(width) <= torch.div(positions, width, rounding_mode="floor").remainder(width)
                if not torch.equal(current, expected) or not torch.equal(source, expected.to(source.dtype)):
                    raise ValueError(f"Legacy GPT-2 causal mask {name} differs from the architecture; edited derived buffers cannot be executed")
                del source, current, key, values, positions, expected
                continue
            source = source.to(target.dtype)
            if previous_alias is not None:
                if not torch.equal(source, current):
                    raise ValueError(f"Tied checkpoint tensors disagree: {previous_alias} and {name}. Update both consistently before running experiments.")
            elif contiguous:
                # Keep unchanged native CPU pages file-backed when the loader
                # used a private SafeTensors mapping. Compare storage bits so
                # the synchronization also respects signed zeros.
                if compare_as is None or not torch.equal(source.contiguous().view(compare_as), current.view(compare_as)):
                    current.copy_(source)
            else:
                target[key] = source
            # Do not retain previous transfer/index arrays while constructing
            # the next chunk's bounded staging buffers.
            del source, current, key, values

    def _checkpoint_state(self):
        """Map stored names to executable tensors without rewriting source bytes.

        All learned parameters still require exact workspace storage coverage.
        Only the explicitly recognized GPT-2 causal-mask compatibility buffer
        may be absent from state_dict. Its actual values are checked on sync.
        Trusted native text-only prefix aliases must map to one distinct tensor.
        """
        state = self.model.state_dict()
        buffers = dict(self.model.named_buffers(remove_duplicate=False))
        prefix = getattr(self.model, "base_model_prefix", "") if self._backend == "transformers" else ""
        names, derived, result = {}, set(), {}
        assigned = set()
        cls = type(self.model)
        rename = _CHECKPOINT_PREFIX_ALIASES.get((cls.__module__, cls.__name__))
        gpt2 = (cls.__module__, cls.__name__) == ("transformers.models.gpt2.modeling_gpt2", "GPT2LMHeadModel")
        for source in self._tensor_meta:
            candidates = [self._native_aliases.get(source, source)]
            if prefix and not source.startswith(prefix + "."):
                candidates.append(prefix + "." + source)
            if rename and source.startswith(rename[0] + "."):
                # Upstream also changes nested names such as per_layer_model_projection.
                candidates.append(source.replace(*rename))
            matches = [name for name in candidates if name in state or (
                gpt2 and re.fullmatch(r"transformer\.h\.\d+\.attn\.bias", name)
                and name in buffers and buffers[name].dtype == _torch().bool
                and buffers[name].ndim == 4 and tuple(buffers[name].shape[:2]) == (1, 1)
                and buffers[name].shape[-1] == buffers[name].shape[-2])]
            if gpt2 and not matches:
                # Transformers 5 computes its causal mask on demand. Check the
                # legacy buffer directly in chunks without allocating a square
                # tensor or registering a fictitious parameter on the model.
                match = re.fullmatch(r"(?:transformer\.)?h\.(0|[1-9]\d*)\.attn\.bias", source)
                size = self.model.config.max_position_embeddings
                if (match and int(match[1]) < len(self.model.transformer.h)
                        and self._tensor_meta[source]["shape"] == [1, 1, size, size]):
                    target = f"transformer.h.{match[1]}.attn.bias"
                    if target in assigned:
                        raise ValueError(f"Multiple checkpoint tensors map to the executable tensor {target}")
                    assigned.add(target)
                    derived.add(source)
                    names[source] = target
                    continue
            if not matches:
                raise ValueError(f"Checkpoint contains tensors not present in the executable model: {source}")
            if len(matches) != 1:
                raise ValueError(f"Ambiguous checkpoint name mapping for {source}")
            target = matches[0]
            if target in assigned:
                raise ValueError(f"Multiple checkpoint tensors map to the executable tensor {target}")
            assigned.add(target)
            names[source] = target
            if target in state:
                result[source] = state[target]
            else:
                derived.add(source)
                result[source] = buffers[target]
        self._checkpoint_name_map, self._derived_buffers = names, derived
        return result

    @staticmethod
    def _requested_device():
        requested = os.getenv("NWL_DEVICE", "auto")
        if requested not in {"auto", "cpu", "cuda", "mps"}:
            parts = requested.split(":")
            if len(parts) != 2 or parts[0] != "cuda" or not parts[1].isdigit():
                raise ValueError("NWL_DEVICE must be auto, cpu, cuda, cuda:N, or mps")
        if requested == "auto":
            return "cuda" if importlib.util.find_spec("torch") and _torch().cuda.is_available() else "cpu"
        return requested

    def resource_estimate(self, tensor=None, analysis="inference", selected_parameters=1):
        """Inspect known storage and buffer costs without loading the model.

        These are partial planning quantities, never a prediction of peak
        memory. Guarded editing reserves projection capacity for at most 64
        validation rows; architecture-dependent activations remain unknown.
        """
        self._check_provenance()
        if self._execution_dtype_error:
            raise ValueError(self._execution_dtype_error)
        summary = self.workspace.summary()
        if analysis not in {"inference", "gradient", "directional", "guarded"}:
            raise ValueError("analysis must be inference, gradient, directional, or guarded")
        if tensor is not None and tensor not in self._tensor_meta:
            raise ValueError("Unknown tensor")
        if analysis != "inference" and tensor is None:
            raise ValueError("Select a tensor for an analysis memory estimate")
        if type(selected_parameters) is not int or not 1 <= selected_parameters <= MAX_DIRECTION_COORDINATES:
            raise ValueError(f"selected_parameters must be between 1 and {MAX_DIRECTION_COORDINATES}")
        itemsize = EXECUTION_DTYPE_BYTES[self._execution_dtype_name]
        # Integer/bool buffers retain their stored dtype; float parameters use
        # the runtime's declared storage or reference precision.
        sizes = {name: int(meta["count"]) * itemsize if meta["dtype"] in FLOAT_DTYPES else int(meta["bytes"])
                 for name, meta in self._tensor_meta.items()}
        model_bytes = sum(sizes.values())
        selected_bytes = sizes.get(tensor, 0)
        selected_count = min(selected_parameters, self._tensor_meta[tensor]["count"]) if tensor else 0
        if analysis == "directional":
            buffers = selected_count * (3 * itemsize + 24)
        elif analysis in {"gradient", "guarded"}:
            buffers = 2 * selected_bytes + selected_count * 8
            if analysis == "guarded":
                # Maximum validation rows, selected SVD factors, and copies.
                buffers += MAX_EXAMPLES * selected_count * 8 * 3
        else:
            buffers = 0
        budget_text = os.getenv("NWL_MEMORY_BUDGET_MB")
        budget = None
        if budget_text is not None:
            try:
                budget_mb = float(budget_text)
            except ValueError as exc:
                raise ValueError("NWL_MEMORY_BUDGET_MB must be a finite positive number") from exc
            if not math.isfinite(budget_mb) or budget_mb <= 0 or budget_mb > 1e12:
                raise ValueError("NWL_MEMORY_BUDGET_MB must be a finite positive number no greater than 1e12")
            budget = int(budget_mb * 1024 * 1024)
        device = str(self._device) if self.model is not None else self._requested_device()
        cuda = None
        if device.startswith("cuda"):
            torch = _torch()
            if torch.cuda.is_available():
                try:
                    free, total = torch.cuda.mem_get_info(torch.device(device))
                    cuda = {"available": True, "free_bytes": int(free), "total_bytes": int(total),
                            "allocated_bytes": int(torch.cuda.memory_allocated(torch.device(device))),
                            "reserved_bytes": int(torch.cuda.memory_reserved(torch.device(device)))}
                except (RuntimeError, AssertionError, ValueError) as exc:
                    cuda = {"available": False, "reason": str(exc)}
            else:
                cuda = {"available": False, "reason": "CUDA is unavailable in this PyTorch installation or device environment."}
        sync_buffers = max((min(MAX_SYNC_CHUNK_ELEMENTS, int(meta["count"])) *
                            (2 * max(4, int(meta.get("bytes", int(meta["count"]) * itemsize)) // max(1, int(meta["count"])))
                             + 3 * itemsize + 8 * (len(meta["shape"]) + 4) + 4)
                            for meta in self._tensor_meta.values()), default=0)
        # Sorting an existing sparse overlay creates a bounded temporary index.
        sync_buffers += int(summary["edits"]) * 80
        required = model_bytes + buffers + sync_buffers
        return {"revision": self.revision, "analysis": analysis, "tensor": tensor,
                "checkpoint_bytes": summary["bytes"], "checkpoint_parameters": summary["parameters"],
                "compute_dtype": self._execution_dtype_name, "device": device, "model_loaded": self.model is not None,
                "execution_precision": self._execution_precision,
                "estimated_parameter_bytes": model_bytes, "largest_tensor_runtime_bytes": max(sizes.values(), default=0),
                "estimated_analysis_buffer_bytes": buffers, "estimated_sync_buffer_bytes": sync_buffers,
                "sync_chunk_elements": MAX_SYNC_CHUNK_ELEMENTS, "estimated_known_bytes": required,
                "selected_parameters": selected_count, "budget_bytes": budget,
                "within_configured_budget": budget is None or required <= budget, "cuda": cuda,
                "estimate_scope": "Checkpoint-backed parameters/buffers, bounded synchronization staging including strided indices, and partial analysis planning buffers; sparse-overlay sorting uses an approximate Python-object allowance. Guarded editing reserves up to 64 validation rows and tied tensors may be counted more than once. Neither a peak estimate nor a strict lower/upper bound.",
                "excluded": ["forward activations and attention workspaces", "autograd saved tensors", "loading/conversion temporaries", "allocator fragmentation and framework overhead", "architecture buffers absent from the checkpoint"],
                "limits": {"runtime_parameters": self._runtime_parameter_limit(),
                           "gradient_tensor_elements": MAX_ANALYSIS_PARAMETERS, "direction_coordinates": MAX_DIRECTION_COORDINATES}}

    def _preflight_resources(self, tensor=None, analysis="inference", selected_parameters=1):
        estimate = self.resource_estimate(tensor, analysis, selected_parameters)
        if not estimate["within_configured_budget"]:
            raise ValueError(f"Model/analysis planning buffers total {estimate['estimated_known_bytes']:,} bytes, exceeding NWL_MEMORY_BUDGET_MB. Activations require additional memory.")
        cuda = estimate["cuda"]
        if cuda is not None:
            if not cuda["available"]:
                raise ValueError(cuda["reason"])
            # Cached but unallocated blocks can be reused by this process.
            reusable = max(0, cuda["reserved_bytes"] - cuda["allocated_bytes"])
            extra = estimate["estimated_analysis_buffer_bytes"]
            if self.model is None or self._loaded_revision != self.revision:
                extra += estimate["estimated_sync_buffer_bytes"]
            if self.model is None:
                extra += estimate["estimated_parameter_bytes"]
            if extra > cuda["free_bytes"] + reusable:
                raise ValueError("Known model/analysis buffers exceed currently available CUDA memory; use a smaller model or analysis. This check excludes activation memory.")
        return estimate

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

    @staticmethod
    def _runtime_parameter_limit():
        from .compatibility import runtime_parameter_limit
        return runtime_parameter_limit()

    def _context_limit(self):
        from .compatibility import model_context_limit
        config = getattr(self.model, "config", None)
        values = config.to_dict() if config is not None and hasattr(config, "to_dict") else {}
        limit = model_context_limit(values)
        return min(MAX_TOKENS, limit) if limit else MAX_TOKENS

    def _logits(self, ids):
        if self._backend == "torch-demo":
            return self.model(ids)
        return self.model(input_ids=ids, use_cache=False, return_dict=True,
                          output_attentions=False, output_hidden_states=False).logits

    def _eos_ids(self):
        """Honor a model's declared generation terminators, including lists."""
        if self._backend == "torch-demo":
            return {3}
        for owner in (getattr(self.model, "generation_config", None), getattr(self.model, "config", None), self.tokenizer):
            value = getattr(owner, "eos_token_id", None)
            if type(value) is int:
                return {value}
            if isinstance(value, (list, tuple)) and value and all(type(item) is int for item in value):
                return set(value)
        return set()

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
            raise _NonFiniteScoreError("Model produced a non-finite score; inspect the active edits")
        return score, len(target_ids)

    def _executable_parameter(self, tensor, gradient_limit=True):
        if tensor not in self._tensor_meta:
            raise ValueError(f"{tensor} is not a stored checkpoint tensor; use the source name shown in the tensor browser")
        self._ensure_model()
        if tensor not in self._params:
            raise ValueError(f"{tensor} is not an executable model parameter")
        param = self._params[tensor]
        stored_aliases = [name for name, value in self._params.items() if value is param and name in self._tensor_meta]
        if len(stored_aliases) > 1:
            raise ValueError(f"Parameter is tied to multiple separately stored tensors ({', '.join(stored_aliases)}). Export a checkpoint with deduplicated tied tensors before parameter interventions.")
        if not param.is_floating_point():
            raise ValueError("Only floating-point parameters support gradients")
        if gradient_limit and param.numel() > MAX_ANALYSIS_PARAMETERS:
            raise ValueError(f"Selected tensor exceeds the {MAX_ANALYSIS_PARAMETERS:,}-parameter analysis limit")
        return param

    def _parameter(self, tensor):
        if tensor in self._tensor_meta:
            self._preflight_resources(tensor, "gradient")
        return self._executable_parameter(tensor)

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

    @contextmanager
    def _temporary_sparse(self, parameter, indices, values):
        """Restore only selected values; never allocate a full parameter clone."""
        torch = _torch()
        if not indices or len(indices) != len(values) or len(indices) > MAX_DIRECTION_COORDINATES:
            raise ValueError("A sparse intervention needs matching, bounded nonempty indices and values")
        if len(set(indices)) != len(indices):
            raise ValueError("Sparse intervention coordinates must be unique")
        for index in indices:
            self._indices(parameter, list(index))
        if any(not math.isfinite(float(v)) for v in values):
            raise ValueError("Sparse intervention values must be finite")
        # Advanced indexing reads a compact copy and writes directly into the
        # original tensor, including non-contiguous executable parameters.
        key = tuple(torch.tensor([index[axis] for index in indices], dtype=torch.long, device=parameter.device)
                    for axis in range(parameter.ndim))
        saved = parameter[key].detach().clone()
        replacement = torch.tensor(values, dtype=parameter.dtype, device=parameter.device)
        if parameter.ndim == 0:
            replacement = replacement.reshape(())
        try:
            with torch.no_grad():
                parameter[key] = replacement
            yield
        finally:
            with torch.no_grad():
                parameter[key] = saved
                # A successful temporary write and restore advance the shared
                # version twice. Any other mutation still forces a full read.
                storage = self._storage_key(parameter)
                version = self._sync_versions.get(storage)
                if version is not None and parameter._version == version + 2:
                    self._sync_versions[storage] = version + 2

    @staticmethod
    def _cancel(cancel_check):
        if cancel_check is not None:
            cancel_check()

    def _gradient(self, examples, parameter, cancel_check=None):
        torch = _torch()
        total = torch.zeros_like(parameter)
        flags = [(candidate, candidate.requires_grad) for candidate in self.model.parameters()]
        try:
            for candidate, _original in flags:
                candidate.requires_grad_(candidate is parameter)
            for example in examples:
                self._cancel(cancel_check)
                score, _ = self._score(example["prompt"], example["target"])
                if not score.requires_grad:
                    # An unused expert/branch can have no graph when all other
                    # parameters are frozen. Its selected gradient is zero.
                    continue
                grad, = torch.autograd.grad(score, parameter, allow_unused=True)
                if grad is not None:
                    total.add_(grad.detach() / len(examples))
        finally:
            for candidate, original in flags:
                candidate.requires_grad_(original)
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
        eos = self._eos_ids()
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
                if token in eos:
                    break
        completion = self._decode(generated)
        return {"text": prompt + completion, "completion": completion, "token_scores": scores, "backend": self._backend,
                "revision": self.revision, "decoding": "greedy", "generated_tokens": len(generated)}

    def evaluate(self, examples, cancel_check=None):
        self._ensure_model()
        examples = self._validate_examples(examples)
        torch = _torch()
        measured = []
        groups = {}
        with torch.no_grad():
            for example in examples:
                self._cancel(cancel_check)
                score, count = self._score(example["prompt"], example["target"])
                value = float(score)
                if not math.isfinite(value):
                    raise _NonFiniteScoreError("Model produced a non-finite score; inspect the active edits")
                measured.append({**example, "score": value, "target_tokens": count})
                groups.setdefault(example["group"], []).append(value)
        return {"score_name": SCORE_NAME, "mean_score": _finite_mean(x["score"] for x in measured),
                "groups": {k: {"mean_score": _finite_mean(v), "examples": len(v)} for k, v in groups.items()},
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
        gradient = self._gradient(examples, parameter).cpu()
        if gradient.dtype == _torch().bfloat16:
            gradient = gradient.float()
        gradient = gradient.numpy()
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
        # MPS has no float64: transfer only the bounded selection for CPU SVD.
        target_gradient = g[chosen].detach().cpu().double()
        rows = [self._gradient([example], parameter).reshape(-1)[chosen].detach().cpu().double() for example in preserve]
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

    @staticmethod
    def _comparison(before, after):
        def difference(first, second):
            delta = second - first
            if not all(math.isfinite(value) for value in (first, second, delta)):
                raise _NonFiniteScoreError("Score comparison contains a non-finite value or difference")
            return delta

        mean_change = difference(before["mean_score"], after["mean_score"])
        changes = [{"prompt": x["prompt"], "target": x["target"], "group": x["group"],
                    "before": x["score"], "after": y["score"], "change": difference(x["score"], y["score"])}
                   for x, y in zip(before["examples"], after["examples"])]
        groups = {name: {"before": item["mean_score"], "after": after["groups"][name]["mean_score"],
                         "change": difference(item["mean_score"], after["groups"][name]["mean_score"]),
                         "examples": item["examples"]}
                  for name, item in before["groups"].items()}
        return {"before": before["mean_score"], "after": after["mean_score"],
                "change": mean_change, "examples": changes, "groups": groups,
                "worst_example_change": min(item["change"] for item in changes),
                "worst_group_change": min(item["change"] for item in groups.values()),
                "max_absolute_example_change": max(abs(item["change"]) for item in changes)}

    def directional_sensitivity(self, examples, tensor, coordinates, step_size=0.01,
                                probe_size=0.005, cancel_check=None):
        """Sparse forward-only probes, without a full-tensor gradient or clone.

        A nonuniform three-point stencil accounts for dtype-rounded positive
        and negative step sizes. Derivatives are withheld when rounding makes
        the actual perturbations leave the requested one-dimensional line.
        """
        examples = self._validate_examples(examples)
        if not isinstance(coordinates, list) or not 1 <= len(coordinates) <= MAX_DIRECTION_COORDINATES:
            raise ValueError(f"Provide between 1 and {MAX_DIRECTION_COORDINATES} direction coordinates")
        for name, value in (("step_size", step_size), ("probe_size", probe_size)):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
        if not 0 < abs(step_size) <= 1 or not 0 < probe_size <= 1:
            raise ValueError("Use 0 < abs(step_size) <= 1 and 0 < probe_size <= 1")
        self._cancel(cancel_check)
        resource = self._preflight_resources(tensor, "directional", len(coordinates))
        parameter = self._executable_parameter(tensor, gradient_limit=False)
        indices, weights = [], []
        for item in coordinates:
            if not isinstance(item, dict) or set(item) != {"indices", "direction"}:
                raise ValueError("Each coordinate needs exactly indices and direction")
            indices.append(self._indices(parameter, item["indices"]))
            weight = item["direction"]
            if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not math.isfinite(weight):
                raise ValueError("Direction weights must be finite numbers")
            weights.append(float(weight))
        if len(set(indices)) != len(indices):
            raise ValueError("Direction coordinates must be unique")
        direction = np.asarray(weights, dtype=np.float64)
        # Scaling first avoids overflow from squaring finite, very large input.
        scale = float(np.max(np.abs(direction)))
        if not scale:
            raise ValueError("The direction must contain a nonzero coordinate")
        direction /= scale
        direction /= np.linalg.norm(direction)
        original = [float(parameter[index].detach()) for index in indices]
        baseline = self.evaluate(examples, cancel_check=cancel_check)

        def probe(step):
            self._cancel(cancel_check)
            values = [self._quantized(tensor, old + step * weight) for old, weight in zip(original, direction)]
            actual_delta = np.asarray(values, dtype=np.float64) - original
            projected = float(np.dot(actual_delta, direction))
            norm = float(np.linalg.norm(actual_delta))
            residual = float(np.linalg.norm(actual_delta - projected * direction))
            with self._temporary_sparse(parameter, indices, values):
                measured = self.evaluate(examples, cancel_check=cancel_check)
            report = {"requested_step": float(step), "effective_projected_step": projected,
                      "effective_l2": norm, "off_direction_l2": residual,
                      "aligned": residual <= max(1e-12, norm * 1e-5),
                      "score": measured["mean_score"], "change": measured["mean_score"] - baseline["mean_score"],
                      "effective_deltas": actual_delta.tolist()}
            return report, measured

        positive, _ = probe(probe_size)
        negative, _ = probe(-probe_size)
        intervention, measured = probe(step_size)
        first, second, predicted, derivative, curvature = None, None, None, None, None
        reason = None
        a, b = -negative["effective_projected_step"], positive["effective_projected_step"]
        if a <= 0 or b <= 0:
            reason = "At least one probe rounded to zero or failed to bracket the baseline; increase probe_size."
        elif not all(item["aligned"] for item in (positive, negative, intervention)):
            reason = "Dtype rounding moved a probe or the tested edit off the requested line; scalar derivative prediction is withheld."
        else:
            derivative = (a / (a + b)) * (positive["change"] / b) - (b / (a + b)) * (negative["change"] / a)
            curvature = 2 * (positive["change"] / b + negative["change"] / a) / (a + b)
            t = intervention["effective_projected_step"]
            first = derivative * t
            second = first + 0.5 * curvature * t * t
            if all(math.isfinite(value) for value in (derivative, curvature, first, second)):
                predicted = second
            else:
                derivative, curvature, first, second = None, None, None, None
                reason = "Finite-difference arithmetic overflowed; use a larger probe size or rescale the direction."
        self._cancel(cancel_check)
        return {"tensor": tensor, "revision": self.revision, "score_name": SCORE_NAME,
                "coordinates": [{"indices": list(index), "unit_direction": float(weight)} for index, weight in zip(indices, direction)],
                "baseline_score": baseline["mean_score"], "edited_score": measured["mean_score"],
                "actual_change": intervention["change"], "predicted_change": predicted,
                "first_order_prediction": first, "second_order_prediction": second,
                "directional_derivative": derivative, "directional_curvature": curvature,
                "absolute_error": abs(predicted - intervention["change"]) if predicted is not None else None,
                "prediction_available": predicted is not None, "prediction_unavailable_reason": reason,
                "positive_probe": positive, "negative_probe": negative, "intervention": intervention,
                "comparison": self._comparison(baseline, measured), "resource_estimate": resource,
                "applied": False, "uses_backpropagation": False,
                "method": "Dtype-aware sparse central finite differences with unequal effective step sizes and an independently measured test step.",
                "interpretation": "Finite-step numerical estimates on the supplied examples, not exact derivatives or a global error bound. Curvature is more sensitive to numerical noise than the first derivative."}

    @staticmethod
    def _validate_edit_splits(targets, preserve, holdout):
        seen = {}
        for split, rows in (("target", targets), ("preserve", preserve), ("holdout", holdout)):
            for row in rows:
                normalized = " ".join(unicodedata.normalize("NFKC", row["prompt"]).casefold().split())
                if normalized in seen:
                    raise ValueError(f"Duplicate or overlapping prompt between {seen[normalized]} and {split}. Use disjoint edit, preservation, and holdout inputs.")
                seen[normalized] = split
        return {split: hashlib.sha256(json.dumps(rows, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
                for split, rows in (("target", targets), ("preserve", preserve), ("holdout", holdout))}

    def optimize_guarded(self, target_examples, preserve_examples, holdout_examples, tensor,
                         step_size=0.01, max_parameters=4096, max_preserve_drop=0.001,
                         max_holdout_drop=0.001, min_target_gain=0.0, max_backtracks=8,
                         cancel_check=None):
        """Propose an edit accepted by explicit, measured example-level gates.

        Holdout inputs do not select coordinates, gradients, or step sizes.
        Exactly one candidate can reach the holdout gate; failure rejects the
        proposal without a second search that would tune against the holdout.
        """
        targets = self._validate_examples(target_examples)
        preserve = self._validate_examples(preserve_examples)
        holdout = self._validate_examples(holdout_examples)
        fingerprints = self._validate_edit_splits(targets, preserve, holdout)
        for name, value in (("step_size", step_size), ("max_preserve_drop", max_preserve_drop),
                            ("max_holdout_drop", max_holdout_drop), ("min_target_gain", min_target_gain)):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
        if not 0 < step_size <= 1:
            raise ValueError("step_size must be greater than 0 and at most 1")
        if min(max_preserve_drop, max_holdout_drop, min_target_gain) < 0:
            raise ValueError("Score tolerances must be nonnegative")
        if type(max_parameters) is not int or not 1 <= max_parameters <= MAX_DIRECTION_COORDINATES:
            raise ValueError(f"max_parameters must be between 1 and {MAX_DIRECTION_COORDINATES}")
        if type(max_backtracks) is not int or not 0 <= max_backtracks <= 12:
            raise ValueError("max_backtracks must be between 0 and 12")
        self._cancel(cancel_check)
        resource = self._preflight_resources(tensor, "guarded", max_parameters)
        parameter = self._executable_parameter(tensor)
        flags = [(candidate, candidate.requires_grad) for candidate in self.model.parameters()]
        try:
            for candidate, _ in flags:
                candidate.requires_grad_(candidate is parameter)
            return self._optimize_guarded(targets, preserve, holdout, tensor, parameter,
                                          step_size, max_parameters, max_preserve_drop, max_holdout_drop,
                                          min_target_gain, max_backtracks, fingerprints, resource, cancel_check)
        finally:
            for candidate, original in flags:
                candidate.requires_grad_(original)

    def _optimize_guarded(self, targets, preserve, holdout, tensor, parameter, step_size, max_parameters,
                          max_preserve_drop, max_holdout_drop, min_target_gain, max_backtracks,
                          fingerprints, resource, cancel_check):
        torch = _torch()
        before_target = self.evaluate(targets, cancel_check=cancel_check)
        before_preserve = self.evaluate(preserve, cancel_check=cancel_check)
        # Validate complete baseline evidence before including it in any result.
        self._comparison(before_target, before_target)
        self._comparison(before_preserve, before_preserve)
        gradient = self._gradient(targets, parameter, cancel_check=cancel_check).reshape(-1)
        count = min(max_parameters, gradient.numel())
        if not count:
            raise ValueError("Selected tensor contains no parameters")
        chosen = torch.argsort(gradient.abs(), descending=True, stable=True)[:count]
        # Keep the model on its device; only selected coordinates need CPU float64.
        target_gradient = gradient[chosen].detach().cpu().double()
        rows = [self._gradient([example], parameter, cancel_check=cancel_check).reshape(-1)[chosen].detach().cpu().double()
                for example in preserve]
        constraints = torch.stack(rows)
        _u, singular, vh = torch.linalg.svd(constraints, full_matrices=False)
        threshold = float(singular.max()) * max(constraints.shape) * torch.finfo(torch.float64).eps if singular.numel() else 0.0
        active = singular > threshold
        basis = vh[active]
        direction = target_gradient - basis.T @ (basis @ target_gradient)
        norm, original_norm = float(torch.linalg.vector_norm(direction)), float(torch.linalg.vector_norm(target_gradient))
        finite_norms = math.isfinite(norm) and math.isfinite(original_norm)
        retained_fraction = (norm / original_norm if original_norm else 0.0) if finite_norms else None
        result = {"tensor": tensor, "revision": self.revision, "score_name": SCORE_NAME,
                  "applied": False, "accepted": False, "changes": [], "rejection_reason": None,
                  "target_before": before_target["mean_score"], "target_after": before_target["mean_score"], "target_change": 0.0,
                  "preserve_before": before_preserve["mean_score"], "preserve_after": before_preserve["mean_score"], "preserve_change": 0.0,
                  "target_report": None, "preserve_report": None, "holdout_report": None,
                  "holdout_evaluated": False, "line_search": [], "constraint_rank": int(active.sum()),
                  "proposed_parameters": 0, "step_l2": 0.0, "trust_radius": float(step_size),
                  "retained_gradient_fraction": retained_fraction,
                  "thresholds": {"max_preserve_drop": float(max_preserve_drop), "max_holdout_drop": float(max_holdout_drop),
                                 "min_target_gain": float(min_target_gain)},
                  "dataset_sha256": fingerprints, "resource_estimate": resource,
                  "holdout_policy": "One candidate is tested once after target/preserve line search. Holdout does not influence gradients or step selection; failure rejects without retry. Reusing this data across later attempts compromises independence.",
                  "method": "Per-example tangent projection, dtype-rounded trust-radius backtracking, and one-shot held-out acceptance gate.",
                  "interpretation": "Finite-data surrogate-score acceptance, not task accuracy, new intelligence, or preservation of every capability. This is an empirical gate, not a formal certificate."}
        if not finite_norms or norm <= max(1e-12, original_norm * 1e-8):
            result["rejection_reason"] = "No usable target-improving direction remains under the local preservation constraints."
            return result
        unit = (direction / norm).cpu().numpy()
        indices = [tuple(int(v) for v in np.unravel_index(index, tuple(parameter.shape))) for index in chosen.cpu().tolist()]
        original = np.asarray([float(parameter[index].detach()) for index in indices], dtype=np.float64)
        selected_values = None
        selected_changes = None
        for trial in range(max_backtracks + 1):
            self._cancel(cancel_check)
            radius = step_size * (0.5 ** trial)
            values = [self._quantized(tensor, float(old + radius * weight)) for old, weight in zip(original, unit)]
            actual_delta = np.asarray(values, dtype=np.float64) - original
            effective_norm = float(np.linalg.norm(actual_delta))
            trace = {"trial": trial, "requested_radius": radius, "effective_l2": effective_norm,
                     "target_change": None, "worst_preserve_example_change": None,
                     "worst_preserve_group_change": None, "accepted_for_holdout": False, "reason": None}
            result["line_search"].append(trace)
            if effective_norm == 0:
                trace["reason"] = "All changes rounded to zero in the checkpoint dtype."
                break
            if effective_norm > radius * (1 + 1e-5) + 1e-12:
                trace["reason"] = "Dtype rounding exceeded this trial's L2 trust radius."
                continue
            try:
                with self._temporary_sparse(parameter, indices, values):
                    after_target = self.evaluate(targets, cancel_check=cancel_check)
                    after_preserve = self.evaluate(preserve, cancel_check=cancel_check)
                target_report = self._comparison(before_target, after_target)
                preserve_report = self._comparison(before_preserve, after_preserve)
            except _NonFiniteScoreError:
                trace["reason"] = "Non-finite candidate score or score difference; trial rejected."
                continue
            trace.update(target_change=target_report["change"],
                         worst_preserve_example_change=preserve_report["worst_example_change"],
                         worst_preserve_group_change=preserve_report["worst_group_change"])
            if target_report["change"] <= min_target_gain:
                trace["reason"] = "Measured target gain did not exceed min_target_gain."
                continue
            if preserve_report["worst_example_change"] < -max_preserve_drop or preserve_report["worst_group_change"] < -max_preserve_drop:
                trace["reason"] = "At least one preservation example/group exceeded its allowed score drop."
                continue
            trace["accepted_for_holdout"] = True
            result.update(target_after=after_target["mean_score"], target_change=target_report["change"],
                          preserve_after=after_preserve["mean_score"], preserve_change=preserve_report["change"],
                          target_report=target_report, preserve_report=preserve_report, step_l2=effective_norm)
            selected_values = values
            selected_changes = [{"tensor": tensor, "indices": list(index), "old_value": float(old), "new_value": float(new)}
                                for index, old, new in zip(indices, original, values) if old != new]
            break
        if selected_values is None:
            result["rejection_reason"] = "No measured line-search candidate passed the target, preservation, and trust-radius gates."
            return result
        self._cancel(cancel_check)
        # Only now read holdout scores, after the candidate is fully chosen.
        result["holdout_evaluated"] = True
        try:
            before_holdout = self.evaluate(holdout, cancel_check=cancel_check)
            with self._temporary_sparse(parameter, indices, selected_values):
                after_holdout = self.evaluate(holdout, cancel_check=cancel_check)
            holdout_report = self._comparison(before_holdout, after_holdout)
        except _NonFiniteScoreError:
            result["rejection_reason"] = "The independent holdout gate rejected non-finite score evidence; no further step was tried."
            return result
        result["holdout_report"] = holdout_report
        if holdout_report["worst_example_change"] < -max_holdout_drop or holdout_report["worst_group_change"] < -max_holdout_drop:
            result["rejection_reason"] = "The independent holdout gate rejected the selected candidate; no further step was tried."
            return result
        self._cancel(cancel_check)
        result.update(accepted=True, changes=selected_changes, proposed_parameters=len(selected_changes))
        return result
