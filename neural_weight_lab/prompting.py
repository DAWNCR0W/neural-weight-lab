"""Explicit, frozen raw/chat inputs for generated-answer evaluation.

Formatting may initialize the local execution runtime, but never runs a model
forward or changes a weight. Callers serialize it with other model operations.
The returned rendered strings are the inputs to evaluate; do not render them a
second time while comparing source and edited weights.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import random

import numpy as np

from .evaluation import normalized_text, parse_dataset
from .runtime import _torch

MANIFEST_SCHEMA = "nwl-prompt-manifest-v1"
TOKEN_FINGERPRINT_SCHEME = "nwl-prompt-token-ids-v1"
MAX_TEMPLATE_BYTES = 1_048_576
MAX_MANIFEST_BYTES = 8 * 1024 * 1024


def _encoded(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")).encode("utf-8")


def _digest(value):
    return hashlib.sha256(_encoded(value)).hexdigest()


def _text_hash(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _token_hash(ids):
    return _digest({"scheme": TOKEN_FINGERPRINT_SCHEME, "input_ids": ids})


def parse_prompt_format(spec=None):
    """Validate a small explicit format contract without importing a model."""
    if spec is None:
        spec = {}
    if not isinstance(spec, dict):
        raise ValueError("Prompt format must be an object")
    unknown = set(spec) - {"mode", "system", "template_name", "enable_thinking"}
    if unknown:
        raise ValueError(f"Unknown prompt format fields: {', '.join(sorted(map(str, unknown)))}")
    mode = spec.get("mode", "raw")
    if not isinstance(mode, str) or mode not in {"raw", "chat"}:
        raise ValueError("Prompt format mode must be raw or chat")
    system = spec.get("system", "")
    if not isinstance(system, str) or len(system) > 2048:
        raise ValueError("Prompt format system must be a string of at most 2048 characters")
    name = spec.get("template_name")
    if name is not None and (not isinstance(name, str) or not 1 <= len(name) <= 128):
        raise ValueError("Prompt template_name must be null or a nonempty string of at most 128 characters")
    thinking = spec.get("enable_thinking")
    if thinking is not None and type(thinking) is not bool:
        raise ValueError("Prompt enable_thinking must be null or a boolean")
    if mode == "raw" and (system or name is not None or thinking is not None):
        raise ValueError("Raw prompt format cannot use system, template_name or enable_thinking; select chat explicitly")
    return {"mode": mode, "system": system, "template_name": name, "enable_thinking": thinking}


def _check(callback):
    if callback is not None:
        callback()


@contextmanager
def _preserve_rng():
    python_state, numpy_state = random.getstate(), np.random.get_state()
    try:
        torch = _torch()
        devices = list(range(torch.cuda.device_count())) if torch.cuda.is_initialized() else []
        with torch.random.fork_rng(devices=devices):
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


def _check_state(runtime, revision, check_cancel):
    _check(check_cancel)
    _assert_deterministic_tokenizer(runtime)
    runtime._check_provenance()
    runtime.workspace._ensure_unchanged()
    if runtime.revision != revision:
        raise ValueError("Workspace changed while preparing prompts; serialize model operations")


def _assert_deterministic_tokenizer(runtime):
    """Reject known native stochastic encoders without serializing a vocabulary.

    These bounded attribute checks cover fast BPE dropout and native slow
    SentencePiece sampling options. They are not a proof for arbitrary custom
    tokenizers, which the runtime does not load through remote code.
    """
    if runtime._backend != "transformers":
        return
    tokenizer = runtime.tokenizer
    backend = getattr(tokenizer, "backend_tokenizer", None)
    dropout = getattr(getattr(backend, "model", None), "dropout", None)
    if dropout is not None and dropout != 0:
        raise ValueError("Frozen evaluation requires deterministic tokenization; disable native BPE dropout in the local tokenizer and reopen the checkpoint")
    settings = [getattr(tokenizer, "sp_model_kwargs", None)]
    initial = getattr(tokenizer, "init_kwargs", None)
    if isinstance(initial, dict):
        settings.append(initial.get("sp_model_kwargs"))
    for options in settings:
        if options is not None and not isinstance(options, dict):
            raise ValueError("Cannot verify deterministic SentencePiece tokenization: sp_model_kwargs must be an object")
        if options and options.get("enable_sampling", False):
            raise ValueError("Frozen evaluation requires deterministic tokenization; disable SentencePiece enable_sampling and reopen the checkpoint")
    processor = getattr(tokenizer, "sp_model", None)
    if getattr(processor, "_enable_sampling", False):
        raise ValueError("Frozen evaluation requires deterministic tokenization; the active SentencePiece processor has sampling enabled")


def _template(runtime, spec):
    if spec["mode"] == "raw":
        return None, None, []
    if runtime._backend != "transformers":
        raise ValueError("Chat formatting requires a local native Transformers tokenizer; the character demo uses raw prompts")
    available = runtime.tokenizer.chat_template
    requested = spec["template_name"]
    resolved = None
    if isinstance(available, dict):
        resolved = requested if requested is not None else "default"
        if resolved not in available:
            names = ", ".join(sorted(str(name) for name in available))[:1024]
            raise ValueError(f"Select an existing local chat template_name; available names: {names or '(none)'}")
        template = available[resolved]
    else:
        if requested is not None:
            raise ValueError("This tokenizer has no named chat templates; leave template_name null")
        template = available
    if not isinstance(template, str) or not template.strip():
        raise ValueError("The local tokenizer has no nonempty chat template; use raw prompts or provide the model's tokenizer files")
    if len(template.encode("utf-8")) > MAX_TEMPLATE_BYTES:
        raise ValueError("The selected local chat template exceeds the 1 MiB formatting limit")
    # Use the same parser/extensions as native Transformers rendering. Inspecting
    # variable references prevents accepting an ignored thinking override merely
    # because its name appears in a comment or a string literal.
    try:
        from jinja2 import meta, nodes
        from transformers.utils.chat_template_utils import _compile_jinja_template
        compiled = _compile_jinja_template(template)
        syntax = compiled.environment.parse(template)
        variables = meta.find_undeclared_variables(syntax)
        names = {node.name for node in syntax.find_all(nodes.Name)}
        filters = {node.name for node in syntax.find_all(nodes.Filter)}
    except Exception as exc:
        raise ValueError("The local chat template could not be parsed by the installed native Transformers renderer") from exc
    if spec["enable_thinking"] is not None and "enable_thinking" not in variables:
        raise ValueError("The selected chat template does not reference enable_thinking; leave it null to preserve the native default")
    dynamic = sorted((names & {"strftime_now", "lipsum"}) | ({"random"} if "random" in filters else set()))
    return template, resolved, dynamic


def _ids(runtime, ids, *, allow_empty=False):
    if not isinstance(ids, list) or (not ids and not allow_empty) or any(type(value) is not int for value in ids):
        raise ValueError("Prompt tokenization must produce a flat list of integer token IDs")
    size = (len(runtime._config["vocabulary"]) if runtime._backend == "torch-demo"
            else runtime.model.get_input_embeddings().num_embeddings)
    if any(not 0 <= value < size for value in ids):
        raise ValueError("A prompt token is outside the executable model vocabulary; use matching checkpoint and tokenizer files")
    return ids


def _render_loaded(runtime, prompt, spec, template):
    if not isinstance(prompt, str) or len(prompt) > 8192:
        raise ValueError("Prompt must be a string of at most 8192 characters")
    original_ids = _ids(runtime, runtime._encode(prompt), allow_empty=True)
    original_input_ids = original_ids or _ids(runtime, [runtime._bos()])
    messages = None
    if spec["mode"] == "raw":
        rendered, ids = prompt, original_input_ids
    else:
        messages = ([{"role": "system", "content": spec["system"]}] if spec["system"] else [])
        messages.append({"role": "user", "content": prompt})
        options = {"chat_template": template, "add_generation_prompt": True}
        if spec["enable_thinking"] is not None:
            options["enable_thinking"] = spec["enable_thinking"]
        try:
            rendered = runtime.tokenizer.apply_chat_template(messages, tokenize=False, **options)
            native_ids = runtime.tokenizer.apply_chat_template(messages, tokenize=True, return_dict=False, **options)
        except Exception as exc:
            raise ValueError(f"The local chat template could not format these system/user messages: {str(exc)[:500]}") from exc
        if not isinstance(rendered, str) or not rendered or len(rendered) > 8192:
            raise ValueError("Rendered chat prompt must be nonempty and at most 8192 characters; shorten the inputs")
        ids = _ids(runtime, runtime._encode(rendered))
        native_ids = _ids(runtime, native_ids)
        if native_ids != ids:
            raise ValueError("Native chat token IDs differ from the frozen rendered prompt; the template may be nondeterministic or incompatible with raw encoding")
    if len(ids) > runtime._context_limit():
        raise ValueError("Rendered prompt exceeds the research token budget; shorten the prompt or system message")
    return {"original_prompt_sha256": _text_hash(prompt),
            "original_normalized_prompt_sha256": _text_hash(normalized_text(prompt)),
            "original_prompt_token_sha256": _token_hash(original_input_ids),
            "rendered_prompt": rendered, "rendered_prompt_sha256": _text_hash(rendered),
            "rendered_normalized_prompt_sha256": _text_hash(normalized_text(rendered)),
            "input_ids": ids, "input_tokens": len(ids), "prompt_token_sha256": _token_hash(ids),
            "messages_sha256": _digest(messages) if messages is not None else None,
            "bos_fallback": not original_ids if spec["mode"] == "raw" else False}


def _manifest(runtime, spec, template, resolved, dynamic, revision):
    warnings = []
    if dynamic:
        warnings.append("This template references dynamic helpers. Exact rendered prompts and token IDs are frozen for this run; invoking the template later may produce different inputs.")
    return {"schema": MANIFEST_SCHEMA, "prompt_format": spec,
            "template_sha256": _text_hash(template) if template is not None else None,
            "resolved_template_name": resolved, "dynamic_template_helpers": dynamic,
            "revision": revision, "runtime": runtime.provenance(),
            "prompt_fingerprint_scheme": TOKEN_FINGERPRINT_SCHEME,
            "tokenization": {"add_special_tokens": False, "add_generation_prompt": spec["mode"] == "chat",
                             "native_tokenization_parity": spec["mode"] == "chat",
                             "known_stochastic_settings": "Known native stochastic settings rejected; character demo is deterministic",
                             "prompt_target": "encoded_separately"},
            "rendered_prompts_frozen": True, "model_forward_calls": 0, "warnings": warnings,
            "scope": "Exact formatted input identity for this execution. Native formatting is not evidence of answer quality, correct training-time formatting, or unknown pretraining independence."}


def render_prompt(runtime, prompt, spec=None, *, check_cancel=None):
    """Explicitly prepare one prompt, retaining its actual native token IDs."""
    spec = parse_prompt_format(spec)
    if not isinstance(prompt, str) or len(prompt) > 8192:
        raise ValueError("Prompt must be a string of at most 8192 characters")
    with _preserve_rng():
        _check(check_cancel)
        revision = runtime.revision
        runtime._ensure_model(cancel_check=check_cancel)
        _assert_deterministic_tokenizer(runtime)
        template, resolved, dynamic = _template(runtime, spec)
        row = _render_loaded(runtime, prompt, spec, template)
        _check_state(runtime, revision, check_cancel)
        manifest = _manifest(runtime, spec, template, resolved, dynamic, revision)
        manifest["examples"] = [row]
        manifest["manifest_sha256"] = _digest(manifest)
        _check_state(runtime, revision, check_cancel)
        return {**row, "provenance": manifest}


def prepare_prompt_dataset(runtime, dataset, spec=None, *, check_cancel=None):
    """Freeze every declared split before scoring, rejecting literal/token aliases.

    The output dataset uses the existing raw-text evaluation schema. Its prompt
    strings must be passed directly to the evaluator without another template
    application. Alternative answers remain in one existing sampling unit.
    """
    dataset, spec = parse_dataset(dataset), parse_prompt_format(spec)
    with _preserve_rng():
        _check(check_cancel)
        revision = runtime.revision
        runtime._ensure_model(cancel_check=check_cancel)
        _assert_deterministic_tokenizer(runtime)
        template, resolved, dynamic = _template(runtime, spec)
        rows, examples = [], []
        original_tokens, rendered_tokens = {}, {}
        for example in dataset["examples"]:
            _check_state(runtime, revision, check_cancel)
            row = _render_loaded(runtime, example["prompt"], spec, template)
            target_ids = _ids(runtime, runtime._encode(example["target"]))
            if len(row["input_ids"]) + len(target_ids) > runtime._context_limit():
                raise ValueError(f"Example {example['id']} rendered prompt plus target exceeds the research token budget")
            for field, seen, label in (("original_prompt_token_sha256", original_tokens, "Original"),
                                       ("prompt_token_sha256", rendered_tokens, "Rendered")):
                identity = row[field]
                if identity in seen:
                    raise ValueError(f"{label} token-identical prompts overlap: {seen[identity]} and {example['id']}; keep one sampling unit")
                seen[identity] = example["id"]
            rows.append({"id": example["id"], "split": example["split"], **row,
                         "target_token_sha256": _token_hash(target_ids), "target_tokens": len(target_ids)})
            examples.append({**example, "prompt": row["rendered_prompt"]})
        effective = parse_dataset({"schema": dataset["schema"], "name": dataset["name"],
                                   "description": dataset["description"], "examples": examples})
        manifest = _manifest(runtime, spec, template, resolved, dynamic, revision)
        manifest.update(source_dataset_sha256=dataset["dataset_sha256"],
                        effective_dataset_sha256=effective["dataset_sha256"], examples=rows,
                        leakage_checks={"scope": "All declared rows and splits in this dataset only",
                                        "original_token_aliases": 0, "rendered_token_aliases": 0,
                                        "rendered_normalized_prompt_collisions": 0})
        encoded = _encoded(manifest)
        if len(encoded) > MAX_MANIFEST_BYTES:
            raise ValueError("Frozen prompt manifest exceeds 8 MiB; use fewer or shorter examples")
        manifest["manifest_sha256"] = hashlib.sha256(encoded).hexdigest()
        _check_state(runtime, revision, check_cancel)
        return effective, manifest
