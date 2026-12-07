"""Optional lm-evaluation-harness bridge for the exact active local checkpoint.

No harness import, network access, dataset download, or generated-code execution
occurs on import. ``create_lm_eval_adapter`` returns an actual ``LM`` subclass.
The protocol engine remains usable/testable without that optional dependency.
"""
from __future__ import annotations

import hashlib
import json

from .evaluation import greedy_generate
from .runtime import _torch


class RuntimeHarnessEngine:
    """Single-process, greedy, bounded request implementation.

    Construct a new adapter after editing. Revision/source/tokenizer drift is
    rejected instead of contaminating harness caches with different weights.
    External callers must serialize access to the attached ResearchRuntime.
    """
    def __init__(self, runtime, *, max_new_tokens=128, check_cancel=None):
        if type(max_new_tokens) is not int or not 1 <= max_new_tokens <= 128:
            raise ValueError("Adapter max_new_tokens must be between 1 and 128")
        runtime._ensure_model()
        self.runtime = runtime
        self._revision = runtime.revision
        self._max_new_tokens = max_new_tokens
        self._check_cancel = check_cancel
        patch = runtime.workspace.patch()
        patch.pop("created_at", None)
        self.weight_snapshot_sha256 = hashlib.sha256(json.dumps(patch, sort_keys=True, separators=(",", ":"),
                                                               ensure_ascii=False, allow_nan=False).encode()).hexdigest()
        self.runtime_provenance = runtime.provenance()
        self._cache_identity = hashlib.sha256(json.dumps({"patch": patch, "runtime": self.runtime_provenance},
                                                        sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()

    def _ready(self):
        if self._check_cancel:
            self._check_cancel()
        if self.runtime.revision != self._revision:
            raise ValueError("Workspace revision changed; construct a new evaluation harness adapter")
        self.runtime._ensure_model()

    @property
    def device(self):
        return self.runtime._device

    @property
    def max_length(self):
        return self.runtime._context_limit()

    @property
    def max_gen_toks(self):
        return self._max_new_tokens

    @property
    def batch_size(self):
        return 1

    @property
    def eot_token_id(self):
        if self.runtime._backend == "torch-demo":
            return 3
        token = self.runtime.tokenizer.eos_token_id
        return token if token is not None else self.runtime._bos()

    @property
    def tokenizer_name(self):
        return f"nwl-{self._cache_identity}"

    def tok_encode(self, text, add_special_tokens=False, **kwargs):
        if add_special_tokens or kwargs:
            raise ValueError("This adapter encodes raw completion text without added special tokens")
        return self.runtime._encode(text)

    def tok_decode(self, tokens):
        return self.runtime._decode(tokens)

    def _requests(self, requests, count):
        requests = list(requests)
        if len(requests) > 256:
            raise ValueError("Adapter accepts at most 256 requests per call")
        for request in requests:
            args = request.args
            if not isinstance(args, (tuple, list)) or len(args) != count:
                raise ValueError(f"Harness request needs {count} arguments")
            yield args

    @staticmethod
    def _string(value):
        if not isinstance(value, str) or len(value) > 65_536:
            raise ValueError("Harness request text must be a string of at most 65,536 characters")
        return value

    def _encode_pair(self, context, continuation):
        self._string(context)
        self._string(continuation)
        # Match the harness causal convention: trailing prompt whitespace is
        # part of the continuation and the concatenated text is tokenized once.
        moved = len(context) - len(context.rstrip())
        if moved:
            continuation = context[-moved:] + continuation
            context = context[:-moved]
        if not context:
            return [self.eot_token_id], self.runtime._encode(continuation)
        prefix = self.runtime._encode(context)
        whole = self.runtime._encode(context + continuation)
        if whole[:len(prefix)] != prefix:
            raise ValueError("Tokenizer merges across the context/continuation boundary; use a word boundary with continuation-leading whitespace")
        return prefix or [self.eot_token_id], whole[len(prefix):]

    def _score_ids(self, context, continuation):
        if not continuation:
            return 0.0, True
        if not context or len(context) + len(continuation) - 1 > self.max_length:
            raise ValueError("Harness loglikelihood exceeds the research context limit; no silent truncation is performed")
        torch = _torch()
        tokens = context + continuation
        with torch.no_grad():
            ids = torch.tensor([tokens[:-1]], dtype=torch.long, device=self.device)
            logits = self.runtime._logits(ids)[0, len(context) - 1:, :]
            if logits.dtype != torch.float64:
                logits = logits.float()
            expected = torch.tensor(continuation, dtype=torch.long, device=self.device)
            if not torch.isfinite(logits).all():
                raise ValueError("Model produced non-finite harness logits")
            values = torch.log_softmax(logits, dim=-1).gather(1, expected[:, None]).squeeze(1)
            return float(values.sum()), bool(torch.equal(logits.argmax(dim=-1), expected))

    def loglikelihood(self, requests, disable_tqdm=False):
        results = []
        for context, continuation in self._requests(requests, 2):
            self._ready()
            prefix, target = self._encode_pair(context, continuation)
            results.append(self._score_ids(prefix, target))
        self._ready()
        return results

    def loglikelihood_rolling(self, requests, disable_tqdm=False):
        results = []
        for (text,) in self._requests(requests, 1):
            self._ready()
            tokens = self.runtime._encode(self._string(text))
            if len(tokens) > 16_384:
                raise ValueError("Rolling likelihood is bounded to 16,384 tokens per document")
            total, offset = 0.0, 0
            while offset < len(tokens):
                self._ready()
                length = min(self.max_length, len(tokens) - offset)
                target = tokens[offset:offset + length]
                if offset == 0:
                    prefix = [self.eot_token_id]
                else:
                    # Fill the final partial window with preceding context;
                    # each target token contributes exactly once.
                    start = max(0, offset - (self.max_length - length + 1))
                    prefix = tokens[start:offset]
                score, _ = self._score_ids(prefix, target)
                total += score
                offset += length
            results.append(total)
        self._ready()
        return results

    def generate_until(self, requests, disable_tqdm=False):
        results = []
        for prompt, options in self._requests(requests, 2):
            self._ready()
            self._string(prompt)
            if not isinstance(options, dict):
                raise ValueError("Harness generation options must be an object")
            unknown = set(options) - {"until", "max_gen_toks", "do_sample", "temperature"}
            if unknown:
                raise ValueError(f"Unsupported harness generation options: {', '.join(sorted(unknown))}")
            if options.get("do_sample", False) is not False or options.get("temperature", 0) not in (0, 0.0, None):
                raise ValueError("This adapter supports deterministic greedy generation only")
            limit = options.get("max_gen_toks", self._max_new_tokens)
            if type(limit) is not int or not 1 <= limit <= self._max_new_tokens:
                raise ValueError("Requested generation length exceeds the adapter limit")
            stop = options.get("until", [])
            if stop is None:
                stop = []
            if isinstance(stop, str):
                stop = [stop]
            generated = greedy_generate(self.runtime, prompt, max_new_tokens=limit, stop=stop, check_cancel=self._check_cancel)
            results.append(generated["completion"])
        self._ready()
        return results


def create_lm_eval_adapter(runtime, *, max_new_tokens=128, check_cancel=None):
    """Create a real harness LM without making its dependency mandatory."""
    try:
        from lm_eval.api.model import LM
    except ImportError as exc:
        raise ValueError("Install the optional harness dependency: pip install 'neural-weight-lab[evaluation]'") from exc

    class LocalWorkbenchLM(RuntimeHarnessEngine, LM):
        def __init__(self):
            LM.__init__(self)
            RuntimeHarnessEngine.__init__(self, runtime, max_new_tokens=max_new_tokens, check_cancel=check_cancel)

    return LocalWorkbenchLM()
