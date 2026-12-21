"""Local adapter for the text-only OpenLlama decoder removed in Transformers 5."""
from __future__ import annotations

from torch import nn
from transformers import LlamaConfig, LlamaForCausalLM

from .compatibility import read_config


class _OpenLlama(LlamaForCausalLM):
    """Match the legacy embedding path while retaining native Llama decoder blocks."""

    def __init__(self, config):
        super().__init__(config)
        if config.use_stable_embedding:
            self.model.embed_layer_norm = nn.LayerNorm(config.hidden_size)

    def forward(self, input_ids, **kwargs):
        hidden = self.model.embed_tokens(input_ids)
        if self.config.use_stable_embedding:
            hidden = self.model.embed_layer_norm(hidden)
        return super().forward(inputs_embeds=hidden, **kwargs)


def load_open_llama(directory, **options):
    config = read_config(directory / "config.json")
    stable = config.get("use_stable_embedding", True)
    shared = config.get("shared_input_output_embedding", True)
    if type(stable) is not bool or type(shared) is not bool or config.get("model_type") != "open-llama":
        raise ValueError("Invalid OpenLlama embedding configuration")
    if config.get("rope_scaling") is not None or config.get("rope_parameters") is not None:
        raise ValueError("OpenLlama execution requires standard rotary positions")
    # Old OpenLlama always projects all heads for K and V, even if a generic
    # num_key_value_heads field is present. The shared head used embed_tokens.
    fields = {key: config[key] for key in (
        "vocab_size", "hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads",
        "max_position_embeddings", "hidden_act", "rms_norm_eps", "rope_theta", "bos_token_id",
        "eos_token_id", "pad_token_id",
    ) if key in config}
    native = LlamaConfig(**fields, use_stable_embedding=stable, tie_word_embeddings=shared,
                         return_dict=options.pop("return_dict", True),
                         num_key_value_heads=config.get("num_attention_heads"))
    return _OpenLlama.from_pretrained(
        directory, config=native, attn_implementation="eager", **options
    )
