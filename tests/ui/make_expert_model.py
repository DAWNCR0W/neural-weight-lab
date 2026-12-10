"""Create an untrained native MoE fixture for actual browser interactions.

Layer and expert IDs are real checkpoint structures. Random outputs are not
evidence of useful language ability or semantic expert specialization.
"""
import sys
from pathlib import Path

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast, Qwen3MoeConfig, Qwen3MoeForCausalLM


def create_model(destination):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    words = ["[UNK]", "[BOS]", "[EOS]", "hello", "world", "good", "morning",
             "the", "sky", "is", "blue", "welcome", "friend", "one", "two"]
    tokenizer = Tokenizer(WordLevel({word: index for index, word in enumerate(words)}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    fast = PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="[UNK]",
                                  bos_token="[BOS]", eos_token="[EOS]", pad_token="[UNK]")
    config = Qwen3MoeConfig(vocab_size=len(words), hidden_size=32, intermediate_size=64,
                           moe_intermediate_size=32, num_hidden_layers=2,
                           num_attention_heads=2, num_key_value_heads=1, head_dim=16,
                           num_experts=4, num_experts_per_tok=2, max_position_embeddings=128,
                           bos_token_id=1, eos_token_id=2, pad_token_id=0,
                           attention_dropout=0.0, output_router_logits=False)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(910)
        model = Qwen3MoeForCausalLM(config).eval()
        model.save_pretrained(destination, safe_serialization=True)
    fast.save_pretrained(destination)


if __name__ == "__main__":
    create_model(sys.argv[1])
