"""Create an authored, untrained local model for native-template UI integration.

This fixture tests executable formatting and protocol identity only. Its random
weights are not evidence of useful language-model performance.
"""
import sys
from pathlib import Path

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

destination = Path(sys.argv[1])
destination.mkdir(parents=True, exist_ok=False)
words = ["[UNK]", "[BOS]", "[EOS]", "system", "user", "assistant", "hello",
         "good", "world", "morning", "Answer", "briefly", "on", "off"]
tokenizer = Tokenizer(WordLevel({word: index for index, word in enumerate(words)}, unk_token="[UNK]"))
tokenizer.pre_tokenizer = Whitespace()
fast = PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="[UNK]",
                              bos_token="[BOS]", eos_token="[EOS]")
fast.chat_template = {
    "default": "{% for message in messages %}{{ message['role'] + ' ' + message['content'] + ' ' }}{% endfor %}{% if add_generation_prompt %}assistant {% endif %}",
    "thinking": "{% for message in messages %}{{ message['role'] + ' ' + message['content'] + ' ' }}{% endfor %}{% if enable_thinking is defined %}{{ 'on ' if enable_thinking else 'off ' }}{% endif %}{% if add_generation_prompt %}assistant {% endif %}",
}
with torch.random.fork_rng(devices=[]):
    torch.manual_seed(611)
    model = GPT2LMHeadModel(GPT2Config(vocab_size=len(words), n_positions=64,
                                     n_ctx=64, n_embd=16, n_layer=1, n_head=2,
                                     bos_token_id=1, eos_token_id=2))
    model.save_pretrained(destination, safe_serialization=True)
fast.save_pretrained(destination)
