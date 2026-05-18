from __future__ import annotations

from functools import lru_cache

from transformers import AutoTokenizer, PreTrainedTokenizerBase

DEFAULT_MODEL = "Qwen/Qwen2.5-7B-Instruct"


@lru_cache(maxsize=4)
def get_tokenizer(model_name: str = DEFAULT_MODEL) -> PreTrainedTokenizerBase:
    return AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)


def count_tokens(text: str, model_name: str = DEFAULT_MODEL) -> list[int]:
    """Return the token ids for *text* (no special tokens added)."""
    tok = get_tokenizer(model_name)
    return tok.encode(text, add_special_tokens=False)
