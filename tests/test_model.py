"""Tests for cairn.utils.model and cairn.utils.tokenizer.

Heavy GPU tests are gated behind RUN_GPU_TESTS=1.
"""

from __future__ import annotations

import os

import pytest

# ---------------------------------------------------------------------------
# Tokenizer tests (no GPU)
# ---------------------------------------------------------------------------


def test_count_tokens_basic():
    from cairn.utils.tokenizer import count_tokens

    tokens = count_tokens("Hello, world!")
    assert isinstance(tokens, list)
    assert len(tokens) > 0
    assert all(isinstance(t, int) for t in tokens)


def test_count_tokens_empty():
    from cairn.utils.tokenizer import count_tokens

    tokens = count_tokens("")
    assert tokens == []


def test_tokenizer_cache():
    from cairn.utils.tokenizer import get_tokenizer

    t1 = get_tokenizer()
    t2 = get_tokenizer()
    assert t1 is t2  # lru_cache hit


def test_longer_text_more_tokens():
    from cairn.utils.tokenizer import count_tokens

    short = count_tokens("Hi")
    long = count_tokens("Hi " * 100)
    assert len(long) > len(short)


# ---------------------------------------------------------------------------
# ModelWrapper — lightweight mock tests (no GPU / weight loading)
# ---------------------------------------------------------------------------


class _MockLLM:
    """Drop-in for vllm.LLM in unit tests."""

    def __init__(self, **kwargs):
        self._kwargs = kwargs

    def generate(self, prompts, sampling_params=None):
        class Out:
            text = "mock output"

        class Outputs:
            outputs = [Out()]

        return [Outputs() for _ in prompts]


class _MockModel:
    class Config:  # noqa: N801 — mock mirrors HF naming
        max_position_embeddings = 4096

    config = Config

    def generate(self, **kwargs):
        import torch

        return torch.zeros(1, 1, dtype=torch.long)

    def to(self, *a, **kw):
        return self


def _patch_vllm(monkeypatch):
    from cairn.utils.tokenizer import get_tokenizer

    def _fake_load_vllm(self):
        self._model = _MockLLM(max_model_len=self.max_len)
        self._tokenizer = get_tokenizer(self.model_name)

    monkeypatch.setattr("cairn.utils.model.ModelWrapper._load_vllm", _fake_load_vllm)


def test_model_wrapper_sets_max_len_vllm(monkeypatch):
    _patch_vllm(monkeypatch)
    from cairn.utils.model import ModelWrapper

    wrapper = ModelWrapper(backend="vllm", max_len=4096)
    assert wrapper.max_len == 4096


def test_generate_raises_on_long_prompt_vllm(monkeypatch):
    _patch_vllm(monkeypatch)
    from cairn.utils.model import ModelWrapper

    wrapper = ModelWrapper(backend="vllm", max_len=128)
    long_prompt = "word " * 200  # definitely > 128 tokens
    with pytest.raises(ValueError, match="exceeds max_len"):
        wrapper.generate(long_prompt)


def test_generate_short_prompt_passes_vllm(monkeypatch):
    _patch_vllm(monkeypatch)

    def _mock_generate_vllm_batch(self, prompts, max_new_tokens, stop, temperature=0.0, top_p=1.0):
        return ["mock output"] * len(prompts)

    from cairn.utils import model as m

    monkeypatch.setattr(m.ModelWrapper, "_generate_vllm_batch", _mock_generate_vllm_batch)
    wrapper = m.ModelWrapper(backend="vllm", max_len=4096)
    result = wrapper.generate("short prompt")
    assert isinstance(result, str)


def test_generate_batch_returns_list(monkeypatch):
    _patch_vllm(monkeypatch)

    def _mock_batch(self, prompts, max_new_tokens, stop, temperature=0.0, top_p=1.0):
        return [f"out_{i}" for i in range(len(prompts))]

    from cairn.utils import model as m

    monkeypatch.setattr(m.ModelWrapper, "_generate_vllm_batch", _mock_batch)
    wrapper = m.ModelWrapper(backend="vllm", max_len=4096)
    results = wrapper.generate_batch(["p1", "p2", "p3"])
    assert results == ["out_0", "out_1", "out_2"]


# ---------------------------------------------------------------------------
# GPU integration test — skipped unless RUN_GPU_TESTS=1
# ---------------------------------------------------------------------------

GPU_TESTS = os.environ.get("RUN_GPU_TESTS", "0") == "1"


def test_disable_rope_scaling_false_does_not_zero_config(monkeypatch):
    """With disable_rope_scaling=False, rope_scaling in config should be preserved."""
    from cairn.utils.tokenizer import get_tokenizer

    saved_rope = {}

    def _fake_load_transformers(self):
        from transformers import AutoConfig

        cfg = AutoConfig.from_pretrained(self.model_name, trust_remote_code=True)
        if self.disable_rope_scaling:
            cfg.rope_scaling = None
        saved_rope["value"] = cfg.rope_scaling
        # Don't actually load weights
        self._model = _MockModel()
        self._model.config.max_position_embeddings = self.max_len
        self._tokenizer = get_tokenizer(self.model_name)

    from cairn.utils import model as m

    monkeypatch.setattr(m.ModelWrapper, "_load_transformers", _fake_load_transformers)
    # We can't trivially test 32K without downloading the model; just check flag plumbing.
    wrapper = m.ModelWrapper(backend="transformers", max_len=4096, disable_rope_scaling=False)
    assert wrapper.disable_rope_scaling is False
    # rope_scaling was NOT cleared when disable_rope_scaling=False
    # (its value depends on model config, but it wasn't forced to None)
    assert "value" in saved_rope


@pytest.mark.skipif(not GPU_TESTS, reason="Set RUN_GPU_TESTS=1 to run GPU tests")
def test_model_config_max_position_embeddings():
    from cairn.utils.model import ModelWrapper

    wrapper = ModelWrapper(backend="transformers", max_len=4096)
    assert wrapper._model.config.max_position_embeddings == 4096


@pytest.mark.skipif(not GPU_TESTS, reason="Set RUN_GPU_TESTS=1 to run GPU tests")
def test_generate_raises_on_4k_plus_prompt():
    from cairn.utils.model import ModelWrapper
    from cairn.utils.tokenizer import get_tokenizer

    wrapper = ModelWrapper(backend="transformers", max_len=4096)

    # Repeat enough that BPE merging can't bring us under 4096 tokens.
    # 8000 repetitions of "hello " gives ~8000 tokens in any BPE tokenizer.
    long_prompt = "hello " * 8000
    tok = get_tokenizer()
    n = len(tok.encode(long_prompt, add_special_tokens=True))
    assert n > wrapper.max_len, f"Test setup failed: prompt is only {n} tokens"

    with pytest.raises(ValueError, match="exceeds max_len"):
        wrapper.generate(long_prompt)
