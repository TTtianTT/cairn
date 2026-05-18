from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from cairn.utils.tokenizer import get_tokenizer

if TYPE_CHECKING:
    pass

_TRANSFORMERS = "transformers"
_VLLM = "vllm"

MAX_LEN_DEFAULT = 4096


class ModelWrapper:
    """Thin facade over transformers or vllm with a hard 4K context limit."""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-7B-Instruct",
        backend: Literal["transformers", "vllm"] = "transformers",
        max_len: int = MAX_LEN_DEFAULT,
        device: str = "cuda",
        disable_rope_scaling: bool = True,
        gpu_memory_utilization: float = 0.90,
        tensor_parallel_size: int = 1,
    ) -> None:
        self.model_name = model_name
        self.backend = backend
        self.max_len = max_len
        self.device = device
        self.disable_rope_scaling = disable_rope_scaling
        self.gpu_memory_utilization = gpu_memory_utilization
        self.tensor_parallel_size = tensor_parallel_size
        self._model = None
        self._tokenizer = None
        self._load()

    # ------------------------------------------------------------------
    # Internal loaders
    # ------------------------------------------------------------------

    def _load(self) -> None:
        if self.backend == _TRANSFORMERS:
            self._load_transformers()
        elif self.backend == _VLLM:
            self._load_vllm()
        else:
            raise ValueError(f"Unknown backend: {self.backend!r}")

    def _load_transformers(self) -> None:
        import torch
        from transformers import AutoConfig, AutoModelForCausalLM

        config = AutoConfig.from_pretrained(self.model_name, trust_remote_code=True)
        config.max_position_embeddings = self.max_len
        if self.disable_rope_scaling:
            config.rope_scaling = None  # force narrow context, no extended RoPE

        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            config=config,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )
        assert self._model.config.max_position_embeddings == self.max_len, (
            f"max_position_embeddings mismatch after load: "
            f"{self._model.config.max_position_embeddings} != {self.max_len}"
        )
        self._tokenizer = get_tokenizer(self.model_name)

    def _load_vllm(self) -> None:
        from vllm import LLM

        self._model = LLM(
            model=self.model_name,
            max_model_len=self.max_len,
            dtype="bfloat16",
            trust_remote_code=True,
            gpu_memory_utilization=self.gpu_memory_utilization,
            tensor_parallel_size=self.tensor_parallel_size,
        )
        self._tokenizer = get_tokenizer(self.model_name)

    def destroy(self) -> None:
        """Shut down the model and release GPU memory.

        Call this between variant loads in the eval harness so the previous
        vllm EngineCore subprocess exits before the next model initialises.
        """
        import gc

        if self.backend == _VLLM and self._model is not None:
            try:
                self._model.llm_engine.shutdown()
            except Exception:
                pass
        self._model = None
        self._tokenizer = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 256,
        stop: list[str] | None = None,
        *,
        temperature: float = 0.0,
        top_p: float = 1.0,
    ) -> str:
        return self.generate_batch([prompt], max_new_tokens, stop, temperature=temperature, top_p=top_p)[0]

    def generate_batch(
        self,
        prompts: list[str],
        max_new_tokens: int = 256,
        stop: list[str] | None = None,
        *,
        temperature: float = 0.0,
        top_p: float = 1.0,
    ) -> list[str]:
        """Generate completions for a batch of prompts in one forward pass.

        For vllm this is a single engine call; for transformers it iterates
        sequentially (left-pad batching for transformers is a future TODO).
        """
        tok = self._tokenizer
        for p in prompts:
            n = len(tok.encode(p, add_special_tokens=True))
            if n > self.max_len:
                raise ValueError(
                    f"Prompt length {n} exceeds max_len={self.max_len}. "
                    "Shorten the prompt or reduce context."
                )

        if self.backend == _VLLM:
            return self._generate_vllm_batch(prompts, max_new_tokens, stop or [], temperature, top_p)
        return [self._generate_transformers(p, max_new_tokens, stop or [], temperature, top_p) for p in prompts]

    def merge_and_save(self, out_dir: str) -> None:
        """Merge LoRA weights into base and save (for rollout model sync).

        We avoid GPU OOM by: (1) saving just the tiny LoRA adapter to a temp
        dir, then (2) loading base + adapter on CPU for the merge.  The live
        GPU training policy is never copied.
        """
        if self.backend != _TRANSFORMERS:
            raise ValueError("merge_and_save requires transformers backend")
        import gc
        import os
        import tempfile

        import torch

        os.makedirs(out_dir, exist_ok=True)

        if not hasattr(self._model, "merge_and_unload"):
            # Plain transformers model without LoRA — just save directly.
            self._model.save_pretrained(out_dir)
            self._tokenizer.save_pretrained(out_dir)
            return

        with tempfile.TemporaryDirectory() as tmp_dir:
            # Save only the LoRA adapter weights (~few hundred MB).
            self._model.save_pretrained(tmp_dir)

            # Reload base + adapter on CPU to merge without touching GPU budget.
            from peft import PeftModel
            from transformers import AutoModelForCausalLM

            base_cpu = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                torch_dtype=torch.bfloat16,
                device_map="cpu",
                trust_remote_code=True,
            )
            cpu_peft = PeftModel.from_pretrained(base_cpu, tmp_dir)
            merged = cpu_peft.merge_and_unload()
            merged.save_pretrained(out_dir)
            del base_cpu, cpu_peft, merged
            gc.collect()

        self._tokenizer.save_pretrained(out_dir)

    def reload_from(self, model_path: str) -> None:
        """Destroy current vllm instance and reload from a new path."""
        if self.backend != _VLLM:
            raise ValueError("reload_from requires vllm backend")
        self.destroy()
        self.model_name = model_path
        self._load_vllm()

    # ------------------------------------------------------------------
    # Backend implementations
    # ------------------------------------------------------------------

    def _generate_transformers(
        self, prompt: str, max_new_tokens: int, stop: list[str],
        temperature: float, top_p: float,
    ) -> str:
        import torch
        from transformers import StoppingCriteria, StoppingCriteriaList

        tok = self._tokenizer
        inputs = tok(prompt, return_tensors="pt").to(self.device)

        class StopOnStrings(StoppingCriteria):
            def __init__(self, stop_strings: list[str], tokenizer) -> None:
                self._stop = stop_strings
                self._tok = tokenizer

            def __call__(self, input_ids, scores, **kwargs) -> bool:
                decoded = self._tok.decode(input_ids[0], skip_special_tokens=True)
                return any(s in decoded for s in self._stop)

        criteria = StoppingCriteriaList([StopOnStrings(stop, tok)]) if stop else None
        do_sample = temperature > 0.0

        with torch.no_grad():
            out = self._model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                stopping_criteria=criteria,
                do_sample=do_sample,
                temperature=temperature if do_sample else 1.0,
                top_p=top_p if do_sample else 1.0,
                pad_token_id=tok.eos_token_id,
            )

        new_tokens = out[0][inputs["input_ids"].shape[1] :]
        result = tok.decode(new_tokens, skip_special_tokens=True)
        for s in stop:
            result = result.split(s)[0]
        return result

    def _generate_vllm_batch(
        self, prompts: list[str], max_new_tokens: int, stop: list[str],
        temperature: float = 0.0, top_p: float = 1.0,
    ) -> list[str]:
        from vllm import SamplingParams

        params = SamplingParams(
            max_tokens=max_new_tokens,
            stop=stop if stop else None,
            temperature=temperature,
            top_p=top_p if temperature > 0 else 1.0,
        )
        # vllm.generate preserves input order
        outputs = self._model.generate(prompts, sampling_params=params)
        return [o.outputs[0].text for o in outputs]
