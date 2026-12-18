from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol


@dataclass
class InferenceResult:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0


class LLMBackend(Protocol):
    def generate(self, prompt: str) -> InferenceResult: ...


def _continuation_token_span(prompt_ids, full_ids) -> tuple:
    shared = 0
    limit = min(len(prompt_ids), len(full_ids))
    while shared < limit and prompt_ids[shared] == full_ids[shared]:
        shared += 1
    return shared, len(full_ids)


class OfflineVLLMBackend:
    def __init__(
        self,
        model_path: str,
        temperature: float = 0.7,
        max_tokens: int = 512,
        gpu_memory_utilization: float = 0.9,
        max_model_len: int = 4096,
        top_p: float = 0.9,
        seed: int | None = None,
    ) -> None:
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams

        self.llm = LLM(
            model=model_path,
            tensor_parallel_size=1,
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
            trust_remote_code=True,
            **({"seed": seed} if seed is not None else {}),
        )
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        self._sampling_params_type = SamplingParams
        self.params = SamplingParams(
            temperature=temperature, max_tokens=max_tokens, top_p=top_p,
            **({"seed": seed} if seed is not None else {}),
            stop=["<|im_end|>", "<|endoftext|>"],
        )

    def generate(self, prompt: str) -> InferenceResult:
        prompt_text = self._chat_prompt(prompt)
        outputs = self.llm.generate([prompt_text], self.params)
        result = outputs[0]
        return InferenceResult(
            result.outputs[0].text,
            len(result.prompt_token_ids),
            len(result.outputs[0].token_ids),
        )

    def continuation_logprob(self, prompt: str, continuation: str) -> tuple:
        """Return ``(summed_logprob, token_count)`` for one forced continuation."""
        if not continuation:
            return 0.0, 0
        prompt_text = self._chat_prompt(prompt)
        prompt_ids = self.tokenizer(
            prompt_text, add_special_tokens=False
        )["input_ids"]
        params = self._sampling_params_type(
            temperature=0.0, max_tokens=1, prompt_logprobs=1,
        )
        result = self.llm.generate([prompt_text + continuation], params)[0]
        full_ids = list(result.prompt_token_ids)
        start, end = _continuation_token_span(prompt_ids, full_ids)
        if end <= start:
            return 0.0, 0
        rows = result.prompt_logprobs
        total = 0.0
        for index in range(start, end):
            if index >= len(rows) or rows[index] is None:
                raise RuntimeError("missing prompt logprob at {}".format(index))
            entry = rows[index].get(full_ids[index])
            if entry is None:
                raise RuntimeError(
                    "missing prompt logprob for token {} at {}".format(
                        full_ids[index], index
                    )
                )
            value = float(getattr(entry, "logprob", entry))
            if not math.isfinite(value):
                raise RuntimeError("non-finite prompt logprob at {}".format(index))
            total += value
        return total, end - start

    def _chat_prompt(self, prompt: str) -> str:
        return self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            tokenize=False,
            enable_thinking=False,
        )

    def close(self) -> None:
        llm = getattr(self, "llm", None)
        if llm is None:
            return
        try:
            engine_core = getattr(getattr(llm, "llm_engine", None), "engine_core", None)
            shutdown = getattr(engine_core, "shutdown", None)
            if shutdown is not None:
                shutdown()
        finally:
            self.llm = None
