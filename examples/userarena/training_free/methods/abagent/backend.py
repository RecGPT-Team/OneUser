from recagent.backend import InferenceResult, OfflineVLLMBackend


class MultimodalVLLMBackend:
    close = OfflineVLLMBackend.close

    def __init__(self, args):
        from vllm import LLM, SamplingParams
        self.llm = LLM(
            model=args.model_path, tensor_parallel_size=1,
            max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_memory_utilization,
            trust_remote_code=True, limit_mm_per_prompt={"image": 1}, seed=args.seed,
        )
        self.params = SamplingParams(temperature=args.temperature, max_tokens=args.max_tokens,
                                     top_p=args.top_p, top_k=args.top_k)
        self.enable_thinking = args.enable_thinking

    def generate_messages(self, messages):
        result = self.llm.chat(
            messages, sampling_params=self.params, use_tqdm=False,
            chat_template_kwargs={"enable_thinking": self.enable_thinking},
        )[0]
        return InferenceResult(result.outputs[0].text, len(result.prompt_token_ids),
                               len(result.outputs[0].token_ids))

    def generate(self, prompt):
        return self.generate_messages([{"role": "user", "content": prompt}])
