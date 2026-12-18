from __future__ import annotations

from copy import copy
from dataclasses import replace

import numpy as np

from roll.distributed.scheduler.protocol import DataProto
from roll.pipeline.agentic.env_manager.vl_traj_env_manager import VLTrajEnvManager
from roll.utils.functionals import aggregate_metrics
from roll.utils.hash_utils import compute_object_hash

from .qwen35_rope import qwen35_position_provider
from .roll_env import register_oneuser_env
from .roll_history import settle_runtime_truncation


register_oneuser_env()


class OneUserVLTrajEnvManager(VLTrajEnvManager):
    """Generate from the current prompt or full history and train on the trajectory."""

    def __init__(
        self,
        worker_config,
        pipeline_config,
        env_config,
        tokenizer,
        processor,
        generate_scheduler,
        output_queue,
        thread_lock,
        mode="train",
        extra_data_provider=None,
        *args,
        **kwargs,
    ):
        self.prompt_history = env_config.get("prompt_history", "current")
        if self.prompt_history not in ("current", "full"):
            raise ValueError("prompt_history must be current or full")
        qwen35_provider = qwen35_position_provider(
            worker_config.model_args.model_name_or_path
        )
        if qwen35_provider is not None:
            extra_data_provider = qwen35_provider

        super().__init__(
            worker_config=worker_config,
            pipeline_config=pipeline_config,
            env_config=env_config,
            tokenizer=tokenizer,
            processor=processor,
            generate_scheduler=generate_scheduler,
            output_queue=output_queue,
            thread_lock=thread_lock,
            mode=mode,
            extra_data_provider=extra_data_provider,
            *args,
            **kwargs,
        )

        self.env.eos_token = tokenizer.eos_token
        min_pixels = env_config.get("image_min_pixels")
        max_pixels = env_config.get("image_max_pixels")
        if min_pixels is not None:
            self.collator.image_sample_kwargs["min_pixels"] = int(min_pixels)
        if max_pixels is not None:
            self.collator.image_sample_kwargs["max_pixels"] = int(max_pixels)

    def format_messages(self, history):
        if self.prompt_history == "full" or not history.history or "llm_response" in history.history[-1]:
            return super().format_messages(history)

        current = copy(history)
        current.history = [history.history[-1]]
        return super().format_messages(current)

    def step(self, llm_output):
        batch = llm_output.batch
        if batch is not None and "responses" in batch:
            return super().step(llm_output)

        history = self.rollout_cache.history
        if not any("llm_response" in entry for entry in history):
            raise RuntimeError(
                "ROLL reached its sequence limit before the model produced any "
                "response; increase sequence_length or shorten the initial prompt"
            )

        with self.thread_lock, self.env_step_limiter:
            _, reward, _, _, info = self.env.step(action=self.stop_reason)

        settle_runtime_truncation(self.rollout_cache, reward, info or {})
        return self.rollout_cache


class OneUserVLStepEnvManager(OneUserVLTrajEnvManager):
    """Pack each generated turn with ROLL's VL encoder for native GiGPO."""

    def formulate_rollouts(self, rollout_cache):
        if self.prompt_history != "current":
            raise ValueError("GiGPO needs the same current-turn prompt for generation and training")
        history = rollout_cache.history
        if len(history) < 2 or "observation" not in history[-1] or "llm_response" in history[-1]:
            raise ValueError("Expected completed VL turns followed by a pending observation")
        turns = history[:-1]
        if any("llm_response" not in turn for turn in turns):
            raise ValueError("Missing assistant response inside the VL trajectory")

        episode_score = sum(turn["reward"] for turn in turns)
        rows = []
        view = copy(self)
        for step, turn in enumerate(turns):
            obs = turn["observation"]
            state = {**obs, "image": [np.asarray(image) for image in obs.get("image", ())]}
            state_hash = compute_object_hash(state)
            view.rollout_cache = replace(
                rollout_cache, history=[dict(turn), history[step + 1]], step=1
            )
            row = VLTrajEnvManager.formulate_rollouts(view, view.rollout_cache)
            row.non_tensor_batch.update({
                "step": np.array([step], dtype=object),
                "state_hash": np.array([state_hash], dtype=object),
                "step_scores": np.array([turn["reward"]], dtype=object),
                "episode_scores": np.array([episode_score], dtype=object),
            })
            rows.append(row)

        batch = DataProto.concat(rows)
        metrics = aggregate_metrics(
            [turn.get("metrics", {}) for turn in turns],
            turns[-1].get("metrics_agg_mode", {}),
        )
        metrics["num_actions"] = len(turns)
        batch.meta_info["metrics"] = {
            **{f"env/{rollout_cache.tag}/{k}": v for k, v in metrics.items()},
            "env/response_length": batch.batch["response_mask"].sum(-1).float().mean().item(),
        }
        return batch
