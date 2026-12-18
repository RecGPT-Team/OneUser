from contextlib import nullcontext
from importlib import import_module
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import yaml

from oneuser.training import roll_launcher


class NativeRollTests(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("ONEUSER_ROLL_ROOT"), "Requires ROLL and its dependencies")
    def test_native_entry_and_advantages(self):
        root = roll_launcher.resolve_roll_root()
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--cpu"],
                cwd=tmp,
                env={
                    **os.environ,
                    "PYTHONPATH": os.pathsep.join([str(root), *sys.path]),
                    "HF_HUB_OFFLINE": "1",
                    "TRANSFORMERS_OFFLINE": "1",
                },
                check=True,
            )


def stub(name, **members):
    module = ModuleType(name)
    vars(module).update(members)
    sys.modules[name] = module


def check_actor_kl(cfg, batch):
    import torch

    stub("roll.pipeline.base_worker", ActorWorker=object)
    from roll.pipeline.agentic.agentic_actor_worker import ActorWorker

    worker = SimpleNamespace(
        pipeline_config=cfg,
        strategy=SimpleNamespace(op_compute_log_probs=lambda logits, **kw: logits),
        get_old_log_probs_with_cache=lambda data, log_probs: data.batch["old_log_probs"],
    )
    batch.meta_info.update(batch_num_tokens={"response_mask": 8}, global_valid_samples={"response_mask": 4})
    batch.batch["input_ids"] = torch.ones(4, 4, dtype=torch.long)
    batch.batch["train_infer_is_weight"] = torch.ones(4, 3)
    log_probs = torch.full((4, 3), -0.25, requires_grad=True)
    batch.batch["old_log_probs"] = log_probs.detach()
    batch.batch["ref_log_probs"] = log_probs.detach()
    baseline, _ = ActorWorker.loss_func(worker, batch, log_probs)
    batch.batch["ref_log_probs"] = torch.full_like(log_probs, -0.5)
    loss, metrics = ActorWorker.loss_func(worker, batch, log_probs)
    assert metrics["actor/kl_loss@sum"] > 0 and loss > baseline
    loss.backward()
    assert torch.isfinite(log_probs.grad).all() and log_probs.grad.abs().sum() > 0


def stub_vl_dependencies():
    from PIL import Image
    import torch

    class Collator:
        prompt_key, image_key = "prompt", "images"

        def __init__(self, **kwargs):
            self.image_sample_kwargs = {}

        def __call__(self, features):
            feature, = features
            roles = [message["role"] for message in feature["prompt"]]
            assert len(feature["images"]) == roles.count("user")
            assert all(isinstance(image, Image.Image) for image in feature["images"])
            if roles[-1] == "user":
                assert roles.count("user") == 1
                ids = torch.ones(1, self.prompt_length, dtype=torch.long)
            else:
                turns = roles[1:] if roles[0] == "system" else roles
                assert turns == ["user", "assistant"] * (len(turns) // 2)
                ids = torch.tensor([[
                    token for role in roles
                    for token in ([1, 4, 5, 2] if role == "assistant" else [1, 3, 2])
                ]])
            return dict(input_ids=ids, attention_mask=torch.ones_like(ids),
                        position_ids=torch.arange(ids.numel()).view(1, 1, -1).repeat(1, 3, 1))

    stub("transformers", PreTrainedTokenizer=object, ProcessorMixin=object)
    stub("roll.datasets.collator", DataCollatorWithPaddingForMM=Collator)
    stub("roll.distributed.scheduler.router", RouterManager=object)
    stub("roll.distributed.scheduler.rollout_scheduler", GroupQueueManager=object)
    stub("roll.models.model_providers", default_tokenizer_provider=None)
    stub("roll.pipeline.agentic.llm_proxy", BaseLLMProxy=object, create_llm_proxy=lambda **kw: None)
    stub("roll.utils.env_action_limiter", get_global_limiter=None)
    stub("roll.pipeline.agentic.tools.tool_env_wrapper", tool_wrapper=None)
    stub("roll.utils.telemetry", attach_trace_context=None, get_tracer=None)


def make_manager(cfg, i=0):
    from roll.pipeline.agentic.env_manager.base_env_manager import RolloutCache

    env = cfg.train_env_manager.env_configs[0][i]
    module, name = env.env_manager_cls.rsplit(".", 1)
    manager_cls = getattr(import_module(module), name)
    tokenizer = SimpleNamespace(
        eos_token="<eos>", eos_token_id=2, pad_token_id=0,
        batch_decode=lambda responses, **kw: responses, encode=lambda text: [5],
        apply_chat_template=lambda messages, **kw: messages,
    )
    with patch("oneuser.training.roll_manager.qwen35_position_provider", return_value=None):
        manager = manager_cls(cfg.train_env_manager, cfg, env, tokenizer, None, None, None, nullcontext())
    obs, _ = manager.env.reset(seed=0)
    manager.rollout_cache = RolloutCache(i, 0, env.tag, history=[
        {"observation": obs, "actions_left": env.max_steps}
    ])
    return manager


def take_action(manager, action):
    args = {"x": 130, "y": 140} if action == "click" else {}
    response = json.dumps({"name": action, "arguments": args})
    manager.rollout_cache.history[-1].update(input_ids_length=8, prompt_ids_length=8, response_ids_length=2)
    manager.step(SimpleNamespace(batch={"responses": [response]}))


def check_truncation(cfg):
    from roll.utils.constants import EpisodeStopReason, GenerateStopReason
    from oneuser.training.roll_history import settle_runtime_truncation

    manager = make_manager(cfg)
    cache = manager.rollout_cache
    manager.stop_reason = EpisodeStopReason.MAX_LENGTH
    manager.collator.prompt_length = cfg.sequence_length
    for output in (manager.make_decision(cache), SimpleNamespace(batch=None)):
        with unittest.TestCase().assertRaisesRegex(RuntimeError, "before the model produced"):
            manager.step(output)
    assert cache.step == 0 and len(cache.history) == 1 and not manager.env.episode.done

    reward = manager.env.episode.reward = Mock(side_effect=[0.25, 0.5, -1.0])
    manager.stop_reason = EpisodeStopReason.FINISH
    take_action(manager, "click")
    take_action(manager, "save")
    manager.collator.prompt_length = cfg.sequence_length + 1
    output = manager.make_decision(cache)
    assert output.meta_info.pop("stop_reason") == GenerateStopReason.MAX_LENGTH
    assert "responses" not in output.batch
    manager.stop_reason = EpisodeStopReason.MAX_LENGTH
    with patch("oneuser.training.roll_manager.settle_runtime_truncation",
               wraps=settle_runtime_truncation) as settle:
        manager.step(output)
        settle.assert_called_once()
    assert reward.call_count == 3 and reward.call_args.args[1].truncated
    assert cache.terminated and cache.truncated and cache.step == 2
    assert len(cache.history) == 3 and "llm_response" not in cache.history[-1]
    assert [turn["reward"] for turn in cache.history[:-1]] == [0.25, -0.5]
    rows = manager.formulate_rollouts(cache)
    metrics = rows.meta_info["metrics"]
    assert metrics["env/OneUserEnv/reward"] == -0.25
    assert metrics["env/OneUserEnv/num_actions"] == 2
    assert metrics["env/OneUserEnv/action_is_valid"] == 1
    assert rows.batch["scores"].sum() == -0.25
    assert rows.batch["response_mask"].sum() == 4
    assert len(rows) == (2 if cfg.adv_estimator == "gigpo" else 1)
    assert rows.non_tensor_batch["step_scores"].flatten().tolist() == [0.25, -0.5]
    assert rows.non_tensor_batch["episode_scores"].tolist() == [-0.25] * len(rows)


def gigpo_batch(cfg):
    import numpy as np
    import torch
    from roll.distributed.scheduler.protocol import DataProto
    from roll.pipeline.agentic.utils import compute_discounted_returns
    from roll.utils.constants import EpisodeStopReason

    trajectories = []
    cases = (["click", "save", "add_to_cart", "back", "end"], ["end"], ["click", "save"])
    for i, actions in enumerate(cases):
        manager = make_manager(cfg, i)
        cache = manager.rollout_cache
        for action in actions:
            take_action(manager, action)
        if actions[-1] != "end":
            manager.stop_reason = EpisodeStopReason.MAX_LENGTH
            manager.step(DataProto())
            assert cache.truncated
        assert cache.terminated
        rows = manager.formulate_rollouts(cache)
        assert len(cache.history) == len(actions) + 1 and "llm_response" not in cache.history[-1]
        assert rows.meta_info["metrics"]["env/OneUserEnv/num_actions"] == len(actions)
        assert rows.non_tensor_batch["step"].tolist() == list(range(len(actions)))
        assert (rows.batch["response_mask"].sum(-1) == 2).all()
        assert rows.batch["position_ids"].shape == (len(actions), 3, cfg.sequence_length)
        rows.non_tensor_batch["traj_id"] = np.full(len(actions), str(i), dtype=object)
        rows.non_tensor_batch["traj_group_id"] = np.full(len(actions), "a", dtype=object)
        trajectories.append(rows)
    batch = DataProto.concat(trajectories)
    fields = batch.non_tensor_batch
    states = fields["state_hash"]
    assert states[0] == states[5] == states[6] != states[1] == states[7]
    assert fields["step_scores"].tolist() == [0, 0, 0, 1, 0, 0, 0, 0]
    assert fields["episode_scores"].tolist() == [1, 1, 1, 1, 1, 0, 0, 0]
    assert batch.batch["scores"].sum(-1).tolist() == fields["step_scores"].tolist()
    for key in ("old_log_probs", "ref_log_probs"):
        batch.batch[key] = torch.zeros_like(batch.batch["response_mask"][:, 1:], dtype=torch.float32)
    return compute_discounted_returns(batch, cfg.adv_estimator, cfg.step_reward_gamma)


def check_native_entry():
    import numpy as np
    import torch
    from hydra.core.global_hydra import GlobalHydra
    from roll.pipeline.agentic.agentic_config import AgenticConfig
    from roll.utils import import_utils, str_utils

    stub("roll.distributed.scheduler.initialize", init=lambda: None)
    stub("roll.distributed.scheduler.transfer_backend")
    stub("ray", ObjectRef=object)
    from roll.distributed.scheduler.protocol import DataProto
    from roll.pipeline.agentic.utils import agentic_compute_advantage, compute_response_level_rewards
    from roll.utils.functionals import compute_token_reward
    from roll.utils.kl_controller import FixedKLController

    stub_vl_dependencies()
    root = roll_launcher.resolve_roll_root()
    recipes = Path(roll_launcher.__file__).resolve().parents[1] / "recipes" / "roll"
    work = Path.cwd()
    (work / "config.json").write_text("{}")
    for name, estimator in (("rl_ppo.yaml", "gae"), ("rl.yaml", "grpo"),
                            ("rl_reinforce.yaml", "reinforce"),
                            ("rl_reinforce_plus_plus.yaml", "reinforce"), ("rl_gigpo.yaml", "gigpo")):
        recipe = yaml.safe_load((recipes / name).read_text())
        with (
            patch.dict(os.environ, ONEUSER_MODEL_PATH=str(work), ONEUSER_RUN_DIR=str(work / name),
                       ONEUSER_RL_STEPS="2"),
            patch.object(subprocess, "run") as launch,
        ):
            roll_launcher.launch_roll_rl(recipe, recipes)
        argv = launch.call_args.args[0][1:]
        assert Path(argv[0]) == root / "examples/start_agentic_pipeline.py"
        with (
            patch.dict(os.environ, launch.call_args.kwargs["env"]),
            patch.object(sys, "argv", argv),
            patch.object(str_utils, "print_pipeline_config") as parsed,
            patch.object(import_utils, "safe_import_class") as cluster,
        ):
            try:
                runpy.run_path(argv[0], run_name="__main__")
            finally:
                GlobalHydra.instance().clear()
        cluster.assert_called_once_with("roll.pipeline.agentic.agentic_pipeline.AgenticPipeline")
        cfg = parsed.call_args.args[0]
        assert isinstance(cfg, AgenticConfig) and cfg.adv_estimator == estimator
        assert cfg.use_critic == (estimator == "gae")
        if cfg.use_critic:
            assert cfg.critic.model_args.model_type == "trl"
            assert cfg.critic.model_args.model_name_or_path == str(work)
        envs = cfg.train_env_manager.env_configs[0]
        assert len(envs) == cfg.rollout_batch_size == 8
        assert all(e.env_type == "oneuser-env" for e in envs.values())
        workers = [cfg.actor_train, cfg.reference]
        if cfg.use_critic:
            workers.append(cfg.critic)
        for worker in workers:
            assert cfg.rollout_batch_size % (worker.infer_batch_size * len(worker.device_mapping)) == 0
        check_truncation(cfg)

        batch = gigpo_batch(cfg) if estimator == "gigpo" else DataProto.from_dict(
            tensors={
                "scores": torch.tensor([[0.], [1.], [3.], [4.]]),
                "attention_mask": torch.ones(4, 4, dtype=torch.long),
                "position_ids": torch.arange(4).repeat(4, 1),
                "response_mask": torch.tensor([[0, 0, 1, 1]] * 4, dtype=torch.bool),
                "old_log_probs": torch.zeros(4, 3),
                "ref_log_probs": torch.zeros(4, 3),
            },
            non_tensors={"traj_group_id": np.array(["a", "a", "b", "b"], dtype=object)},
        )
        if cfg.use_critic:
            batch.batch["values"] = torch.full((4, 3), 0.25)
        batch, _ = compute_response_level_rewards(batch, cfg)
        rewards = batch.batch["response_level_rewards"]
        if estimator == "grpo":
            torch.testing.assert_close(rewards[:2], rewards[2:])
        elif recipe["algorithm"] == "reinforce_plus_plus":
            assert cfg.enable_reference and cfg.use_kl_loss
            assert abs(rewards.mean()) < 1e-6 and abs(rewards.std() - 1) < 1e-5
            assert rewards[1] < 0 < rewards[2]
        elif estimator == "gigpo":
            for key in ("step_rewards_norm", "episode_rewards_norm"):
                assert batch.batch[key][0] > 0 > batch.batch[key][-1]
        elif estimator == "reinforce":
            torch.testing.assert_close(rewards, batch.batch["scores"].flatten())
        batch, _ = compute_token_reward(batch, cfg, FixedKLController(cfg.init_kl_coef))
        batch = agentic_compute_advantage(
            batch, cfg.gamma, cfg.lambd, cfg.adv_estimator, cfg.advantage_clip,
            cfg.whiten_advantages, cfg.whiten_rewards, pipeline_config=cfg,
        )
        assert torch.isfinite(batch.batch["returns"]).all()
        advantages = batch.batch["advantages"]
        assert torch.isfinite(advantages).all()
        if estimator == "gigpo":
            assert advantages[0].max() > 0 and advantages[-1].min() < 0
        else:
            assert advantages[1, -1] > advantages[0, -1]
        if recipe["algorithm"] == "reinforce_plus_plus":
            check_actor_kl(cfg, batch)
        assert (advantages[:, 0] == 0).all()
        if cfg.use_critic:
            assert not torch.equal(advantages[:, -1], rewards)

    opd_recipe = yaml.safe_load((recipes / "opd.yaml").read_text())
    with (
        patch.dict(os.environ, ONEUSER_MODEL_PATH=str(work), ONEUSER_RUN_DIR=str(work / "opd"),
                   ONEUSER_OPD_STEPS="2"),
        patch.object(subprocess, "run") as launch_opd,
    ):
        roll_launcher.launch_roll_opd(opd_recipe, recipes)
    opd_argv = launch_opd.call_args.args[0][1:]
    assert Path(opd_argv[0]) == root / "examples/start_onpolicy_distill_pipeline.py"


if __name__ == "__main__" and sys.argv[1:] == ["--cpu"]:
    check_native_entry()
