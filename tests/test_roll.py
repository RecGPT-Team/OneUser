from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import runpy
import tempfile
import unittest
from unittest.mock import patch

import yaml

from oneuser.cli import main as cli_main
from oneuser.training import (
    OneUserROLLEnv,
    export_teacher_examples,
    prepare_sft,
    roll_launcher,
    read_native_examples,
)

ROOT = Path(__file__).resolve().parents[1]
RECIPES = ROOT / "src/oneuser/recipes/roll"
REWARD_FACTORY = "oneuser.training.rewards:TaskGoalReward"


class RollTests(unittest.TestCase):
    def assert_trajectory(self, env: OneUserROLLEnv):
        env.eos_token = "<|im_end|>"
        for seed in (1, 2):
            observation, _ = env.reset(seed=seed)
            self.assertEqual(len(observation["image"]), 1)
            rewards = []
            for name, args in (
                ("click", {"x": 130, "y": 140}),
                ("save", {}),
                ("add_to_cart", {}),
                ("back", {}),
                ("end", {}),
            ):
                raw = json.dumps({"name": name, "arguments": args}) + env.eos_token
                _, reward, ended, truncated, info = env.step(raw)
                self.assertIsNone(info["rejected"])
                self.assertEqual(ended, name == "end")
                self.assertFalse(truncated)
                rewards.append(reward)
            self.assertEqual(rewards, [0.0, 0.0, 0.0, 1.0, 0.0])

    def test_scene_recipe(self):
        self.assert_trajectory(OneUserROLLEnv(RECIPES / "scene.yaml", REWARD_FACTORY))

    def test_rl_rejects_unavailable_or_conflicting_algorithms_before_launch(self):
        with patch.object(roll_launcher, "resolve_roll_root") as checkout:
            for name in ("rloo", "bogus", ""):
                with self.subTest(name=name), self.assertRaisesRegex(ValueError, "Unsupported RL"):
                    roll_launcher.launch_roll_rl({"algorithm": name}, RECIPES)
            with self.assertRaisesRegex(ValueError, "Conflicting"):
                roll_launcher.launch_roll_rl({"algorithm": "ppo", "adv_estimator": "grpo"}, RECIPES)
            with self.assertRaisesRegex(ValueError, "Conflicting"):
                roll_launcher.launch_roll_rl(
                    {"algorithm": "reinforce", "adv_estimator": "reinforce_plus_plus"}, RECIPES
                )
            for bad_reward in ("", "no_colon", "oneuser.training.rewards:NonExistentReward"):
                with self.subTest(reward=bad_reward), self.assertRaises((ValueError, AttributeError)):
                    roll_launcher.launch_roll_rl(
                        {"algorithm": "grpo", "reward_factory": bad_reward}, RECIPES
                    )
            checkout.assert_not_called()

    def test_rl_checkpoint_uses_exact_step_in_this_run(self):
        from oneuser.training.roll import _finish

        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            folder = run / "checkpoints"
            expected = folder / "20261208-120000" / "checkpoint-1"
            expected.mkdir(parents=True)
            (expected.parent / "checkpoint-2").mkdir()
            self.assertEqual(roll_launcher._rl_checkpoint(run, 1), expected)
            for role in ("critic", "pipeline"):
                (expected / role).mkdir()
                (expected / role / "test.pt").write_bytes(b"fixture")
            output = {"checkpoint": str(expected), "manifest": "oneuser.json"}
            with self.assertRaisesRegex(RuntimeError, "No nonempty checkpoint"):
                _finish(output, run, RECIPES / "rl_ppo.yaml", actor_only=True)
            self.assertFalse((run / "oneuser.json").exists())
            (folder / "20261208-120001" / "checkpoint-1").mkdir(parents=True)
            with self.assertRaisesRegex(RuntimeError, "Multiple"):
                roll_launcher._rl_checkpoint(run, 1)

    @unittest.skipUnless(importlib.util.find_spec("hydra"), "Requires Hydra")
    def test_native_rl_recipes(self):
        from hydra import compose, initialize_config_dir
        from omegaconf import OmegaConf

        def resolve(name):
            recipe = yaml.safe_load((RECIPES / name).read_text())
            path = roll_launcher._rl_pipeline(recipe, RECIPES)
            with initialize_config_dir(config_dir=str(path.parent), version_base=None):
                return OmegaConf.to_container(compose(config_name=path.stem), resolve=True)

        with patch.dict(os.environ, ONEUSER_MODEL_PATH="/worker/model",
                        ONEUSER_RUN_DIR="/worker/run", ONEUSER_RL_STEPS="2",
                        ONEUSER_SCENE=str(RECIPES / "scene.yaml")):
            ppo = resolve("rl_ppo.yaml")
            grpo = resolve("rl.yaml")
            reinforce = resolve("rl_reinforce.yaml")
            plus = resolve("rl_reinforce_plus_plus.yaml")
            gigpo = resolve("rl_gigpo.yaml")
        with patch.dict(os.environ, ONEUSER_MODEL_PATH="/worker/model",
                        ONEUSER_RUN_DIR="/worker/run", ONEUSER_RL_STEPS="2",
                        ONEUSER_SCENE=str(RECIPES / "scene.yaml"),
                        ONEUSER_REWARD_FACTORY="oneuser.training.rewards:AlignmentReward"):
            overridden = resolve("rl_ppo.yaml")
        self.assertEqual(
            overridden["custom_envs"]["OneUserEnv"]["env_config"]["reward_factory"],
            "oneuser.training.rewards:AlignmentReward",
        )

        self.assertEqual(ppo["adv_estimator"], "gae")
        self.assertEqual(ppo["critic"]["model_args"]["model_type"], "trl")
        self.assertEqual(ppo["critic"]["strategy_args"]["strategy_name"], "fsdp2_train")
        self.assertEqual(ppo["critic"]["device_mapping"], ppo["actor_train"]["device_mapping"])
        self.assertEqual(ppo["reward_normalization"], {"grouping": "batch", "method": "mean_std"})
        self.assertEqual(ppo["train_env_manager"]["group_size"], 1)
        self.assertEqual(grpo["adv_estimator"], "grpo")
        self.assertEqual(grpo["reward_normalization"], {"grouping": "traj_group_id", "method": "mean_std"})
        self.assertGreater(grpo["train_env_manager"]["group_size"], 1)
        self.assertEqual(reinforce["adv_estimator"], "reinforce")
        self.assertEqual(reinforce["reward_normalization"]["method"], "identity")
        self.assertEqual(plus["adv_estimator"], "reinforce")
        self.assertEqual(plus["reward_normalization"]["norm_mean_type"], "batch")
        self.assertEqual(plus["reward_normalization"]["norm_std_type"], "batch")
        self.assertTrue(plus["use_kl_loss"] and plus["dual_clip_loss"])
        self.assertEqual(plus["kl_loss_coef"], 0.001)
        self.assertFalse(plus["add_token_level_kl"] or plus["whiten_advantages"])
        self.assertEqual(plus["loss_agg_mode"], "seq-mean-token-mean")
        self.assertEqual((plus["reward_clip"], plus["advantage_clip"]), (10, 2.0))
        self.assertEqual(gigpo["adv_estimator"], "gigpo")
        self.assertEqual(gigpo["reward_normalization"], {"grouping": "traj_group_id", "method": "mean"})
        self.assertEqual(gigpo["step_reward_gamma"], 0.95)
        self.assertEqual(gigpo["custom_envs"]["OneUserEnv"]["env_manager_cls"],
                         "oneuser.training.roll_manager.OneUserVLStepEnvManager")
        for cfg in (grpo, reinforce, plus, gigpo):
            self.assertNotIn("critic", cfg)
        for cfg in (ppo, grpo, reinforce, plus, gigpo):
            train = cfg["train_env_manager"]
            self.assertEqual(sum(train["num_groups_partition"]), train["num_env_groups"])
            self.assertEqual(train["num_env_groups"] * train["group_size"], cfg["rollout_batch_size"])
            expected = dict(grpo["custom_envs"]["OneUserEnv"])
            if cfg is gigpo:
                expected["env_manager_cls"] = "oneuser.training.roll_manager.OneUserVLStepEnvManager"
            self.assertEqual(cfg["custom_envs"], {"OneUserEnv": expected, "OneUserValEnv": expected})
            for key in ("actor_infer", "actor_train", "max_steps"):
                self.assertEqual(cfg[key], grpo[key])

        with patch.dict(
            os.environ,
            ONEUSER_MODEL_PATH="/worker/model",
            ONEUSER_RUN_DIR="/worker/run",
            ONEUSER_RL_STEPS="2",
            ONEUSER_SCENE="/worker/train_scene.yaml",
            ONEUSER_VAL_SCENE="/worker/val_scene.yaml",
        ):
            split_grpo = resolve("rl.yaml")
            with initialize_config_dir(config_dir=str(RECIPES), version_base=None):
                opd_cfg = OmegaConf.to_container(compose(config_name="agentic_opd"), resolve=True)
        self.assertEqual(split_grpo["custom_envs"]["OneUserEnv"]["env_config"]["recipe"], "/worker/train_scene.yaml")
        self.assertEqual(split_grpo["custom_envs"]["OneUserValEnv"]["env_config"]["recipe"], "/worker/val_scene.yaml")
        self.assertEqual(opd_cfg["pure_opd_pipeline_type"], "agentic")
        self.assertEqual(opd_cfg["teacher"]["default"]["model_args"]["model_name_or_path"], "/worker/model")

    @unittest.skipUnless(importlib.util.find_spec("hydra"), "Requires Hydra")
    def test_custom_configs_cannot_drop_step_fields_or_reinforce_plus_plus_settings(self):
        for algorithm, wrong, right in (
            ("reinforce_plus_plus", "agentic_reinforce.yaml", "agentic_reinforce_plus_plus.yaml"),
            ("gigpo", "agentic_grpo.yaml", "agentic_gigpo.yaml"),
        ):
            with self.subTest(algorithm=algorithm):
                with self.assertRaises(ValueError):
                    roll_launcher._rl_pipeline({"algorithm": algorithm, "config": wrong}, RECIPES)
                cfg = {"algorithm": algorithm, "config": right}
                self.assertEqual(roll_launcher._rl_pipeline(cfg, RECIPES), RECIPES / right)
        with tempfile.TemporaryDirectory() as tmp:
            custom = Path(tmp) / "whole.yaml"
            custom.write_text("adv_estimator: gigpo\ncustom_envs: {}\n")
            with self.assertRaisesRegex(ValueError, "OneUserVLStepEnvManager"):
                roll_launcher._rl_pipeline({"algorithm": "gigpo", "config": custom}, RECIPES)
            custom.write_text(
                "adv_estimator: gigpo\n"
                "train_env_manager: {tags: [CustomBench]}\n"
                "custom_envs:\n"
                "  CustomBench:\n"
                "    env_manager_cls: oneuser.training.roll_manager.OneUserVLStepEnvManager\n"
            )
            self.assertEqual(
                roll_launcher._rl_pipeline({"algorithm": "gigpo", "config": custom}, RECIPES),
                custom.resolve(),
            )

    @unittest.skipUnless(importlib.util.find_spec("hydra"), "Requires Hydra")
    def test_custom_rl_config_cannot_silently_fall_back_to_grpo(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            custom = base / "custom.yaml"
            custom.write_text("adv_estimator: grpo\n")
            recipe = {"config": custom.name, "algorithm": "ppo"}
            with self.assertRaisesRegex(ValueError, "adv_estimator=gae"):
                roll_launcher._rl_pipeline(recipe, base)
            custom.write_text("adv_estimator: gae\n")
            with self.assertRaisesRegex(ValueError, "critic"):
                roll_launcher._rl_pipeline(recipe, base)
            custom.write_text("adv_estimator: gae\ncritic: {name: custom}\n")
            self.assertEqual(roll_launcher._rl_pipeline(recipe, base), custom.resolve())

    def test_multiturn_logged_dataset_runs_in_same_oneuser_roll_env_with_alignment_reward(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "multiturn_rl.yaml"
            cfg_path.write_text(
                "\n".join(
                    [
                        "dataset: logged",
                        f"data_path: {ROOT / 'src/oneuser/assets/multiturn_logs/sample_sessions.jsonl'}",
                        f"image_root: {ROOT / 'src/oneuser/assets/multiturn_logs'}",
                        "modality: gui",
                        "max_attempts: 6",
                    ]
                ),
                encoding="utf-8",
            )
            env = OneUserROLLEnv(cfg_path, "oneuser.training.rewards:AlignmentReward")
            obs, info = env.reset(seed=0)
            self.assertEqual(info["dataset"], "multiturn")
            self.assertEqual(len(obs["image"]), 1)
            _, reward, ended, truncated, step_info = env.step('{"action":{"type":"end"}}')
            self.assertTrue(ended)
            self.assertFalse(truncated)
            self.assertTrue(step_info["valid"])
            self.assertLess(reward, 0.0)

    @unittest.skipUnless(
        importlib.util.find_spec("gem") and importlib.util.find_spec("hydra"),
        "Requires ROLL's GEM and Hydra packages",
    )
    def test_roll_hydra_to_gem(self):
        import gem
        from hydra import compose, initialize_config_dir
        from omegaconf import OmegaConf
        from oneuser.training.roll_env import register_oneuser_env

        with patch.dict(
            os.environ,
            ONEUSER_MODEL_PATH="/worker/model",
            ONEUSER_RUN_DIR="/worker/run",
            ONEUSER_RL_STEPS="2",
            ONEUSER_SCENE=str(RECIPES / "scene.yaml"),
        ):
            with initialize_config_dir(
                config_dir=str(RECIPES.resolve()), version_base=None
            ):
                cfg = OmegaConf.to_container(
                    compose(config_name="agentic_grpo"), resolve=True
                )
        self.assertEqual(cfg["max_steps"], 2)
        scene = cfg["custom_envs"][cfg["train_env_manager"]["tags"][0]]
        register_oneuser_env()
        self.assert_trajectory(gem.make(scene["env_type"], **scene["env_config"]))

    def test_opd_steps_match_pipeline_and_checkpoint(self):
        recipe = yaml.safe_load((RECIPES / "opd.yaml").read_text())
        for settings, steps in (
            ({"ONEUSER_OPD_STEPS": "2"}, 2),
            ({"ONEUSER_RL_STEPS": "5"}, 5),
            ({"ONEUSER_OPD_STEPS": "7", "ONEUSER_RL_STEPS": "7"}, 7),
        ):
            with self.subTest(settings=settings), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp).resolve()
                (root / "examples").mkdir()
                (root / "examples/start_onpolicy_distill_pipeline.py").touch()
                settings["ONEUSER_ROLL_ROOT"] = str(root)
                run = root / "run"
                ts_ckpt = run / "checkpoints" / "20261216-120000" / f"checkpoint-{steps - 1}"

                def fake_launch(*args, **kwargs):
                    if steps == 7:
                        ts_ckpt.mkdir(parents=True)

                with (
                    patch.dict(os.environ, settings, clear=True),
                    patch.object(roll_launcher, "runtime_paths", return_value=(root / "model", run)),
                    patch.object(roll_launcher.subprocess, "run", side_effect=fake_launch) as launch,
                ):
                    result = roll_launcher.launch_roll_opd(recipe, RECIPES)
                    self.assertEqual(dict(os.environ), settings)
                launch.assert_called_once()
                child = launch.call_args.kwargs["env"]
                self.assertEqual(child["ONEUSER_OPD_STEPS"], str(steps))
                self.assertEqual(child["ONEUSER_RL_STEPS"], str(steps))
                expected_ckpt = ts_ckpt if steps == 7 else run / "checkpoints" / f"checkpoint-{steps - 1}"
                self.assertEqual(Path(result["checkpoint"]), expected_ckpt)
                if importlib.util.find_spec("omegaconf"):
                    from omegaconf import OmegaConf

                    with patch.dict(os.environ, child, clear=True):
                        pipeline = OmegaConf.load(RECIPES / recipe["config"])
                        self.assertEqual(pipeline.max_steps, steps)

    def test_distinct_val_scene_and_teacher_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            train_scene = base / "train_scene.yaml"
            val_scene = base / "val_scene.yaml"
            train_scene.write_text("mode: rollout\n", encoding="utf-8")
            val_scene.write_text("mode: rollout\n", encoding="utf-8")
            model = base / "model"
            teacher = base / "teacher"
            model.mkdir()
            teacher.mkdir()
            (model / "config.json").write_text("{}", encoding="utf-8")
            (teacher / "config.json").write_text("{}", encoding="utf-8")
            roll_root = base / "ROLL"
            (roll_root / "examples").mkdir(parents=True)
            (roll_root / "examples/start_agentic_pipeline.py").touch()
            (roll_root / "examples/start_onpolicy_distill_pipeline.py").touch()
            (base / "agentic_opd.yaml").write_text((RECIPES / "agentic_opd.yaml").read_text(), encoding="utf-8")

            with (
                patch.object(roll_launcher, "resolve_roll_root", return_value=roll_root),
                patch.dict(
                    os.environ,
                    ONEUSER_MODEL_PATH=str(model),
                    ONEUSER_RUN_DIR=str(base / "run_rl"),
                    ONEUSER_RL_STEPS="3",
                ),
            ):
                with self.assertRaisesRegex(ValueError, "separate validation scene"):
                    roll_launcher.launch_roll_rl(
                        {"algorithm": "grpo", "scene": "train_scene.yaml", "val_scene": "train_scene.yaml"},
                        base,
                    )
                with patch.object(roll_launcher.subprocess, "run") as launch_rl:
                    roll_launcher.launch_roll_rl(
                        {"algorithm": "grpo", "scene": "train_scene.yaml", "val_scene": "val_scene.yaml"},
                        base,
                    )
                rl_env = launch_rl.call_args.kwargs["env"]
                self.assertEqual(rl_env["ONEUSER_SCENE"], str(train_scene))
                self.assertEqual(rl_env["ONEUSER_VAL_SCENE"], str(val_scene))

            with (
                patch.object(roll_launcher, "resolve_roll_root", return_value=roll_root),
                patch.dict(
                    os.environ,
                    ONEUSER_MODEL_PATH=str(model),
                    ONEUSER_TEACHER_MODEL_PATH=str(base / "missing_teacher"),
                    ONEUSER_RUN_DIR=str(base / "run_opd_bad"),
                    ONEUSER_OPD_STEPS="3",
                ),
            ):
                with self.assertRaisesRegex(ValueError, "teacher model config"):
                    roll_launcher.launch_roll_opd(
                        {"config": "agentic_opd.yaml", "scene": "train_scene.yaml"},
                        base,
                    )

            with (
                patch.object(roll_launcher, "resolve_roll_root", return_value=roll_root),
                patch.dict(
                    os.environ,
                    ONEUSER_MODEL_PATH=str(model),
                    ONEUSER_TEACHER_MODEL_PATH=str(teacher),
                    ONEUSER_RUN_DIR=str(base / "run_opd_ok"),
                    ONEUSER_OPD_STEPS="3",
                ),
                patch.object(roll_launcher.subprocess, "run") as launch_opd,
            ):
                roll_launcher.launch_roll_opd(
                    {"config": "agentic_opd.yaml", "scene": "train_scene.yaml", "val_scene": "val_scene.yaml"},
                    base,
                )
            opd_env = launch_opd.call_args.kwargs["env"]
            self.assertEqual(opd_env["ONEUSER_TEACHER_MODEL_PATH"], str(teacher))
            self.assertEqual(opd_env["ONEUSER_VAL_SCENE"], str(val_scene))

    def test_opd_rejects_conflicting_or_insufficient_steps_before_launch(self):
        recipe = yaml.safe_load((RECIPES / "opd.yaml").read_text())
        for settings, message in (
            ({"ONEUSER_OPD_STEPS": "2", "ONEUSER_RL_STEPS": "3"}, "Conflicting"),
            ({"ONEUSER_OPD_STEPS": "1"}, "at least 2"),
            ({"ONEUSER_RL_STEPS": "1"}, "at least 2"),
            ({}, "at least 2"),
        ):
            with (
                self.subTest(settings=settings),
                patch.dict(os.environ, settings, clear=True),
                patch.object(roll_launcher.subprocess, "run") as launch,
            ):
                with self.assertRaisesRegex(ValueError, message):
                    roll_launcher.launch_roll_opd(recipe, RECIPES)
                launch.assert_not_called()
                self.assertEqual(dict(os.environ), settings)

    def test_sft_rl_and_opd_launch_commands(self):
        from oneuser.training import roll

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            model = base / "model"
            model.mkdir()
            (model / "config.json").write_text('{"model_type":"qwen2_vl"}')
            roll_root = base / "ROLL"
            entry_rl = roll_root / "examples/start_agentic_pipeline.py"
            entry_opd = roll_root / "examples/start_onpolicy_distill_pipeline.py"
            entry_rl.parent.mkdir(parents=True)
            entry_rl.touch()
            entry_opd.touch()

            for idx, (algo, pipeline) in enumerate((
                ("ppo", "agentic_ppo"),
                ("gae", "agentic_ppo"),
                ("grpo", "agentic_grpo"),
                ("reinforce", "agentic_reinforce"),
                ("reinforce_plus_plus", "agentic_reinforce_plus_plus"),
                ("gigpo", "agentic_gigpo"),
            )):
                with (
                    patch.dict(
                        os.environ,
                        ONEUSER_MODEL_PATH=str(model),
                        ONEUSER_ROLL_ROOT=str(roll_root),
                        ONEUSER_RUN_DIR=str(base / f"run_rl_{idx}"),
                        ONEUSER_RL_STEPS="2",
                    ),
                    patch.object(roll_launcher.subprocess, "run") as launch_rl,
                ):
                    roll_launcher.launch_roll_rl(
                        {
                            "config": "agentic_rl.yaml",
                            "scene": "scene.yaml",
                            "algorithm": algo,
                        },
                        RECIPES,
                    )
                launch_rl.assert_called_once()
                rl_cmd = launch_rl.call_args.args[0]
                self.assertEqual(Path(rl_cmd[1]), entry_rl)
                self.assertEqual(rl_cmd[2:], [
                    "--config_path", os.path.relpath(RECIPES, entry_rl.parent),
                    "--config_name", pipeline,
                ])
                self.assertTrue((RECIPES / f"{pipeline}.yaml").is_file())
                self.assertEqual(launch_rl.call_args.kwargs["env"]["ONEUSER_SCENE"],
                                 str(RECIPES / "scene.yaml"))
                self.assertEqual(launch_rl.call_args.kwargs["env"]["ONEUSER_REWARD_FACTORY"],
                                 REWARD_FACTORY)

            plugin_py = base / "custom_reward.py"
            plugin_py.write_text("class MyReward:\n    def __call__(self, b, s): return 0.0\n", encoding="utf-8")
            for idx_r, (raw_rf, expected_rf) in enumerate((
                ("oneuser.training.rewards:AlignmentReward", "oneuser.training.rewards:AlignmentReward"),
                ("custom_reward.py:MyReward", f"{plugin_py}:MyReward"),
            )):
                with (
                    patch.dict(
                        os.environ,
                        ONEUSER_MODEL_PATH=str(model),
                        ONEUSER_RUN_DIR=str(base / f"run_rf_{idx_r}"),
                        ONEUSER_RL_STEPS="2",
                    ),
                    patch.object(roll_launcher, "resolve_roll_root", return_value=roll_root),
                    patch.object(roll_launcher.subprocess, "run") as launch_rf,
                ):
                    roll_launcher.launch_roll_rl(
                        {
                            "scene": str(RECIPES / "scene.yaml"),
                            "algorithm": "gigpo",
                            "reward_factory": raw_rf,
                        },
                        base,
                    )
                self.assertEqual(
                    launch_rf.call_args.kwargs["env"]["ONEUSER_REWARD_FACTORY"], expected_rf
                )

            with (
                patch.dict(
                    os.environ,
                    ONEUSER_MODEL_PATH=str(model),
                    ONEUSER_RUN_DIR=str(base / "run_opd"),
                    ONEUSER_OPD_STEPS="2",
                    ONEUSER_RL_STEPS="2",
                ),
                patch.object(roll_launcher, "resolve_roll_root", return_value=roll_root),
                patch.object(roll_launcher.subprocess, "run") as launch_opd,
                patch.object(roll, "_finish"),
            ):
                roll.RollTrainer().fit_opd(recipe=RECIPES / "opd.yaml")
            opd_cmd = launch_opd.call_args.args[0]
            self.assertEqual(Path(opd_cmd[1]), entry_opd)
            self.assertEqual(
                launch_opd.call_args.kwargs["env"]["ONEUSER_OPD_OBJECTIVE"], "gkd"
            )

            from oneuser.training import sft as sft_mod

            with (
                patch.dict(
                    os.environ,
                    ONEUSER_MODEL_PATH=str(model),
                    ONEUSER_RUN_DIR=str(base / "run_sft"),
                ),
                patch.object(sft_mod, "prepare_sft", return_value=base / "run_sft/dataset"),
                patch.object(sft_mod.subprocess, "run") as launch_sft,
                patch.object(sft_mod, "_finish_sft"),
            ):
                roll.RollTrainer().fit_sft([], recipe=RECIPES / "sft.yaml")
            cmd = launch_sft.call_args.args[0]
            self.assertIn("llamafactory.cli", cmd)
            generated_cfg = yaml.safe_load((base / "run_sft/llamafactory_sft.yaml").read_text())
            self.assertIs(generated_cfg["train_on_prompt"], False)
            self.assertTrue(generated_cfg["freeze_vision_tower"])

    def test_roll_root_and_missing_launchers(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, ONEUSER_RL_STEPS="2", clear=True),
            patch.object(roll_launcher.subprocess, "run") as launch,
        ):
            root = Path(tmp).resolve()
            with self.assertRaisesRegex(ValueError, "ONEUSER_ROLL_ROOT"):
                roll_launcher.resolve_roll_root()
            os.environ["ONEUSER_ROLL_ROOT"] = str(root / "absent")
            with self.assertRaises(NotADirectoryError):
                roll_launcher.resolve_roll_root()
            self.assertEqual(roll_launcher.resolve_roll_root(root), root)
            os.environ["ONEUSER_ROLL_ROOT"] = str(root)
            with self.assertRaisesRegex(FileNotFoundError, "start_agentic_pipeline"):
                roll_launcher.launch_roll_rl({}, RECIPES)
            with self.assertRaisesRegex(FileNotFoundError, "start_onpolicy_distill_pipeline"):
                roll_launcher.launch_roll_opd({}, RECIPES)
            launch.assert_not_called()

    def test_opd_uses_custom_launcher_without_default_entries(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, ONEUSER_OPD_STEPS="2", clear=True),
            patch.object(roll_launcher.subprocess, "run") as launch,
        ):
            root = Path(tmp).resolve()
            entry = root / "custom_opd.py"
            recipe = dict(roll_root=root, launcher=entry.name, config="agentic_opd.yaml", scene="scene.yaml")
            with self.assertRaisesRegex(FileNotFoundError, "custom_opd"):
                roll_launcher.launch_roll_opd(recipe, RECIPES)
            entry.touch()
            with patch.object(roll_launcher, "runtime_paths", return_value=(root, root / "run")):
                roll_launcher.launch_roll_opd(recipe, RECIPES)
            launch.assert_called_once()
            self.assertEqual(Path(launch.call_args.args[0][1]), entry)

    def test_minimal_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg_file = Path(tmp) / "run_demo.yaml"
            out_dir = Path(tmp) / "cli_out"
            cfg_file.write_text(
                f"mode: rollout\nmodality: text\noutput_dir: {out_dir}\n",
                encoding="utf-8",
            )
            cli_main(["run", str(cfg_file)])
            self.assertTrue((out_dir / "run.json").is_file())

    def test_teacher_export_and_sft_preparation(self):
        sample = runpy.run_path(str(ROOT / "examples/export_teacher.py"))
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            trace = dest / "samples.jsonl"
            sample["main"](RECIPES / "scene.yaml", trace)
            data = prepare_sft(
                read_native_examples(trace, dataset="catalog", revision="1"),
                dest / "data",
            )
            rows = [
                json.loads(s) for s in (data / "train.jsonl").read_text().splitlines()
            ]
            self.assertEqual(
                [json.loads(r["conversations"][-1]["content"])["action"]["name"] for r in rows],
                ["click", "save", "add_to_cart", "back", "end"],
            )
            for row in rows:
                self.assertEqual(len(row["images"]), 1)
                self.assertTrue((data / row["images"][0]).is_file())

            mt_trace = dest / "mt_teacher.jsonl"
            export_teacher_examples(
                ROOT / "src/oneuser/recipes/sft/teacher.json", mt_trace
            )
            mt_data = prepare_sft(
                read_native_examples(mt_trace, dataset="multiturn", revision="1"),
                dest / "mt_sft",
            )
            mt_rows = [
                json.loads(s) for s in (mt_data / "train.jsonl").read_text().splitlines()
            ]
            self.assertEqual([len(r["images"]) for r in mt_rows], [1, 2])
