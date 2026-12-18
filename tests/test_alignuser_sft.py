import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import yaml

from oneuser.training import LlamaFactoryTrainer, RollTrainer, SFTExample, prepare_sft
from oneuser.training import sft as sft_mod
from oneuser.types import Block, Message

ROOT = Path(__file__).resolve().parents[1]
CANONICAL_SFT_DIR = ROOT / "src/oneuser/recipes/sft"
RECIPE = CANONICAL_SFT_DIR / "alignuser.yaml"


def example(session: str) -> SFTExample:
    return SFTExample(
        ("userarena", "v5", session),
        10,
        (Message("user", (Block("text", "profile\nobservation " + session),)),),
        '{"action": {"type":"end"}, "rationale":"done"}',
    )


class AlignUserSFT(unittest.TestCase):
    def test_separate_validation_does_not_enter_training(self):
        with TemporaryDirectory() as folder:
            path = prepare_sft(
                [example("train")],
                Path(folder) / "dataset",
                validation_examples=[example("val")],
            )
            names = json.loads((path / "dataset_info.json").read_text())
            self.assertEqual(set(names), {"oneuser_train", "oneuser_val"})
            for split in ("train", "val"):
                dataset = names["oneuser_" + split]
                row = json.loads((path / dataset["file_name"]).read_text())
                self.assertEqual(row["images"], [])
                self.assertEqual(row["system"], "")
                self.assertEqual(row["step"], 10)
                self.assertEqual(row["session_key"], ["userarena", "v5", split])
                self.assertEqual(
                    row["conversations"],
                    [
                        {"role": "user", "content": "profile\nobservation " + split},
                        {"role": "assistant", "content": example(split).response},
                    ],
                )

    def test_empty_validation_does_not_publish(self):
        with TemporaryDirectory() as folder:
            dst = Path(folder) / "dataset"
            with self.assertRaises(ValueError):
                prepare_sft([example("train")], dst, validation_examples=[])
            self.assertFalse(dst.exists())

    def test_platform_rank_uses_existing_process_group_and_llamafactory_cli(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "config.json").write_text('{"model_type":"qwen3_5"}')
            with (
                patch.dict(
                    os.environ,
                    ONEUSER_MODEL_PATH=str(root),
                    ONEUSER_RUN_DIR=str(root / "run"),
                    RANK="15",
                    LOCAL_RANK="0",
                    WORLD_SIZE="16",
                    MASTER_ADDR="localhost",
                    MASTER_PORT="29300",
                ),
                patch.object(sft_mod.subprocess, "run") as launch,
            ):
                trainer = RollTrainer()
                self.assertIsInstance(LlamaFactoryTrainer(), LlamaFactoryTrainer)
                with self.assertRaisesRegex(ValueError, "Validation data"):
                    trainer.fit_sft([example("train")], recipe=RECIPE)
                with patch.dict(os.environ, WORLD_SIZE="1"):
                    with self.assertRaisesRegex(ValueError, "process group"):
                        trainer.fit_sft(
                            [example("train")],
                            recipe=RECIPE,
                            validation_examples=[example("val")],
                        )
                launch.assert_not_called()
                result = trainer.fit_sft(
                    [example("train")],
                    recipe=RECIPE,
                    validation_examples=[example("val")],
                )
                self.assertIsNone(result)
                command = launch.call_args.args[0]
                self.assertEqual(command[1:4], ["-m", "llamafactory.cli", "train"])
                rendered = yaml.safe_load(Path(command[4]).read_text())
                self.assertNotIn("max_steps", rendered)
                self.assertEqual(rendered["num_train_epochs"], 10)
                self.assertEqual(rendered["template"], "qwen3_5")
                self.assertEqual(rendered["dataset"], "oneuser_train")
                self.assertEqual(rendered["eval_dataset"], "oneuser_val")
                self.assertIs(rendered["do_eval"], True)
                self.assertIs(rendered["train_on_prompt"], False)
                self.assertIs(rendered["mask_history"], False)
                self.assertEqual(rendered["per_device_train_batch_size"], 2)
                self.assertEqual(rendered["gradient_accumulation_steps"], 2)
                self.assertEqual(rendered["eval_steps"], 50)
                self.assertEqual(rendered["save_steps"], 200)
                self.assertEqual(rendered["cutoff_len"], 8192)
                self.assertEqual(rendered["learning_rate"], 2e-7)
                self.assertTrue(Path(rendered["deepspeed"]).is_file())
                self.assertFalse((root / "run/oneuser.json").exists())

            run0 = root / "run0"
            ckpt = run0 / "model/checkpoint-9090"

            def fake_rank0(*args, **kwargs):
                ckpt.mkdir(parents=True, exist_ok=True)
                (ckpt / "model.safetensors").write_bytes(b"weights")
                (ckpt / "trainer_state.json").write_text('{"global_step": 9090}')

            with (
                patch.dict(
                    os.environ,
                    ONEUSER_MODEL_PATH=str(root),
                    ONEUSER_RUN_DIR=str(run0),
                    RANK="0",
                    LOCAL_RANK="0",
                    WORLD_SIZE="16",
                    MASTER_ADDR="localhost",
                    MASTER_PORT="29300",
                ),
                patch.object(sft_mod.subprocess, "run", side_effect=fake_rank0),
            ):
                res0 = LlamaFactoryTrainer().fit_sft(
                    [example("train")],
                    recipe=RECIPE,
                    validation_examples=[example("val")],
                )
            self.assertIsNotNone(res0)
            manifest = json.loads((run0 / "oneuser.json").read_text())
            self.assertEqual(manifest["backend"], "llamafactory")
            self.assertEqual(Path(manifest["checkpoint"]), ckpt.resolve())

    def test_canonical_three_sft_recipes(self):
        for name, expected_batch, expected_cutoff, expected_freeze, expected_step in (
            ("alignuser.yaml", (2, 2), 8192, True, 9090),
            ("sta.yaml", (1, 16), 32768, False, 2270),
            ("recverse.yaml", (1, 16), 32768, False, 600),
        ):
            with self.subTest(recipe=name):
                cfg = yaml.safe_load((CANONICAL_SFT_DIR / name).read_text())
                self.assertEqual(cfg["backend"], "llamafactory")
                self.assertEqual(cfg["platform_world_size"], 16)
                self.assertEqual(cfg["expected_final_step"], expected_step)
                lf = cfg["llamafactory_args"]
                self.assertEqual(
                    (lf["per_device_train_batch_size"], lf["gradient_accumulation_steps"]),
                    expected_batch,
                )
                self.assertEqual(lf["cutoff_len"], expected_cutoff)
                self.assertIs(lf["freeze_vision_tower"], expected_freeze)
                self.assertTrue((CANONICAL_SFT_DIR / lf["deepspeed"]).is_file())
