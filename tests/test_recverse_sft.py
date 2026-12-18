import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import yaml

from oneuser.training import SFTExample, recverse_sft, sft
from oneuser.types import Block, Message


RECIPE = Path(__file__).resolve().parents[1] / "src/oneuser/recipes/sft/recverse.yaml"


def example(name):
    return SFTExample(
        ("catalog", "1", name), 1, (Message("user", (Block("text", name),)),), "ok"
    )


class RecVerseSFT(unittest.TestCase):
    def test_save_stops_each_rank_without_shortening_schedule(self):
        callbacks = []
        state = NS(global_step=0, max_steps=2270)
        control = NS(should_training_stop=False)
        args = NS(
            world_size=16,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=16,
            num_train_epochs=10,
            eval_steps=200,
            save_steps=600,
            seed=42,
        )

        def train():
            callback = callbacks[-1]()
            state.global_step = 0
            callback.on_train_begin(args, state, control)
            state.global_step = step
            callback.on_save(args, state, control)

        modules = {
            "torch": NS(
                cuda=NS(device_count=lambda: 1, is_bf16_supported=lambda: True)
            ),
            "llamafactory.cli": NS(main=train),
            "llamafactory.extras.misc": NS(
                is_env_enabled=lambda key: False, use_ray=lambda: False
            ),
            "transformers.trainer": NS(DEFAULT_CALLBACKS=callbacks),
            "transformers.trainer_callback": NS(TrainerCallback=object),
        }
        with patch.dict(sys.modules, modules):
            step = 600
            for rank in (0, 15):
                state.is_world_process_zero = rank == 0
                control.should_training_stop = False
                recverse_sft.main()
                self.assertTrue(control.should_training_stop)
                self.assertEqual(callbacks, [])
            step = 200
            with self.assertRaisesRegex(RuntimeError, "first RecVerse checkpoint"):
                recverse_sft.main()
            self.assertEqual(callbacks, [])
            state.max_steps = 600
            with self.assertRaisesRegex(RuntimeError, "schedule"):
                recverse_sft.main()

    def test_rank_zero_checks_final_state_and_checkpoint(self):
        with TemporaryDirectory() as temp:
            model = Path(temp).resolve()
            (model / "config.json").write_text("{}")

            def launch(command, **kwargs):
                self.assertEqual(Path(command[1]).name, "recverse_sft.py")
                self.assertEqual(command[2], "train")
                cfg = yaml.safe_load(Path(command[3]).read_text())
                self.assertNotIn("max_steps", cfg)
                self.assertEqual(
                    (cfg["num_train_epochs"], cfg["save_steps"], cfg["eval_steps"]),
                    (10, 600, 200),
                )
                self.assertEqual(cfg["preprocessing_num_workers"], 4)
                self.assertFalse(
                    json.loads(Path(cfg["deepspeed"]).read_text())["zero_optimization"][
                        "overlap_comm"
                    ]
                )
                checkpoint = run / "model/checkpoint-600"
                checkpoint.mkdir(parents=True)
                (checkpoint / "model.safetensors").write_bytes(b"weights")
                (checkpoint / "trainer_state.json").write_text('{"global_step":600}')
                (checkpoint.parent / "trainer_state.json").write_text(
                    json.dumps({"global_step": last, "max_steps": 2270})
                )

            for last in (600, 800):
                run = model / str(last)
                with (
                    patch.dict(
                        os.environ,
                        ONEUSER_MODEL_PATH=str(model),
                        ONEUSER_RUN_DIR=str(run),
                        RANK="0",
                        LOCAL_RANK="0",
                        WORLD_SIZE="16",
                        MASTER_ADDR="localhost",
                        MASTER_PORT="29300",
                    ),
                    patch.object(sft.subprocess, "run", side_effect=launch),
                ):

                    def fit():
                        return sft.LlamaFactoryTrainer().fit_sft(
                            [example("train")],
                            validation_examples=[example("val")],
                            recipe=RECIPE,
                        )

                    if last == 600:
                        self.assertEqual(fit().run_manifest, run / "oneuser.json")
                    else:
                        with self.assertRaisesRegex(RuntimeError, "must stop"):
                            fit()
                        self.assertFalse((run / "oneuser.json").exists())
