from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import yaml

from oneuser.cli import main
from oneuser.training import optd


class MinimalOPTD(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        self.recipe = self.root / "optd_minimal.yaml"
        self.settings = {
            "model": "sta-checkpoint-600",
            "data": "sft_train.jsonl",
            "anchors": "intent_anchors.jsonl",
            "image_root": "images",
            "output_dir": "run",
        }

    def write_recipe(self, settings=None):
        self.recipe.write_text(yaml.safe_dump(self.settings if settings is None else settings, sort_keys=False))

    def expected_argv(self, settings):
        argv = [sys.executable, str(optd._MINIMAL_SCRIPT)]
        for key, value in settings.items():
            flag = "--" + key.replace("_", "-")
            if key in optd._MINIMAL_PATH_FIELDS:
                value = (self.root / Path(value)).resolve()
            if isinstance(value, bool):
                argv.append(flag if value else "--no-" + key.replace("_", "-"))
            else:
                argv.extend((flag, str(value)))
        return argv

    def test_launcher_builds_script_argv_with_resolved_paths(self):
        self.write_recipe()
        with patch.object(optd.subprocess, "run") as run:
            optd.launch_optd_minimal(self.recipe)
        run.assert_called_once_with(self.expected_argv(self.settings), check=True)

    def test_recipe_overrides_and_boolean_flag(self):
        settings = dict(self.settings, max_steps=4, gradient_checkpointing=False, dtype="fp32")
        self.write_recipe(settings)
        with patch.object(optd.subprocess, "run") as run:
            optd.launch_optd_minimal(self.recipe)
        argv = run.call_args.args[0]
        self.assertEqual(argv, self.expected_argv(settings))
        self.assertIn("--no-gradient-checkpointing", argv)

    def test_reject_unknown_and_missing_fields(self):
        self.write_recipe(dict(self.settings, unexpected=1))
        with patch.object(optd.subprocess, "run") as run:
            with self.assertRaisesRegex(ValueError, "unexpected"):
                optd.launch_optd_minimal(self.recipe)
            run.assert_not_called()
        for key in ("model", "data", "anchors", "output_dir"):
            settings = dict(self.settings)
            settings.pop(key)
            self.write_recipe(settings)
            with self.assertRaisesRegex(ValueError, key):
                optd.launch_optd_minimal(self.recipe)

    def test_cli_dispatches_yaml_recipe_to_minimal_script(self):
        self.write_recipe()
        config = self.root / "optd.yaml"
        config.write_text(f"mode: train_optd\ntraining_recipe: {self.recipe.name}\n")
        with (
            patch.object(optd.subprocess, "run") as run,
            redirect_stdout(StringIO()) as output,
        ):
            main(["run", str(config)])
        run.assert_called_once_with(self.expected_argv(self.settings), check=True)
        self.assertEqual(output.getvalue(), "")

    def test_default_recipe_reports_missing_inputs_then_launches_when_ready(self):
        self.write_recipe()
        config = self.root / "optd.yaml"
        config.write_text("mode: train_optd\n")
        with (
            patch.object(optd, "_DEFAULT_RECIPE", self.recipe),
            patch.object(optd.subprocess, "run") as run,
            redirect_stdout(StringIO()) as output,
        ):
            main(["run", str(config)])
            run.assert_not_called()
            self.assertIn("OPTD not started", output.getvalue())
            for key in ("model", "image_root"):
                (self.root / self.settings[key]).mkdir()
            for key in ("data", "anchors"):
                (self.root / self.settings[key]).touch()
            main(["run", str(config)])
            run.assert_called_once_with(self.expected_argv(self.settings), check=True)

    def test_public_example_wiring(self):
        from oneuser.config import load_config

        example = Path(__file__).resolve().parents[1] / "examples/training/optd.yaml"
        cfg = load_config(example)
        self.assertEqual(cfg.mode, "train_optd")
        self.assertEqual(cfg.training_recipe, example.parent / "optd_minimal.yaml")
        settings = yaml.safe_load(cfg.training_recipe.read_text())
        self.assertTrue({"model", "data", "anchors", "output_dir"} <= set(settings))
        self.assertTrue(set(settings) <= optd._MINIMAL_FIELDS)
