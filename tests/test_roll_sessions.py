import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from oneuser.training.roll_env import OneUserROLLEnv


class RollSessionTests(unittest.TestCase):
    def test_new_environment_reloads_edited_recipe(self):
        with TemporaryDirectory() as tmp:
            recipe = Path(tmp) / "scene.yaml"
            for name in ("train", "val"):
                recipe.write_text(f"session_key: [demo, v1, {name}]\n", encoding="utf-8")
                _, info = OneUserROLLEnv(recipe).reset()
                self.assertEqual(info["session_id"], name)

    def test_new_environment_reloads_replaced_data_at_same_path(self):
        with TemporaryDirectory() as tmp:
            recipe = Path(tmp) / "scene.yaml"
            recipe.write_text(
                "dataset: multiturn\ndata_path: sessions.jsonl\n", encoding="utf-8"
            )
            data = recipe.with_name("sessions.jsonl")
            for name in ("first", "other"):
                row = {
                    "session_id": name,
                    "feed_catalog": [{"item_id": "cup", "item_title": "Cup"}],
                    "trajectory": [{"action": "end", "visible_items": ["cup"]}],
                }
                data.write_text(json.dumps(row) + "\n", encoding="utf-8")
                _, info = OneUserROLLEnv(recipe).reset()
                self.assertEqual(info["session_id"], name)
