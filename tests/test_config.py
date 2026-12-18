from hashlib import sha256
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import yaml

from oneuser import assemble, load_config
from oneuser.config import config_manifest


class ConfigTests(unittest.TestCase):
    def test_paths_resolve_from_the_recipe_directory(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            recipe = root / "recipes" / "score.yaml"
            recipe.parent.mkdir()
            references = root / "references.jsonl"
            recipe.write_text(
                yaml.safe_dump(
                    {
                        "mode": "evaluate",
                        "traces_path": "../traces.jsonl",
                        "references_path": str(references),
                        "output_dir": "scores",
                    }
                ),
                encoding="utf-8",
            )

            cfg = load_config(recipe)
            self.assertEqual(cfg.traces_path, root / "traces.jsonl")
            self.assertEqual(cfg.references_path, references)
            self.assertEqual(cfg.output_dir, recipe.parent / "scores")

    def test_recipe_cannot_override_its_base_directory(self):
        with TemporaryDirectory() as tmp:
            recipe = Path(tmp) / "scene.yaml"
            recipe.write_text("base_dir: ..\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_config(recipe)

    def test_same_named_plugins_keep_their_own_behavior_and_source_digest(self):
        original_path = sys.path.copy()
        with (
            TemporaryDirectory() as tmp,
            patch.dict(sys.modules),
            patch.object(sys, "path", original_path.copy()),
        ):
            modules = []
            for capacity in (1, 4):
                folder = Path(tmp) / f"window-{capacity}"
                folder.mkdir()
                plugin = folder / "memory.py"
                plugin.write_text(
                    "from oneuser import RecentMemory\n"
                    "class Window(RecentMemory):\n"
                    "    def __init__(self):\n"
                    f"        super().__init__(capacity={capacity})\n",
                    encoding="utf-8",
                )
                recipe = folder / "scene.yaml"
                recipe.write_text("memory_factory: memory.py:Window\n", encoding="utf-8")
                cfg = load_config(recipe)
                simulator, _ = assemble(cfg)
                modules.append(type(simulator.memory).__module__)
                self.assertEqual(simulator.memory.capacity, capacity)
                digests = config_manifest(cfg)["component_sha256"]
                self.assertEqual(
                    digests[cfg.memory_factory], sha256(plugin.read_bytes()).hexdigest()
                )

            self.assertNotEqual(modules[0], modules[1])
            self.assertEqual(sys.path, original_path)
