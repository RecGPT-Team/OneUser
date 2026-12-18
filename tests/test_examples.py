import doctest
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


ROOT = Path(__file__).resolve().parents[1]


def load_tests(loader, tests, pattern):
    tests.addTests(
        doctest.DocFileSuite(
            str(ROOT / "docs/python-api.md"), module_relative=False, encoding="utf-8"
        )
    )
    return tests


class MemoryComparisonTests(unittest.TestCase):
    def test_memory_is_the_only_changed_setting(self):
        with TemporaryDirectory() as tmp:
            output = Path(tmp) / "memory"
            command = [
                sys.executable,
                str(ROOT / "examples/compare_memory.py"),
                "--output",
                str(output),
            ]
            env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
            result = subprocess.run(
                command, cwd=tmp, env=env, capture_output=True, text=True, timeout=30
            )
            self.assertEqual(result.returncode, 0, result.stderr)

            recipes = {}
            actions = {}
            for name, status, count in [
                ("recent", "truncated", 12),
                ("hierarchical", "terminated", 5),
            ]:
                folder = output / name
                run = json.loads((folder / "run.json").read_text(encoding="utf-8"))
                episode = json.loads((folder / "rollout_traces.jsonl").read_text(encoding="utf-8"))
                self.assertEqual((run["status"], run["attempts"]), (status, count))
                recipes[name] = run["recipe"]
                actions[name] = [s["action"] for s in episode["steps"] if s["executed"]]

            recent, hierarchical = recipes["recent"], recipes["hierarchical"]
            self.assertEqual(
                {k for k in recent if recent[k] != hierarchical[k]}, {"memory_factory"}
            )
            start = ["click", "save", "add_to_cart"]
            self.assertEqual(actions["recent"][:4], start + ["save"])
            self.assertEqual(actions["hierarchical"], start + ["back", "end"])

    def test_existing_output_stays_untouched(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            result = subprocess.run(
                [sys.executable, str(ROOT / "examples/compare_memory.py"), "--output", tmp],
                cwd=tmp,
                env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(result.returncode, 2)
            self.assertIn("already exists", result.stderr)
            self.assertEqual(list(folder.iterdir()), [])
