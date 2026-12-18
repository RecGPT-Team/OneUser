import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = Path("examples/quickstart")
ASSETS = Path("src/oneuser/assets/bbox_logs")


class QuickstartTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.runs = self.root / "runs/quickstart"
        shutil.copytree(ROOT / EXAMPLES, self.root / EXAMPLES)
        shutil.copytree(ROOT / ASSETS, self.root / ASSETS)

    def run_recipe(self, name, expected_path):
        result = subprocess.run(
            [sys.executable, "-m", "oneuser", "run", str(EXAMPLES / f"{name}.yaml")],
            cwd=self.root,
            env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        path = self.runs / expected_path
        self.assertEqual(Path(result.stdout.strip()), path)
        return json.loads(path.read_text(encoding="utf-8"))

    def test_replay_keeps_logged_actions_after_a_wrong_prediction(self):
        run = self.run_recipe("replay", "replay/run.json")
        self.assertEqual((run["status"], run["sessions"], run["steps"]), ("completed", 2, 6))

        trace = self.runs / "replay/replay_traces.jsonl"
        rows = [json.loads(line) for line in trace.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(
            [
                (r["layer"], r["gt_action"], r["pred_action"])
                for r in rows
                if r["session_id"] == "session2"
            ],
            [("feed", "scroll_down", "click"), ("feed", "end", "click")],
        )
        scores = self.run_recipe("score_replay", "scores/replay/headline.json")
        self.assertEqual(
            {k: v["value"] for k, v in scores.items()},
            {
                "RVA": 1.0,
                "F1": round((1 / 2 + 1 + 1 + 2 / 3 + 0) / 5, 4),
                "Acc": (1 + 1 + 1 + 1 / 2) / 4,
            }
        )

    def test_rollout_follows_the_click_and_scores_both_visits(self):
        run = self.run_recipe("rollout", "rollout/run.json")
        self.assertEqual((run["status"], run["episodes"], run["attempts"]), ("terminated", 2, 8))

        trace = self.runs / "rollout/rollout_traces.jsonl"
        episodes = [json.loads(line) for line in trace.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([ep["session_id"] for ep in episodes], ["session1", "session2"])
        self.assertEqual(
            [s["action"] for s in episodes[1]["steps"]], ["click", "add_to_cart", "back", "end"]
        )

        scores = self.run_recipe("score_rollout", "scores/rollout/headline.json")
        self.assertEqual(scores["OVA"]["value"], 1.0)
        self.assertEqual(scores["ΔCTR"]["value"], 0.25)
        self.assertIsNone(scores["PF"]["value"])
        report = json.loads((self.runs / "scores/rollout/report.json").read_text(encoding="utf-8"))
        self.assertEqual((report["real_episodes"], report["sim_episodes"]), (2, 2))
        self.assertEqual(report["headline"], scores)
