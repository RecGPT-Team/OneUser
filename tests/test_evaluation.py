from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from oneuser import (
    Config,
    Evaluator,
    ReplayCursor,
    ReplayInput,
    RolloutInput,
    load_logged_sessions,
    run_from_config,
    run_replay,
    run_rollout,
)

ROOT = Path(__file__).resolve().parents[1]
BBOX_ASSETS = ROOT / "src/oneuser/assets/bbox_logs"


class EvaluationTests(unittest.TestCase):
    def test_standalone_scoring_with_missing_prediction_and_failed_episode(self):
        evaluator = Evaluator()
        with tempfile.TemporaryDirectory() as tmp:
            rep_out = Path(tmp) / "replay"
            rol_out = Path(tmp) / "rollout"

            replay = Path(tmp) / "steps.jsonl"
            rollout = Path(tmp) / "episodes.jsonl"
            with replay.open("w") as stream:
                for index, action in enumerate(("scroll_down", "end")):
                    present = index == 0
                    step = dict(session_id="example", step_index=index, layer="feed", gt_action=action,
                                pred_action=action if present else None, parse_ok=present,
                                legal=present, target_resolved=present)
                    print(json.dumps(step), file=stream)

            references = BBOX_ASSETS / "references.jsonl"
            model = "integration-fixture"
            with rollout.open("w") as stream:
                for index, row in enumerate(references.read_text().splitlines()):
                    episode = dict(kind="rollout", source="sim", session_id=json.loads(row)["session_id"],
                                   model=model, steps=[])
                    if index == 0:
                        episode.update(terminated=True, termination_reason="end")
                        episode["steps"].append(dict(index=0, layer="feed", action="end", executed=True))
                    else:
                        episode.update(error="fixture generation failed")
                    print(json.dumps(episode), file=stream)

            rep = evaluator.score(ReplayInput(replay), output_dir=rep_out)
            rol = evaluator.score(RolloutInput(rollout, references, model), output_dir=rol_out)

            rep_head = json.loads(rep.headline.read_text())
            self.assertEqual(rep_head["RVA"]["value"], 0.5)
            self.assertEqual(rep_head["F1"]["value"], 0.5)
            self.assertEqual(rep_head["Acc"]["value"], 0.0)

            rol_head = json.loads(rol.headline.read_text())
            self.assertEqual(rol_head["OVA"]["value"], 1.0)
            self.assertEqual(rol_head["DM-JSD"]["value"], 1.0)
            self.assertEqual(rol_head["TE"]["value"], 2.5)
            self.assertIsNone(rol_head["PF"]["value"])
            self.assertEqual(rol_head["ΔCTR"]["value"], 0.25)
            self.assertEqual(rol_head["ΔACR"]["value"], 1.0)
            self.assertEqual(rol_head["T-JSD"]["value"], 0.3113)

            rol_full = json.loads(rol.report.read_text())
            self.assertEqual(rol_full["rollout_failures"]["episodes"], 2)
            self.assertEqual(
                rol_full["l2"]["action_distribution_divergence"]["session_equal"][
                    "sim_zero_policy_action_sessions"
                ],
                1,
            )

    def test_replay_cursor_and_runner_produce_scorable_canonical_traces(self):
        sessions = load_logged_sessions(BBOX_ASSETS / "references.jsonl")
        self.assertEqual(len(sessions), 2)

        cursor = ReplayCursor(sessions[0], modality="multimodal")
        committed_actions = []
        observed_pages = []
        while (pre := cursor.next_pre_action()) is not None:
            self.assertIn(pre.observation.page, ("feed", "detail"))
            observed_pages.append(pre.observation.page)
            commit = cursor.commit_ground_truth()
            self.assertTrue(commit.accepted)
            if commit.ground_truth:
                committed_actions.append(commit.ground_truth.name)
        self.assertEqual(committed_actions, ["click", "add_to_cart", "back", "end"])
        self.assertEqual(observed_pages, ["feed", "detail", "detail", "feed"])

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            roll_cfg = Config(
                mode="rollout",
                dataset="logged",
                data_path=BBOX_ASSETS / "references.jsonl",
                image_root=BBOX_ASSETS,
                modality="text",
                max_attempts=6,
                output_dir=base / "sim_rollout",
            )
            run_rollout(roll_cfg, output_dir=base / "sim_rollout")

            eval_cfg = Config(
                mode="evaluate",
                traces_path=base / "sim_rollout/rollout_traces.jsonl",
                references_path=BBOX_ASSETS / "references.jsonl",
                model_label="demo-agent",
                output_dir=base / "eval_rollout",
            )
            headline_path = run_from_config(eval_cfg)
            self.assertTrue(headline_path.is_file())
            self.assertIn("OVA", json.loads(headline_path.read_text()))

            rep_cfg = Config(
                mode="replay",
                dataset="logged",
                data_path=BBOX_ASSETS / "references.jsonl",
                image_root=BBOX_ASSETS,
                modality="text",
                output_dir=base / "sim_replay",
            )
            run_replay(rep_cfg, output_dir=base / "sim_replay")
            rep_report = Evaluator().score(
                ReplayInput(base / "sim_replay/replay_traces.jsonl"),
                output_dir=base / "eval_replay",
            )
            self.assertTrue(rep_report.report.is_file())
