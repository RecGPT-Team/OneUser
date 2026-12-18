import unittest
from unittest.mock import Mock

from oneuser import (
    ASSETS,
    Action,
    Decision,
    InteractiveEnvironment,
    ReplayCursor,
    SessionRunner,
    UserSimulator,
    load_logged_sessions,
)
from oneuser.evaluation import ReplayStep, ReplayTrace
from oneuser.evaluation.report import replay_report


class ReplayContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.session = load_logged_sessions(ASSETS / "bbox_logs" / "references.jsonl")[0]

    def test_cursor_requires_one_commit_per_observation(self):
        cursor = ReplayCursor(self.session)
        with self.assertRaises(RuntimeError):
            cursor.commit_ground_truth()
        first = cursor.next_pre_action()
        with self.assertRaises(RuntimeError):
            cursor.next_pre_action()
        self.assertEqual(cursor.commit_ground_truth().pre_action, first)
        with self.assertRaises(RuntimeError):
            cursor.commit_ground_truth()
        self.assertEqual(cursor.next_pre_action().step_index, first.step_index + 1)

    def test_wrong_click_parse_failure_and_early_stop_do_not_change_history(self):
        simulator = Mock(spec=UserSimulator)
        simulator.act.side_effect = [
            Decision(
                "wrong item",
                Action("click", {"item_id": "tote"}),
                thought="Pick the tote",
                memory_write={"summary": "Picked the tote"},
            ),
            Decision("malformed", None),
            Decision("early stop", Action("end")),
            Decision("stop", Action("end")),
        ]
        steps = SessionRunner(simulator, InteractiveEnvironment()).replay_session(self.session)

        self.assertEqual(steps[0].pred_target_item_id, "tote")
        self.assertEqual(steps[0].gt_target_item_id, "flask")
        self.assertEqual(steps[1].reject_reason, "parse_failure")
        views = [call.args[0] for call in simulator.act.call_args_list]
        self.assertEqual([view.page for view in views], ["feed", "detail", "detail", "feed"])
        self.assertEqual(views[1].state["current_item_id"], "flask")
        history = [call.args[1] for call in simulator.observe.call_args_list]
        self.assertEqual(
            [decision.action.name for decision in history],
            ["click", "add_to_cart", "back", "end"],
        )
        self.assertEqual(history[0].action.arguments["item_id"], "flask")
        for decision in history:
            self.assertFalse(decision.thought)
            self.assertFalse(decision.raw_output)
            self.assertIsNone(decision.memory_write)

    def test_exact_accuracy_uses_item_ids_and_retains_missing_predictions(self):
        trace = ReplayTrace(
            steps=[
                ReplayStep("a", 0, "feed", "scroll_down", "scroll_down"),
                ReplayStep(
                    "a",
                    1,
                    "feed",
                    "click",
                    "click",
                    gt_target_item_id="cup",
                    pred_target_item_id="mug",
                    gt_target_title="Cup",
                    pred_target_title="Cup",
                ),
                ReplayStep("a", 2, "detail", "end", "end"),
                ReplayStep(
                    "b",
                    0,
                    "feed",
                    "end",
                    prediction_present=False,
                    parse_ok=False,
                    legal=False,
                    target_resolved=False,
                ),
            ]
        )
        report = replay_report(trace)
        exact = report["l1"]["exact_action_accuracy"]
        self.assertEqual(exact["per_class"]["click"]["exact_hits"], 0)
        self.assertEqual(exact["per_class"]["end"]["support"], 2)
        self.assertEqual(exact["invalid_predictions"], 1)
        self.assertEqual(report["headline"]["RVA"]["value"], 0.75)
        self.assertEqual(report["headline"]["F1"]["value"], 0.8889)
        self.assertEqual(report["headline"]["Acc"]["value"], 0.25)
