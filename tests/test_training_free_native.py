from copy import deepcopy
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import Mock, patch

from examples.userarena.training_free.run import load_release, sessions
from oneuser.environment import ImageStore, InteractiveEnvironment
from oneuser.runtime.replay import ReplayCursor


class ScriptedStudent:
    def __init__(self, *actions):
        self.tokenizer = self
        self.actions = iter(actions)
        self.requests = []
        self.template = None

    def encode(self, text, add_special_tokens=False):
        return []

    def apply_chat_template(self, messages, **options):
        self.template = options
        return messages[0]["content"]

    def generate_messages(self, messages):
        from examples.userarena.training_free.sta import VLLM

        return VLLM.generate_messages(self, messages)

    def generate(self, request, source, usage):
        image, = request["multi_modal_data"]["image"]
        self.requests.append((request["prompt"], source, image.mode, usage))
        action = next(self.actions)
        raw = action if isinstance(action, str) else json.dumps({"rationale": "", "action": action})
        return raw, 20, 4


class ScriptedPolicy:
    total_input_tokens = total_output_tokens = total_llm_calls = 0
    last_call_usage = (0, 0, 0)

    def __init__(self, invalid):
        self.invalid = invalid

    def reset(self, session):
        self.saved = []

    def predict(self, observation):
        from recagent.actions import ActionPrediction

        if self.invalid:
            self.invalid -= 1
            return None, "invalid"
        if observation.screen_type == "feed":
            item = observation.visible_items[0]
            return ActionPrediction("click", target_biz_id=item.biz_id), "click"
        return ActionPrediction("back_home"), "back_home"

    def save_executed_action(self, prediction, info):
        self.saved.append(prediction.action)

    def memory_snapshot(self):
        return list(self.saved)


@unittest.skipUnless(os.environ.get("USERARENA_PUBLIC"), "Set USERARENA_PUBLIC to the public checkout")
class NativeBoundary(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        original_path = sys.path[:]
        cls.addClassCleanup(sys.path.__setitem__, slice(None), original_path)
        for mapping in (sys.modules, os.environ):
            context = patch.dict(mapping)
            context.start()
            cls.addClassCleanup(context.stop)
        for name in tuple(sys.modules):
            if name.partition(".")[0] in {"simulator", "evaluation", "recagent", "traces", "runners"}:
                del sys.modules[name]
        load_release(Path(os.environ["USERARENA_PUBLIC"]))
        log = Path(__file__).resolve().parents[1] / "src/oneuser/assets/bbox_logs/references.jsonl"
        cls.session = next(sessions(log, ImageStore(log.parent, max_cached_images=1)))

    def test_replay_keeps_click_and_missing_predictions(self):
        from examples.userarena.training_free.pages import LoggedReplayCursor
        from traces import replay_steps

        cursor = LoggedReplayCursor(self.session, max_steps=200)
        self.assertIsInstance(cursor.cursor, ReplayCursor)
        first = cursor.next_pre_action()
        click = cursor.commit_ground_truth().ground_truth
        self.assertIn(click.target_biz_id, first.visible_biz_ids)
        output = dict(session_id=self.session.session_id, step_index=first.step_index,
                      prediction_action="click", target_biz_id=click.target_biz_id,
                      raw_output="click", visible_biz_ids=list(first.visible_biz_ids))
        rows = list(replay_steps(self.session, [output]))
        self.assertEqual([r.gt_action for r in rows], ["click", "ipv_cart", "back_home", "end"])
        self.assertEqual(rows[0].pred_target_item_id, rows[0].gt_target_item_id)
        self.assertEqual([r.prediction_present for r in rows], [True, False, False, False])
        with self.assertRaisesRegex(ValueError, "visible_biz_ids"):
            list(replay_steps(self.session, [dict(output, visible_biz_ids=[])]))

    def test_policy_validation_does_not_move_the_page(self):
        from examples.userarena.training_free.pages import RolloutEnvironment
        from recagent.actions import ActionPrediction

        env = RolloutEnvironment(self.session, max_steps=31, strict_click=True,
                                 count_invalid_actions=False)
        self.assertIsInstance(env.env, InteractiveEnvironment)
        view, _ = env.reset()
        item = view.visible_items[0]
        click = ActionPrediction("click", target_biz_id=item.biz_id)
        self.assertTrue(env.validate_action(click).valid)
        self.assertEqual(env.env.observe().state, view.public_observation.native.state)
        result = env.step(click)
        self.assertEqual(result.info["clicked_biz_id"], item.biz_id)
        self.assertEqual(result.observation.screen_type, "ipv")
        self.assertIsNotNone(self.session.renderer.render(result.observation.public_observation))

    def test_missing_logged_frame_and_live_render_have_distinct_inputs(self):
        from abagent.images import Screenshots
        from examples.userarena.training_free.pages import LoggedReplayCursor

        cursor = LoggedReplayCursor(self.session, max_steps=200)
        first = cursor.next_pre_action()
        screens = Screenshots()
        screens.bind(self.session)
        replay, note = screens.content(first.observation, first.step_index)
        self.assertEqual(replay, [])
        self.assertIn("use the page text", note)
        live, _ = screens.content(first.observation)
        self.assertEqual(len(live), 1)
        self.assertTrue(live[0]["image_url"]["url"].startswith("data:image/jpeg;base64,"))

    def test_invalid_attempts_are_retained_outside_the_execution_budget(self):
        from runners import RolloutRunner

        for invalid, executed in ((2, 31), (3, 0)):
            with self.subTest(invalid=invalid):
                policy = ScriptedPolicy(invalid)
                runner = RolloutRunner(policy, 31, 3, aligned_rollout=True)
                record, trajectory, outputs = runner.run_session(self.session)
                self.assertTrue(record["truncated"])
                self.assertEqual(record["invalid_attempts"], invalid)
                self.assertEqual(len(trajectory), executed)
                self.assertEqual(len(policy.saved), executed)
                self.assertEqual([r["executed"] for r in outputs],
                                 [False] * invalid + [True] * executed)
                if invalid == 3:
                    self.assertEqual(record["error"], "invalid_action_retry_exhausted")

    def test_checkpoint_methods_share_the_original_phase_sampling(self):
        from examples.userarena.training_free.run import policy_for
        from examples.userarena.training_free.sta import STA

        for method in ("sta-sft600", "optd"):
            for phase in ("replay", "rollout"):
                args = SimpleNamespace(method=method, phase=phase, model=Path("checkpoint"))
                constructor = Mock()
                processor = Mock()
                modules = {
                    "vllm": SimpleNamespace(LLM=constructor, SamplingParams=SimpleNamespace),
                    "transformers": SimpleNamespace(AutoProcessor=processor),
                }
                with self.subTest(method=method, phase=phase), patch.dict(os.environ), patch.dict(sys.modules, modules):
                    policy = policy_for(args, None, None)
                    self.assertIsInstance(policy, STA)
                    options = constructor.call_args.kwargs
                    self.assertEqual(options["max_model_len"], 32768)
                    self.assertEqual(options["limit_mm_per_prompt"], {"image": 1})
                    self.assertEqual(options.get("seed"), 42 if phase == "rollout" else None)
                    self.assertTrue(processor.from_pretrained.call_args.kwargs["local_files_only"])
                    params = policy.backend.params
                    self.assertEqual(params.max_tokens, 512)
                    self.assertEqual((params.temperature, params.top_p),
                                     (1.0, 0.95) if phase == "rollout" else (0.0, 1.0))
                    if phase == "replay":
                        self.assertEqual(params.stop, ["<|im_end|>", "<|endoftext|>"])

    def test_alignuser_replay_uses_logged_actions_and_empty_rationales(self):
        from examples.userarena.training_free.alignuser import AlignUserReplay
        from recagent.backend import InferenceResult
        from runners import TeacherForcedReplayRunner

        backend = Mock()
        backend.generate_messages.return_value = InferenceResult('{"rationale":"stop","action":{"type":"end"}}')
        policy = AlignUserReplay(backend)
        runner = TeacherForcedReplayRunner(policy, respect_agent_stop=False)
        record, _, outputs = runner.run_session(self.session)
        self.assertFalse(record.get("error"))
        self.assertEqual([row["prediction_action"] for row in outputs], ["end"] * 4)
        self.assertEqual([h["action_json"]["type"] for h in policy.history],
                         ["click", "ipv_cart", "back_home", "end"])
        self.assertTrue(all(h["rationale"] == "" for h in policy.history))
        messages = backend.generate_messages.call_args_list[1].args[0]
        self.assertEqual([m["role"] for m in messages], ["user"])
        prompt = messages[0]["content"]
        self.assertIn("# 用户画像", prompt)
        self.assertIn("IPV 商品详情页", prompt)
        self.assertNotIn("ipv_swipe_pic", prompt)
        self.assertNotIn("<image>", prompt)
        self.assertNotIn("stop", prompt)
        policy.save_ground_truth(SimpleNamespace(
            ground_truth=SimpleNamespace(action="scroll_down", target_alias=None, target_title=None),
            scroll_distance=None,
        ))
        self.assertNotIn("distance", policy.history[-1]["action_json"])

    def test_alignuser_rollout_retries_without_committing_rejections(self):
        from examples.userarena.training_free.alignuser import AlignUserPolicy
        from recagent.backend import InferenceResult
        from runners import RolloutRunner

        backend = Mock()
        click = {"type": "click", "target": self.session.feed_items[0].item_title}
        backend.generate_messages.side_effect = [
            InferenceResult("bad"),
            InferenceResult(json.dumps({"rationale": "look closer", "action": click})),
            InferenceResult('{"action":"end"}'),
        ]
        policy = AlignUserPolicy(backend)
        runner = RolloutRunner(policy, 31, 3, aligned_rollout=True)
        record, _, outputs = runner.run_session(self.session)
        self.assertFalse(record.get("error"))
        self.assertEqual([row["executed"] for row in outputs], [False, True, True])
        first, retry, detail = backend.generate_messages.call_args_list
        self.assertEqual(first.args, retry.args)
        self.assertEqual(policy.history[0]["action"], click)
        self.assertEqual(len(policy.history), 2)
        prompt = detail.args[0][0]["content"]
        self.assertIn("ipv_swipe_pic", prompt.split("# 历史")[0])
        self.assertIn("look closer", prompt)
        self.assertIn("IPV 商品详情页", prompt)
        self.assertNotIn("<image>", prompt)

    def test_alignuser_uses_visible_review_alias_and_ten_step_window(self):
        from examples.userarena.training_free.alignuser import AlignUserPolicy
        from recagent.backend import InferenceResult
        from recagent.ipv_snapshot import PageSnapshot, ReviewEntry, VisibleBlock

        snapshot = PageSnapshot(
            "item", "陶瓷杯", 1, "click", "",
            visible=(VisibleBlock("review", "Review section: C10「好」"),),
            reviews=(ReviewEntry("C10", "", "", "好"), ReviewEntry("C1", "", "", "好")),
        )
        obs = SimpleNamespace(snapshot=snapshot, screen_type="ipv", step_number=12,
                              visible_items=[], scroll_viewport_height=837,
                              available_actions=("ipv_click_comment",))
        backend = Mock()
        backend.generate_messages.return_value = InferenceResult(
            '{"action":{"type":"ipv_click_comment","target":"C10"}}'
        )
        policy = AlignUserPolicy(backend)
        policy.reset(self.session)
        for step in range(11):
            policy.history.append(dict(observation=f"visit-{step}", action={"type": "end"}, rationale=""))
        prediction, _ = policy.predict(obs)
        self.assertEqual(prediction.target_alias, "C10")
        prompt = backend.generate_messages.call_args.args[0][0]["content"]
        self.assertNotIn("visit-0", prompt)
        self.assertEqual(prompt.count("## 第 "), 10)
        self.assertIn("评价区：C10「好」", prompt)
        candidates = prompt.split("# 当前可执行的动作")[1]
        self.assertIn('"target": "C10"', candidates)
        self.assertNotIn('"target": "C1"', candidates)

    def test_alignuser_checkpoint_sampling_and_text_budget(self):
        from examples.userarena.training_free.alignuser import verify_inputs
        from examples.userarena.training_free.inputs import InputCapacityError
        from examples.userarena.training_free.run import policy_for

        for phase in ("replay", "rollout"):
            ctor, tokenizer = Mock(), Mock()
            modules = {
                "vllm": SimpleNamespace(LLM=ctor, SamplingParams=SimpleNamespace),
                "transformers": SimpleNamespace(AutoTokenizer=tokenizer),
            }
            with (
                self.subTest(phase=phase), TemporaryDirectory() as tmp,
                patch.dict(os.environ), patch.dict(sys.modules, modules),
            ):
                args = SimpleNamespace(method="alignuser-sft2400", phase=phase, model=Path(tmp))
                backend = policy_for(args, None, None).backend
                self.assertEqual(ctor.call_args.kwargs["limit_mm_per_prompt"], {"image": 0, "video": 0})
                self.assertEqual(ctor.call_args.kwargs["seed"], 42)
                self.assertEqual(ctor.call_args.kwargs["max_model_len"], 32768)
                self.assertEqual((backend.params.temperature, backend.params.top_p),
                                 (0, 1) if phase == "replay" else (1, 0.95))
                self.assertEqual(backend.params.max_tokens, 512)
                self.assertFalse(hasattr(backend.params, "stop"))
                verify_inputs(backend, args.model, Path(tmp) / "inputs.json", phase)
                tokens = tokenizer.from_pretrained.return_value.encode
                messages = [{"role": "user", "content": "test"}]
                tokens.return_value = range(32768 - 512 + 1)
                with self.assertRaises(InputCapacityError):
                    backend.generate_messages(messages)
                with self.assertRaises(InputCapacityError):
                    backend.generate_messages([{"role": "user", "content": "<image>"}])
                backend.llm.chat.assert_not_called()
                tokens.return_value = range(32768 - 512)
                backend.llm.chat.return_value = [SimpleNamespace(
                    prompt_token_ids=tokens.return_value,
                    outputs=[SimpleNamespace(text="ok", token_ids=[1])],
                )]
                self.assertEqual(backend.generate_messages(messages).text, "ok")
                self.assertEqual(backend.llm.chat.call_args.kwargs["chat_template_kwargs"], {"enable_thinking": False})

    def test_recverse_sampling_and_image_budget(self):
        from examples.userarena.training_free.run import policy_for

        for phase in ("replay", "rollout"):
            constructor, processor = Mock(), Mock()
            modules = {
                "vllm": SimpleNamespace(LLM=constructor, SamplingParams=SimpleNamespace),
                "transformers": SimpleNamespace(AutoProcessor=processor),
            }
            with (
                self.subTest(phase=phase), TemporaryDirectory() as tmp,
                patch.dict(os.environ), patch.dict(sys.modules, modules),
            ):
                args = SimpleNamespace(method="recverse", phase=phase, model=Path(tmp))
                policy = policy_for(args, None, None)
                options = constructor.call_args.kwargs
                self.assertEqual(options["limit_mm_per_prompt"], {"image": 4})
                self.assertEqual(options["mm_processor_kwargs"], {"min_pixels": 200704, "max_pixels": 200704})
                self.assertEqual(options["max_model_len"], 32768)
                self.assertTrue(processor.from_pretrained.call_args.kwargs["local_files_only"])
                self.assertEqual(options.get("seed"), 42 if phase == "rollout" else None)
                params = policy.backend.params
                self.assertEqual(params.max_tokens, 512)
                if phase == "replay":
                    self.assertEqual((params.temperature, params.top_p), (0.0, 1.0))
                    self.assertEqual(params.stop, ["<|im_end|>", "<|endoftext|>"])
                else:
                    self.assertEqual((params.temperature, params.top_p), (1.0, 0.95))
                    self.assertFalse(hasattr(params, "stop"))

    def test_recverse_replay_advances_on_logged_actions(self):
        from examples.userarena.training_free.recverse_eval import RecVersePolicy, _messages_to_hf_and_images
        from runners import TeacherForcedReplayRunner

        backend = Mock()
        backend.generate_messages.return_value = ('{"action":{"type":"end"}}', 20, 4)
        policy = RecVersePolicy(backend, "replay")
        runner = TeacherForcedReplayRunner(policy, respect_agent_stop=False)
        record, _, outputs = runner.run_session(self.session)
        self.assertFalse(record.get("error"))
        self.assertEqual([row["screen_type"] for row in outputs], ["feed", "ipv", "ipv", "feed"])
        calls = backend.generate_messages.call_args_list
        self.assertEqual([len(_messages_to_hf_and_images(c.args[0])[1]) for c in calls], [1, 2, 3, 4])
        self.assertEqual(policy.memory_snapshot()["working_memory_len"], 3)
        self.assertEqual([e.step for e in policy.sim.agent.working_memory.buffer], [2, 3, 4])
        self.assertEqual(policy.memory_snapshot()["episodic_memory_len"], 0)
        policy.reset(self.session)
        self.assertEqual(policy.memory_snapshot()["working_memory_len"], 0)

    def test_recverse_replay_remembers_click_resolved_by_title(self):
        from examples.userarena.training_free.pages import Session
        from examples.userarena.training_free.recverse_eval import RecVersePolicy
        from runners import TeacherForcedReplayRunner

        raw = deepcopy(self.session.raw)
        click = raw["trajectory"][0]
        item = self.session.get_item(click.pop("clicked_item_id"))
        click.pop("scroll_top")
        click["item_title"] = item.item_title
        session = Session(raw, self.session.renderer.store)
        backend = Mock()
        backend.generate_messages.return_value = ('{"action":{"type":"end"}}', 20, 4)
        policy = RecVersePolicy(backend, "replay")
        runner = TeacherForcedReplayRunner(policy, respect_agent_stop=False)
        record, _, _ = runner.run_session(session)
        self.assertFalse(record.get("error"))
        self.assertEqual(record["gt_rejected"], 0)
        self.assertEqual(record["memory_error_count"], 0)
        self.assertEqual(policy.memory_snapshot()["step"], len(raw["trajectory"]))
        self.assertEqual(policy.sim.agent.working_memory.buffer[0].item_title, item.item_title)

    def test_recverse_click_without_ids_clears_item_and_keeps_memory(self):
        from examples.userarena.training_free.pages import LoggedReplayCursor
        from examples.userarena.training_free.recverse_eval import RecVersePolicy
        from recagent.actions import ActionPrediction

        for phase in ("replay", "rollout"):
            with self.subTest(phase=phase):
                backend = Mock()
                backend.generate_messages.return_value = ('{"action":{"type":"end"}}', 20, 4)
                policy = RecVersePolicy(backend, phase)
                policy.reset(self.session)
                cursor = LoggedReplayCursor(self.session, max_steps=200)
                policy.predict_pre_action(cursor.next_pre_action())
                commit = cursor.commit_ground_truth()
                self.assertTrue(commit.accepted)
                policy.sim.item = SimpleNamespace(item_title="Previous product", item_price="12")
                click = ActionPrediction("click")
                if phase == "replay":
                    commit.ground_truth = click
                    commit.result.info.clear()
                    policy.save_ground_truth(commit)
                else:
                    policy.save_executed_action(click, {})

                self.assertIsNone(policy.sim.item)
                self.assertEqual(policy.memory_snapshot()["step"], 1)
                entry, = policy.sim.agent.working_memory.buffer
                self.assertEqual(entry.action.type, "click")
                self.assertIsNotNone(entry.screenshot)
                self.assertIsNone(entry.item_title)
                self.assertIsNone(entry.item_price)
                policy.predict_pre_action(cursor.next_pre_action())
                messages = backend.generate_messages.call_args.args[0]
                text = " ".join(b.value for b in messages[-1].content if b.kind == "text")
                self.assertIn("Step 1: clicked a product", text)
                self.assertNotIn("Previous product", text)

    def test_recverse_rollout_click_and_rejected_attempt(self):
        from examples.userarena.training_free.recverse_eval import RecVersePolicy
        from runners import RolloutRunner

        backend = Mock()
        backend.generate_messages.side_effect = [
            ("bad", 20, 4),
            ('{"action":{"type":"click","coordinate":[240,300]}}', 20, 4),
            ('{"action":{"type":"return_to_home"}}', 20, 4),
            ('{"action":{"type":"end"}}', 20, 4),
        ]
        policy = RecVersePolicy(backend, "rollout")
        record, _, outputs = RolloutRunner(policy, 31, 3, aligned_rollout=True).run_session(self.session)
        self.assertFalse(record.get("error"))
        self.assertEqual([row["executed"] for row in outputs], [False, True, True, True])
        self.assertEqual(outputs[1]["target_biz_id"], self.session.feed_items[0].biz_id)
        self.assertEqual(outputs[2]["action"], "back_home")
        first, retry, *_ = backend.generate_messages.call_args_list
        self.assertEqual(first.args, retry.args)
        self.assertEqual(policy.memory_snapshot()["step"], 3)

    def test_sta_rollout_scores_native_parse_and_target_rejections(self):
        from examples.userarena.training_free.sta import STA
        from runners import RolloutRunner
        from traces import _step_from_output

        backend = ScriptedStudent(
            '{"action":{"type":"click"}}',
            '{"action":{"type":"end"}',
            '{"action":"end"}',
        )
        policy = STA(backend, "rollout")
        runner = RolloutRunner(policy, 31, 3, aligned_rollout=True)
        record, _, rows = runner.run_session(self.session)
        self.assertFalse(record.get("error"))
        steps = [_step_from_output(row, i, self.session) for i, row in enumerate(rows, 1)]
        self.assertEqual([s.executed for s in steps], [False, False, True])
        self.assertEqual([s.reject_reason for s in steps], ["target_unresolved", "parse_failure", ""])
        self.assertEqual([s.parse_ok for s in steps], [True, False, True])
        self.assertEqual(policy.history[0]["action_json"], {"type": "end"})
        self.assertEqual(policy.history[0]["rationale"], "（无）")
        self.assertEqual(len(policy.history), 1)
        self.assertEqual(len({r[0] for r in backend.requests}), 1)

    def test_sta_rollout_retry_limit_preserves_empty_history(self):
        from examples.userarena.training_free.sta import STA
        from runners import RolloutRunner

        policy = STA(ScriptedStudent("bad", "bad", "bad"), "rollout")
        record, _, rows = RolloutRunner(policy, 31, 3, aligned_rollout=True).run_session(self.session)
        self.assertEqual(len(rows), 3)
        self.assertTrue(all(not row["executed"] for row in rows))
        self.assertEqual(policy.history, [])
        self.assertFalse(record["terminated_normally"])

    def test_sta_replay_commits_logged_actions_and_keeps_current_image(self):
        from examples.userarena.training_free.pages import Session
        from examples.userarena.training_free.sta import STA
        from runners import TeacherForcedReplayRunner

        raw = deepcopy(self.session.raw)
        for step in raw["trajectory"]:
            if step["step_type"] == "ipv":
                step["gui_image"] = "flask.png"
        session = Session(raw, self.session.renderer.store)
        backend = ScriptedStudent(*[{"type": "end"}] * 4)
        policy = STA(backend, "replay")
        record, _, outputs = TeacherForcedReplayRunner(policy, respect_agent_stop=False).run_session(session)
        self.assertFalse(record.get("error"))
        self.assertEqual([row["prediction_action"] for row in outputs], ["end"] * 4)
        self.assertEqual([entry["action_json"]["type"] for entry in policy.history],
                         ["click", "ipv_cart", "back_home", "end"])
        self.assertEqual([row[1] for row in backend.requests], ["native_feed", "logged", "logged", "native_feed"])
        self.assertIsNone(backend.template)
        second = backend.requests[1][0]
        self.assertIn('"type": "click", "target": "Trail Flask"', second)
        self.assertIn("IPV 商品详情页", second)
        self.assertIn("淘宝首页信息流", second)
        self.assertIn("ipv_swipe_pic", second)
        for prompt, _, mode, usage in backend.requests:
            self.assertEqual(prompt.count("<|image_pad|>"), 1)
            self.assertEqual((mode, usage["history_images"]), ("RGB", 0))

    def test_sta_replay_stops_on_missing_detail_frame(self):
        from examples.userarena.training_free.sta import STA
        from runners import TeacherForcedReplayRunner

        backend = ScriptedStudent({"type": "end"})
        policy = STA(backend, "replay")
        record, _, _ = TeacherForcedReplayRunner(policy, respect_agent_stop=False).run_session(self.session)
        self.assertIn("Missing current detail screenshot", record["error"])
        self.assertEqual(len(backend.requests), 1)

    def test_sta_rollout_commits_only_executed_actions(self):
        from examples.userarena.training_free.sta import STA
        from runners import RolloutRunner

        click = {"type": "click", "target": self.session.feed_items[0].item_title}
        backend = ScriptedStudent("bad", json.dumps({"rationale": "inspect", "action": click}), {"type": "end"})
        policy = STA(backend, "rollout")
        record, _, outputs = RolloutRunner(policy, 31, 3, aligned_rollout=True).run_session(self.session)
        self.assertFalse(record.get("error"))
        self.assertEqual([row["executed"] for row in outputs], [False, True, True])
        self.assertEqual(backend.template, dict(add_generation_prompt=True, tokenize=False, enable_thinking=False))
        self.assertEqual(backend.requests[0], backend.requests[1])
        self.assertEqual([entry["ordinal"] for entry in policy.history], [1, 2])
        self.assertEqual(policy.history[0]["action_json"], click)
        prompt = backend.requests[2][0]
        self.assertNotIn("attempted_action", prompt)
        self.assertIn("inspect", prompt)
        self.assertIn("IPV 商品详情页", prompt)
        self.assertIn("常显：底部操作栏", prompt)
        self.assertIn("ipv_swipe_pic", prompt.split("# 历史")[0])
        self.assertEqual(prompt.count("<|image_pad|>"), 1)


    def test_sta_views_preserve_public_blocks_and_use_native_review_aliases(self):
        from examples.userarena.training_free.methods.sta.views import (
            action_candidates, observation_text, student_view,
        )
        from recagent.ipv_snapshot import PageSnapshot, ReviewEntry, VisibleBlock

        snapshot = PageSnapshot(
            "item", "陶瓷杯", 1, "click", "", price=39, hero_index=0,
            visible=(VisibleBlock("hero", "Main image: No. 1"), VisibleBlock("review", "Review section: C1「好」")),
            reviews=(ReviewEntry("C1", "", "", "好"), ReviewEntry("C2", "", "", "好")),
        )
        obs = SimpleNamespace(snapshot=snapshot, screen_type="ipv", step_number=2,
                              visible_items=[], scroll_viewport_height=837,
                              available_actions=("ipv_click_comment",))
        student = student_view(obs)
        text = observation_text(student, None)
        self.assertIn("主图：第 1 张", text)
        self.assertIn("评价区：C1「好」", text)
        self.assertEqual(action_candidates(student), [{"type": "ipv_click_comment", "target": "C1"}])
        self.assertEqual(obs.snapshot.visible[0].text, "Main image: No. 1")
