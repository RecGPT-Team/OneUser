from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

from oneuser import (
    ASSETS,
    Action,
    ActionCodec,
    Block,
    Config,
    Decision,
    HierarchicalMemory,
    InteractiveEnvironment,
    JsonProfile,
    ModularSimulator,
    NoMemory,
    OpenAIGenerator,
    load_catalog_session,
    load_config,
    run_rollout,
)

ROOT = Path(__file__).resolve().parents[1]


class SimulatorTests(unittest.TestCase):
    def test_independent_memory_swap(self):
        base = load_config(ROOT / "examples/recent_memory.yaml")
        with tempfile.TemporaryDirectory() as tmp:
            trajectories = {}
            for name, mem_factory in (
                ("recent_1", base.memory_factory),
                ("recent_4", "oneuser.simulator.memory:RecentMemory"),
                ("episodic", "oneuser.simulator.memory:EpisodicMemoryOperator"),
                ("hierarchical_3tier", "oneuser.simulator.memory:HierarchicalMemory"),
            ):
                cfg = replace(base, memory_factory=mem_factory)
                out = run_rollout(cfg, output_dir=Path(tmp) / name)
                rows = [json.loads(s) for s in out.traces.read_text().splitlines()]
                trajectories[name] = [r["decision"]["action"]["name"] for r in rows]

            for key in ("recent_4", "episodic", "hierarchical_3tier"):
                self.assertEqual(
                    trajectories[key],
                    ["click", "save", "add_to_cart", "back", "end"],
                )
            self.assertEqual(len(trajectories["recent_1"]), 12)
            self.assertNotEqual(trajectories["recent_1"], trajectories["hierarchical_3tier"])

    def test_independent_profile_swap_handles_backpack_without_memory_confusion(self):
        with tempfile.TemporaryDirectory() as tmp:
            for label, prof_factory in (
                ("json", "oneuser.simulator.profiles:JsonProfile"),
                ("markdown", "oneuser.simulator.profiles:MarkdownProfile"),
                ("attribute", "oneuser.simulator.profiles:AttributeProfile"),
            ):
                cfg = Config(
                    profile_factory=prof_factory,
                    memory_factory="oneuser.simulator.memory:RecentMemory",
                    generator_factory="oneuser.simulator.generators:DemoGenerator",
                    attributes={"age": "[20,30]", "gender": "F", "city": "Hangzhou"},
                    click_history=({"item_title": "Canvas backpack", "cate": "Bags"},),
                    purchase_history=({"item_title": "Travel mug", "cate": "Drinkware"},),
                )
                out = run_rollout(cfg, output_dir=Path(tmp) / label)
                rows = [json.loads(s) for s in out.traces.read_text().splitlines()]
                actions = [r["decision"]["action"]["name"] for r in rows]
                self.assertEqual(
                    actions,
                    ["click", "save", "add_to_cart", "back", "end"],
                    f"Profile {label} leaked into memory decoding",
                )

    def test_action_codec_and_openai_multimodal_generator(self):
        env = InteractiveEnvironment(modality="multimodal")
        obs = env.reset(load_catalog_session())
        captured_calls = []

        def fake_transport(url, payload, headers, timeout):
            captured_calls.append((url, payload, headers, timeout))
            return {
                "choices": [
                    {
                        "message": {
                            "content": '{"thought":"Inspect item","action":{"name":"click","arguments":{"item_id":"flask"}}}'
                        }
                    }
                ],
                "usage": {"prompt_tokens": 320, "completion_tokens": 24},
            }

        gen = OpenAIGenerator(
            model="qwen2.5-vl-7b",
            base_url="http://localhost:8000/v1",
            api_key="test-key",
            json_mode=True,
            transport=fake_transport,
        )
        codec = ActionCodec()
        sim = ModularSimulator(
            profile=JsonProfile(),
            memory=NoMemory(),
            codec=codec,
            generator=gen,
        )
        sim.reset(load_catalog_session().user)
        decision = sim.act(obs, env.available_actions())

        self.assertIsNotNone(decision.action)
        self.assertEqual(decision.action.name, "click")
        self.assertEqual(decision.action.arguments, {"item_id": "flask"})
        self.assertEqual(decision.usage.input_tokens, 320)
        self.assertEqual(decision.usage.output_tokens, 24)
        self.assertEqual(decision.usage.llm_calls, 1)
        self.assertIsNotNone(decision.usage.latency_ms)

        url, payload, headers, _ = captured_calls[0]
        self.assertEqual(url, "http://localhost:8000/v1/chat/completions")
        self.assertEqual(headers["Authorization"], "Bearer test-key")
        self.assertEqual(payload["response_format"], {"type": "json_object"})
        sys_text = payload["messages"][0]["content"]
        self.assertNotIn("shopper", sys_text.lower())
        self.assertNotIn("e-commerce", sys_text.lower())
        user_parts = payload["messages"][1]["content"]
        self.assertTrue(any(p.get("type") == "image_url" for p in user_parts))
        self.assertTrue(any(p.get("type") == "video_url" for p in user_parts))

        import wave
        from oneuser.simulator import encode_openai_messages
        from oneuser.types import Message

        with tempfile.TemporaryDirectory() as tmp:
            wav_file = Path(tmp) / "sample.wav"
            with wave.open(str(wav_file), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(8000)
                wf.writeframes(b"\x01\x00" * 80)

            encoded_local = encode_openai_messages(
                (
                    Message(
                        "user",
                        (
                            Block("image", str(ASSETS / "flask.jpg")),
                            Block("video", str(ASSETS / "flask.webm")),
                            Block("audio", str(wav_file)),
                        ),
                    ),
                )
            )
        content_parts = encoded_local[0]["content"]
        self.assertTrue(content_parts[0]["image_url"]["url"].startswith("data:image/jpeg;base64,"))
        self.assertTrue(content_parts[1]["video_url"]["url"].startswith("data:video/webm;base64,"))
        self.assertEqual(content_parts[2]["type"], "input_audio")
        self.assertEqual(content_parts[2]["input_audio"]["format"], "wav")

    def test_hierarchical_three_tier_memory_triggers_and_eviction(self):
        env = InteractiveEnvironment(modality="gui")
        obs = env.reset(load_catalog_session())
        mem = HierarchicalMemory(wm_capacity=2, wm_retain_count=1, wm_mode="accumulate")

        step1 = env.step(Action("click", {"x": 130, "y": 140}))
        dec1 = Decision(
            raw_output="{}",
            action=Action("click", {"x": 130, "y": 140}),
            thought="check flask",
            memory_write={
                "episodic_summary": "Opened Trail Flask",
                "preference": {"operation": "add", "content": "Likes insulated drinkware"},
            },
        )
        mem.write(obs, dec1, step1)
        self.assertEqual(len(mem.working), 1)
        self.assertEqual(mem.episodic.entries[-1].trigger, "positive_interaction")
        self.assertEqual(mem.preference.entries[0].memory_id, "pm_001")

        obs2 = step1.observation
        step2 = env.step(Action("add_to_cart", {}))
        dec2 = Decision(
            raw_output="{}",
            action=Action("add_to_cart", {}),
            thought="cart flask",
            memory_write={
                "episodic_summary": "Added Trail Flask to cart",
                "preference": {
                    "operation": "update",
                    "memory_id": "pm_001",
                    "content": "Prefers 500ml steel flasks",
                },
            },
        )
        mem.write(obs2, dec2, step2)
        self.assertTrue(mem.working.is_full)
        self.assertEqual(mem.episodic.entries[-1].trigger, "high_intent")
        self.assertEqual(mem.preference.entries[0].content, "Prefers 500ml steel flasks")

        obs3 = step2.observation
        step3 = env.step(Action("back", {}))
        dec3 = Decision(raw_output="{}", action=Action("back", {}), thought="return")
        mem.write(obs3, dec3, step3)
        self.assertEqual(mem.episodic.entries[-1].trigger, "wm_full")
        self.assertEqual(len(mem.working), 2)

        blocks = mem.read(step3.observation)
        self.assertTrue(any(b.kind == "image" for b in blocks))
        mem.reset()
        self.assertEqual(mem.read(step3.observation), ())
