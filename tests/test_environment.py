from __future__ import annotations

import base64
import io
import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image

from oneuser import (
    Action,
    ActionSpec,
    Config,
    InteractiveEnvironment,
    Item,
    OneUserROLLEnv,
    load_catalog_items,
    load_catalog_session,
    load_logged_sessions,
    run_rollout,
)
from oneuser.demo import DemoSession

ROOT = Path(__file__).resolve().parents[1]


def _click_product(env: InteractiveEnvironment, key: str):
    if env.modality == "gui":
        box = next(b for b in env.screen_boxes if b.item_id == key)
        args = {"x": box.left + 4, "y": box.top + 4}
    else:
        args = {"item_id": key}
    return env.step(Action("click", args))


def _trace_step_calls(fn):
    calls: list[tuple[str, str]] = []
    import sys

    def profiler(frame, event, arg):
        del arg
        if event == "call":
            code = frame.f_code
            if "oneuser/environment/interactive.py" in code.co_filename.replace("\\", "/") and code.co_name in (
                "step",
                "_step_feed",
                "_step_detail",
            ):
                calls.append((Path(code.co_filename).name, code.co_name))

    sys.setprofile(profiler)
    try:
        fn()
    finally:
        sys.setprofile(None)
    return calls


class EnvironmentTests(unittest.TestCase):
    def test_four_entrypoints_share_single_state_machine_and_repeat_cart(self):
        expected_methods = [
            ("interactive.py", "step"),
            ("interactive.py", "_step_feed"),
            ("interactive.py", "step"),
            ("interactive.py", "_step_detail"),
            ("interactive.py", "step"),
            ("interactive.py", "_step_detail"),
        ]

        with tempfile.TemporaryDirectory() as tmp:
            seq = iter(
                [
                    '{"thought":"open","action":{"name":"click","arguments":{"item_id":"flask"}}}',
                    '{"thought":"cart","action":{"name":"add_to_cart","arguments":{}}}',
                    '{"thought":"return","action":{"name":"back","arguments":{}}}',
                ]
            )
            import sys
            import types

            mod = types.ModuleType("_test_seq_gen")
            mod.build_gen = lambda: (lambda _: next(seq))
            sys.modules["_test_seq_gen"] = mod
            cfg = Config(
                generator_factory="_test_seq_gen:build_gen",
                max_attempts=3,
                modality="text",
            )
            calls_recipe = _trace_step_calls(
                lambda: run_rollout(cfg, output_dir=Path(tmp) / "r")
            )
            self.assertEqual(calls_recipe, expected_methods)

        demo = DemoSession(layout="double_column", modality="text")
        calls_demo = _trace_step_calls(
            lambda: (
                demo.step({"name": "click", "arguments": {"item_id": "flask"}}),
                demo.step({"name": "add_to_cart", "arguments": {}}),
                demo.step({"name": "back", "arguments": {}}),
            )
        )
        self.assertEqual(calls_demo, expected_methods)

        rl_env = OneUserROLLEnv(
            ROOT / "src/oneuser/recipes/roll/scene.yaml",
            "oneuser.training.rewards:TaskGoalReward",
        )
        rl_env.reset(seed=1)
        calls_rl = _trace_step_calls(
            lambda: (
                rl_env.step('{"name":"click","arguments":{"x":130,"y":140}}'),
                rl_env.step('{"name":"add_to_cart","arguments":{}}'),
                rl_env.step('{"name":"back","arguments":{}}'),
            )
        )
        self.assertEqual(calls_rl, expected_methods)

        items = load_catalog_items()
        self.assertTrue(all(isinstance(it, Item) for it in items))
        logged_sessions = load_logged_sessions(
            ROOT / "src/oneuser/assets/bbox_logs/references.jsonl"
        )
        multiturn_sessions = load_logged_sessions(
            ROOT / "src/oneuser/assets/multiturn_logs/sample_sessions.jsonl"
        )
        self.assertEqual(len(logged_sessions), 2)
        self.assertGreaterEqual(len(multiturn_sessions), 1)

        ua_env = InteractiveEnvironment(modality="text")
        ua_env.reset(logged_sessions[0])
        calls_ua = _trace_step_calls(
            lambda: (
                ua_env.step(Action("click", {"item_id": "flask"})),
                ua_env.step(Action("add_to_cart", {})),
                ua_env.step(Action("back", {})),
            )
        )
        self.assertEqual(calls_ua, expected_methods)

        env = InteractiveEnvironment(modality="text")
        env.reset(load_catalog_session())
        _click_product(env, "flask")
        first = env.step(Action("add_to_cart", {}))
        second = env.step(Action("add_to_cart", {}))
        self.assertEqual(first.events[0]["item_id"], "flask")
        self.assertTrue(first.events[0]["first_time"])
        self.assertEqual(second.events[0]["item_id"], "flask")
        self.assertFalse(second.events[0]["first_time"])
        self.assertTrue(env.item_activity("flask")["carted"])

    def test_layouts_and_modalities_matrix(self):
        for layout in ("double_column", "single_column"):
            for modality in ("text", "gui", "multimodal"):
                with self.subTest(layout=layout, modality=modality):
                    env = InteractiveEnvironment(modality=modality)
                    obs = env.reset(load_catalog_session(feed_layout=layout))
                    if modality in ("gui", "multimodal"):
                        img_block = next(b for b in obs.content if b.kind == "image")
                        with Image.open(
                            io.BytesIO(base64.b64decode(img_block.value.split(",", 1)[1]))
                        ) as image:
                            self.assertEqual(image.size, (640, 548))
                    if modality == "gui":
                        click_spec = next(a for a in env.available_actions() if a.name == "click")
                        self.assertNotIn("item_id", click_spec.parameters)
                    else:
                        text_block = next(b for b in obs.content if b.kind == "text")
                        self.assertIn("flask", text_block.value)

                    events = list(_click_product(env, "flask").events)
                    for act_name in (
                        "like",
                        "save",
                        "add_to_cart",
                        "purchase",
                        "open_reviews",
                        "comment",
                        "back",
                    ):
                        args = {"text": "Keeps water warm"} if act_name == "comment" else {}
                        res = env.step(Action(act_name, args))
                        self.assertIsNone(res.reject_reason)
                        events.extend(res.events)
                        if modality == "gui":
                            self.assertNotIn(
                                "item_id", res.simulator_view(modality).events[0]
                            )
                    self.assertEqual({e["item_id"] for e in events}, {"flask"})
                    self.assertEqual(env.scroll_y, 0)
                    restored = env.observe()
                    self.assertEqual((restored.page, restored.state), (obs.page, obs.state))
                    if modality == "gui":
                        self.assertEqual(restored.content, obs.content)
                    self.assertEqual(
                        env.item_activity("flask"),
                        {
                            "liked": True,
                            "saved": True,
                            "carted": True,
                            "purchased": True,
                            "viewed_detail": False,
                            "comments": ["Keeps water warm"],
                        },
                    )

                    env.step(Action("scroll_down", {}))
                    scrolled_y = env.scroll_y
                    self.assertGreater(scrolled_y, 0)
                    scrolled_obs = env.observe()
                    _click_product(env, "cup")
                    env.step(Action("back", {}))
                    self.assertEqual(env.scroll_y, scrolled_y)
                    after_back = env.observe()
                    self.assertEqual(after_back.state, scrolled_obs.state)
                    self.assertEqual(after_back.content, scrolled_obs.content)

    def test_disabled_save_rule_and_custom_rule(self):
        env = InteractiveEnvironment(
            modality="text",
            enabled_actions=("like", "add_to_cart", "purchase", "open_reviews"),
        )
        env.reset(load_catalog_session())
        _click_product(env, "flask")
        avail = {a.name for a in env.available_actions()}
        self.assertNotIn("save", avail)
        rejected = env.step(Action("save", {}))
        self.assertIsNotNone(rejected.reject_reason)
        self.assertIsNone(rejected.executed)
        self.assertFalse(env.item_activity("flask")["saved"])

        class CompareRule:
            def available(self, state):
                if state["page"] == "detail":
                    return ActionSpec("compare", {})
                return None

            def apply(self, state, action):
                state["compared"] = state["current_item_id"]
                return state, ({"type": action.name, "item_id": state["compared"]},)

        custom_env = InteractiveEnvironment(enabled_actions=(), rules=(CompareRule(),))
        custom_env.reset(load_catalog_session())
        _click_product(custom_env, "tote")
        self.assertNotIn("save", {a.name for a in custom_env.available_actions()})
        res = custom_env.step(Action("compare", {}))
        self.assertEqual(res.events[0]["item_id"], "tote")
        self.assertEqual(custom_env.custom_state["compared"], "tote")

    def test_illegal_actions_leave_state_unchanged(self):
        for mode in ("text", "gui"):
            env = InteractiveEnvironment(modality=mode)
            env.reset(load_catalog_session())
            invalid = {"item_id": "notebook"} if mode == "text" else {"x": 0, "y": 0}
            self.assertIsNotNone(env.step(Action("click", invalid)).reject_reason)
            self.assertIsNotNone(env.step(Action("save", {})).reject_reason)
            _click_product(env, "flask")
            self.assertIsNotNone(
                env.step(Action("like", {"item_id": "tote"})).reject_reason
            )
            self.assertIsNotNone(
                env.step(Action("comment", {"text": "   "})).reject_reason
            )
            self.assertFalse(any(v for k, v in env.item_activity("flask").items() if k != "comments"))
            env.step(Action("end", {}))
            with self.assertRaises(RuntimeError):
                env.step(Action("end", {}))

    def test_audio_and_video_multimodal_items_in_catalog_and_observation(self):
        import shutil
        import wave

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            shutil.copy(ROOT / "src/oneuser/assets/flask.jpg", folder / "flask.jpg")
            shutil.copy(ROOT / "src/oneuser/assets/flask.webm", folder / "flask.webm")
            wav_path = folder / "podcast.wav"
            with wave.open(str(wav_path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(8000)
                wf.writeframes(b"\x00\x00" * 160)

            (folder / "catalog.json").write_text(
                json.dumps(
                    [
                        {
                            "item_id": "flask",
                            "title": "Trail Flask",
                            "description": "Steel bottle",
                            "price": "$34",
                            "presentation": "video",
                            "poster": "flask.jpg",
                            "video": "flask.webm",
                        },
                        {
                            "item_id": "ep1",
                            "title": "Morning Podcast",
                            "description": "Daily audio briefing",
                            "price": "Free",
                            "presentation": "audio",
                            "audio": "podcast.wav",
                        },
                    ]
                ),
                encoding="utf-8",
            )
            session = load_catalog_session(folder)
            self.assertEqual([it.presentation for it in session.items], ["video", "audio"])

            env = InteractiveEnvironment(modality="multimodal")
            obs = env.reset(session)
            kinds = [b.kind for b in obs.content]
            self.assertEqual(kinds, ["image", "text", "video", "audio"])

            detail = env.step(Action("click", {"item_id": "ep1"})).observation
            self.assertEqual([b.kind for b in detail.content], ["image", "text", "audio"])

    def test_reject_conflicting_image_settings_before_factory_resolution(self):
        from unittest.mock import patch

        import yaml

        from oneuser.config import assemble, load_config

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("oneuser.config.resolve_factory") as resolve,
        ):
            recipe = Path(tmp) / "scene.yaml"
            for options in (
                {"offline_images": True},
                {"image_url_mounts": {"https://img.alicdn.com/images/": "."}},
                {"image_url_mounts": {}},
            ):
                settings = {"image_store_factory": "images.py:build", **options}
                recipe.write_text(yaml.safe_dump(settings), encoding="utf-8")
                with self.subTest(options=options, source="yaml"):
                    with self.assertRaisesRegex(ValueError, "image_store_factory"):
                        assemble(load_config(recipe))
                with self.subTest(options=options, source="python"):
                    with self.assertRaisesRegex(ValueError, "image_store_factory"):
                        assemble(Config(**settings))
            resolve.assert_not_called()

    def test_standalone_image_store_factory(self):
        from oneuser.config import assemble

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / "images.py").write_text(
                "from oneuser.environment import ImageStore\n"
                "def build():\n    return ImageStore(offline=True)\n"
                "def from_config(config):\n    return ImageStore(root=config.base_dir)\n",
                encoding="utf-8",
            )
            _, env = assemble(Config(base_dir=root, image_store_factory="images.py:build"))
            self.assertTrue(env.renderer.image_store.offline)
            _, env = assemble(Config(base_dir=root, image_store_factory="images.py:from_config"))
            self.assertEqual(env.renderer.image_store.root, root)

    def test_offline_local_image_mounts_block_traversal_and_network_fallback(self):
        import os
        from unittest.mock import patch
        from PIL import Image
        from oneuser.config import assemble, load_config
        from oneuser.environment import ImageStore, MissingAssetError
        from oneuser.environment import renderers

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mount_dir = root / "mirror" / "bucket"
            nested_dir = root / "mirror" / "nested"
            outside_file = root / "outside_secret.jpg"
            (mount_dir / "items").mkdir(parents=True)
            nested_dir.mkdir(parents=True)
            Image.new("RGB", (402, 874), color=(10, 20, 30)).save(mount_dir / "items/feed.jpg", format="JPEG")
            Image.new("RGB", (200, 300), color=(40, 50, 60)).save(nested_dir / "override.jpg", format="JPEG")
            Image.new("RGB", (100, 100), color=(99, 99, 99)).save(outside_file, format="JPEG")
            os.symlink(outside_file, mount_dir / "items/escape_link.jpg")

            with patch.object(renderers, "_read_remote_image", side_effect=AssertionError("Network called")):
                store = ImageStore(
                    root=root,
                    url_prefix_mounts={
                        "https://mirror.example.org/assets": mount_dir,
                        "https://mirror.example.org/assets/special/": nested_dir,
                        "https://img.alicdn.com/imgextra/": mount_dir,
                    },
                    offline=True,
                )
                self.assertEqual(
                    store.load("https://mirror.example.org/assets/items/feed.jpg").size,
                    (402, 874),
                )
                self.assertEqual(
                    store.load("https://mirror.example.org/assets/special/override.jpg").size,
                    (200, 300),
                )
                self.assertEqual(
                    store.load("https://img.alicdn.com/imgextra/items/feed.jpg").size,
                    (402, 874),
                )
                self.assertNotIn("mirror.example.org", store.allowed_hosts)

                for bad in (
                    "https://mirror.example.org/assets/items/missing.jpg",
                    "https://img.alicdn.com/imgextra/items/missing.jpg",
                    "https://img.alicdn.com/tps/unmounted_remote.jpg",
                    "https://mirror.example.org/other/feed.jpg",
                    "https://mirror.example.org/assets/../outside_secret.jpg",
                    "https://mirror.example.org/assets/%2e%2e/outside_secret.jpg",
                    "https://mirror.example.org/assets/items\\feed.jpg",
                    "https://mirror.example.org/assets/items/feed.jpg?token=1",
                    "https://mirror.example.org/assets/items/escape_link.jpg",
                ):
                    with self.subTest(bad=bad), self.assertRaises(MissingAssetError):
                        store.load(bad)

                cfg_file = root / "offline_mount.yaml"
                cfg_file.write_text(
                    "\n".join(
                        [
                            "modality: gui",
                            "offline_images: true",
                            "image_url_mounts:",
                            "  https://img.alicdn.com/imgextra/: mirror/bucket",
                        ]
                    ),
                    encoding="utf-8",
                )
                cfg = load_config(cfg_file)
                _, assembled_env = assemble(cfg)
                mounted_store = assembled_env.renderer.image_store
                self.assertIsNotNone(mounted_store)
                self.assertTrue(mounted_store.offline)
                self.assertEqual(
                    mounted_store.load("https://img.alicdn.com/imgextra/items/feed.jpg").size,
                    (402, 874),
                )
                with self.assertRaises(MissingAssetError):
                    mounted_store.load("https://img.alicdn.com/tps/blocked_in_offline.jpg")
