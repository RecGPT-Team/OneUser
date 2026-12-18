from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from oneuser import (
    ASSETS,
    Block,
    Config,
    ForwardKLOPD,
    GKDOPD,
    Message,
    OneUserRLEpisode,
    ReverseKLOPD,
    TrustRegionOPD,
    assemble,
    build_opd_objective,
    load_catalog_session,
)
from oneuser.training import SFTExample, prepare_sft
from oneuser.training.opd import action_class_weights, trust_region_teacher
from oneuser.training.roll_env import _observation


class TrainingTests(unittest.TestCase):
    def test_sft_image_order_and_teacher(self):
        message = Message(
            "user",
            (
                Block("text", "first"),
                Block("image", str(ASSETS / "flask.jpg")),
                Block("text", "then"),
                Block("image", str(ASSETS / "cup.jpg")),
            ),
        )
        example = SFTExample(
            ("catalog", "v1", "s1"),
            1,
            (Message("system", (Block("text", "system"),)), message),
            "answer",
        )
        with tempfile.TemporaryDirectory() as directory:
            path = prepare_sft([example], Path(directory) / "data")
            row = json.loads((path / "train.jsonl").read_text())
            self.assertEqual(row["system"], "system")
            self.assertEqual(
                row["conversations"],
                [
                    {"role": "user", "content": "first<image>then<image>"},
                    {"role": "assistant", "content": "answer"},
                ],
            )
            self.assertEqual(
                [(path / n).read_bytes() for n in row["images"]],
                [(ASSETS / n).read_bytes() for n in ("flask.jpg", "cup.jpg")],
            )
            with self.assertRaises(FileExistsError):
                prepare_sft([example], path)

    def test_invalid_sft_is_atomic(self):
        example = SFTExample(
            ("c", "1", "s"), 1, (Message("user", (Block("text", "<image>"),)),), "a"
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data"
            with self.assertRaises(ValueError):
                prepare_sft([example], path)
            self.assertFalse(path.exists())

    def test_rl_settlement(self):
        agent, env = assemble(Config(modality="gui"))
        settlements = []

        def reward(previous, result):
            del previous
            settlements.append((result.terminated, result.truncated))
            return float(result.terminated or result.truncated)

        episode = OneUserRLEpisode(
            [load_catalog_session()], env, agent, reward, max_attempts=2
        )
        messages, _ = episode.reset(seed=10, session_index=0)
        inputs = _observation(messages)
        self.assertEqual(len(inputs["image"]), 1)
        self.assertFalse(episode.step("invalid")[3])
        _, r, ended, truncated, _ = episode.step("invalid")
        self.assertEqual((r, ended, truncated), (1.0, False, True))
        with self.assertRaises(RuntimeError):
            episode.truncate("already settled")
        episode.reset(seed=10, session_index=0)
        self.assertEqual(
            episode.step('{"name":"end","arguments":{}}')[1:4], (1.0, True, False)
        )
        episode.reset(seed=10, session_index=0)
        self.assertEqual(episode.truncate("context limit")[1:4], (1.0, False, True))
        self.assertEqual(len(settlements), 4)

    def test_opd_family_objectives_and_trust_region(self):
        same_logits = [[[2.0, 0.5, -1.0], [0.1, 1.4, -0.3]]]
        diff_student = [[[-1.0, 0.5, 2.2], [1.5, -0.8, 0.2]]]
        mask = [[True, True]]

        fkl = build_opd_objective("forward_kl")
        rkl = build_opd_objective("reverse_kl")
        gkd = build_opd_objective("gkd", beta=0.5)
        self.assertIsInstance(fkl, ForwardKLOPD)
        self.assertIsInstance(rkl, ReverseKLOPD)
        self.assertIsInstance(gkd, GKDOPD)

        for op in (fkl, rkl, gkd):
            zero_res = op.compute(same_logits, same_logits, mask)
            self.assertAlmostEqual(zero_res.distillation, 0.0, places=9)
            pos_res = op.compute(diff_student, same_logits, mask)
            self.assertGreater(pos_res.distillation, 0.0)

        v_fkl = fkl.compute(diff_student, same_logits, mask).distillation
        v_rkl = rkl.compute(diff_student, same_logits, mask).distillation
        v_gkd = gkd.compute(diff_student, same_logits, mask).distillation
        self.assertNotAlmostEqual(v_fkl, v_rkl, places=4)
        self.assertLess(v_gkd, max(v_fkl, v_rkl))

        privileged = [[[8.0, -3.0, -4.0], [-3.0, 7.0, -2.0]]]
        _, scales, kls = trust_region_teacher(privileged, same_logits, kl_budget=0.02)
        self.assertTrue(all(k <= 0.02 + 1e-6 for row in kls for k in row))
        self.assertTrue(all(0.0 < s < 1.0 for row in scales for s in row))

        tr_opd = build_opd_objective("trust_region", trust_region_kl=0.02, gold_coefficient=0.1)
        self.assertIsInstance(tr_opd, TrustRegionOPD)
        tr_loss = tr_opd.compute(
            diff_student,
            same_logits,
            mask,
            privileged_teacher_logits=privileged,
            gold_student_logits=diff_student,
            gold_token_ids=[[0, 1]],
            gold_mask=mask,
        )
        self.assertGreater(tr_loss.distillation, 0.0)
        self.assertGreater(tr_loss.supervised, 0.0)
        self.assertLessEqual(tr_loss.guidance_kl_mean, 0.02 + 1e-6)
        self.assertAlmostEqual(
            tr_loss.total, tr_loss.distillation + 0.1 * tr_loss.supervised, places=9
        )

        weights = action_class_weights(
            ["scroll_down", "scroll_down", "purchase"],
            {"scroll_down": 0.9, "purchase": 0.02},
            cap=2.0,
        )
        w_list = [ float(x) for x in weights ]
        self.assertAlmostEqual(sum(w_list) / len(w_list), 1.0, places=5)
        self.assertTrue(all(x <= 2.0 + 1e-9 for x in w_list))

    def test_sft_and_teacher_roundtrip_with_video_and_audio_blocks(self):
        import wave
        from oneuser.training import read_teacher_examples
        from oneuser.training.supervision import serialize_message_block

        with tempfile.TemporaryDirectory() as directory:
            tmp = Path(directory)
            wav_file = tmp / "voice.wav"
            with wave.open(str(wav_file), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(8000)
                wf.writeframes(b"\x02\x00" * 64)

            user_msg = Message(
                "user",
                (
                    Block("text", "obs:"),
                    Block("image", str(ASSETS / "flask.jpg")),
                    Block("video", str(ASSETS / "flask.webm")),
                    Block("audio", str(wav_file)),
                ),
            )
            raw_jsonl = tmp / "mm_teacher.jsonl"
            raw_jsonl.write_text(
                json.dumps(
                    {
                        "session_id": "s-omni",
                        "step": 1,
                        "messages": [
                            {
                                "role": "user",
                                "content": [serialize_message_block(b) for b in user_msg.content],
                            }
                        ],
                        "response": '{"action":{"name":"end","arguments":{}}}',
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            loaded = list(read_teacher_examples(raw_jsonl))
            self.assertEqual([b.kind for b in loaded[0].messages[0].content], ["text", "image", "video", "audio"])

            out_dir = prepare_sft(loaded, tmp / "omni_sft")
            row = json.loads((out_dir / "train.jsonl").read_text())
            self.assertEqual(row["conversations"][0]["content"], "obs:<image><video><audio>")
            self.assertEqual(len(row["images"]), 1)
            self.assertEqual(len(row["videos"]), 1)
            self.assertEqual(len(row["audios"]), 1)
            info = json.loads((out_dir / "dataset_info.json").read_text())
            self.assertIn("videos", info["oneuser_train"]["columns"])
            self.assertIn("audios", info["oneuser_train"]["columns"])
