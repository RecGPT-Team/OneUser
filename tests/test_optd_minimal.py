from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import Mock

if importlib.util.find_spec("torch") is None:
    raise unittest.SkipTest("The OPTD numerical tests require PyTorch")

import torch

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("optd_minimal", ROOT / "examples/training/optd_minimal.py")
optd_minimal = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(optd_minimal)

from oneuser.training.opd.adapter import OPDTrainerAdapter, TorchBackend, TrainingState
from oneuser.training.opd.objectives import (
    action_class_weights,
    generalized_jsd_loss,
    supervised_action_loss,
    trust_region_teacher,
)


def make_hints(sid):
    return [
        {"type": "preference", "content": "偏好 低价", "confidence": 0.9, "evidence_steps": [1]},
        {"type": "concern", "content": "担心质量", "confidence": 0.8, "evidence_steps": [2]},
        {"type": "decision_state", "content": "比较阶段", "confidence": 0.7, "evidence_steps": [3]},
    ]


class FakeTokenizer:
    eos_token_id = 10
    pad_token_id = 0

    def encode(self, text, add_special_tokens=False):
        return [ord(character) % 9 + 1 for character in text]


class FakeProcessor:
    tokenizer = FakeTokenizer()

    def __init__(self):
        self.last_text = None
        self.last_messages = None

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        self.last_messages = messages
        parts = []
        for message in messages:
            content = message["content"]
            if isinstance(content, str):
                parts.append(content)
            else:
                parts.append("".join(block.get("text", "<image>") for block in content))
        return "|".join(parts) + ("|gen" if add_generation_prompt else "")

    def __call__(self, text, images=None, return_tensors="pt"):
        self.last_text = text
        ids = torch.tensor([[ord(character) % 97 + 1 for character in text]])
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

    def assembled_text(self):
        return "".join(
            block.get("text", "<image>")
            for block in self.last_messages[0]["content"]
        )


def make_records():
    records = []
    for i in range(20):
        records.append(
            {"session_id": "s1", "prompt": f"p{i}", "response": json.dumps({"action": {"type": "click"}}), "image": []}
        )
    for i in range(5):
        records.append(
            {"session_id": "s2", "prompt": f"q{i}", "response": json.dumps({"action": {"type": "end"}}), "image": []}
        )
    return records


class GoldenEquivalenceTests(unittest.TestCase):
    def test_paper_loss_combination_matches_reference_goldens(self):
        torch.manual_seed(0)
        student = torch.randn(4, 5, 7, dtype=torch.float64)
        privileged = torch.randn(4, 5, 7, dtype=torch.float64) * 3
        base = torch.randn(4, 5, 7, dtype=torch.float64)
        mask = torch.ones(4, 5, dtype=torch.bool)
        mask[3, 3:] = False
        guided, scales, kls = trust_region_teacher(privileged, base, kl_budget=0.02)
        self.assertTrue(torch.all(scales >= 0) and torch.all(scales <= 1))
        self.assertTrue(torch.all(kls <= 0.02 + 1e-12))
        kd = sum(
            generalized_jsd_loss(student[i : i + 1], guided[i : i + 1], mask[i : i + 1], beta=0.5) / 4
            for i in range(4)
        )
        self.assertAlmostEqual(float(kd), 0.15400278870679812, delta=1e-12)

        labels = ["click", "scroll_down", "click", "end"]
        frequencies = {"click": 0.5, "scroll_down": 0.3, "end": 0.2}
        weights = action_class_weights(labels, frequencies, 0.5, 2.0)
        expected = [0.82099560317627, 1.0599007661370687, 0.82099560317627, 1.2981080275103911]
        for value, target in zip(weights.tolist(), expected):
            self.assertAlmostEqual(value, target, delta=1e-12)

        gold_ids = torch.randint(0, 7, (4, 6))
        gold_mask = torch.ones(4, 6, dtype=torch.bool)
        gold_mask[2, 4:] = False
        gold_logits = torch.randn(4, 6, 7, dtype=torch.float64)
        gt = sum(
            float(weights[i])
            * supervised_action_loss(gold_logits[i : i + 1], gold_ids[i : i + 1], gold_mask[i : i + 1])
            / 4
            for i in range(4)
        )
        self.assertAlmostEqual(float(gt), 2.2231440286490742, delta=1e-12)
        self.assertAlmostEqual(float(kd) + 0.1 * float(gt), 0.37631719157170557, delta=1e-12)


class SamplingTests(unittest.TestCase):
    def test_reservoir_matches_reference_goldens(self):
        pools = optd_minimal.reservoir(make_records(), random.Random(42), limit=8)
        self.assertEqual([row["prompt"] for row in pools["s1"]], ["p19", "p18", "p16", "p15", "p10", "p5", "p6", "p7"])
        self.assertEqual([row["prompt"] for row in pools["s2"]], ["q0", "q1", "q2", "q3", "q4"])
        self.assertEqual(optd_minimal.sampling_class_frequencies(pools), {"click": 0.5, "end": 0.5})

    def test_state_draws_match_reference_goldens(self):
        pools = optd_minimal.reservoir(make_records(), random.Random(42), limit=8)
        hints = {"s1": make_hints("s1"), "s2": make_hints("s2")}
        rounds = optd_minimal.training_rounds(200, 20, 42)
        step, rng, save = next(rounds)
        self.assertEqual((step, save), (0, False))
        first = optd_minimal.sample_states(
            pools, sorted(pools), hints, rng, FakeProcessor(), ".", 16, 4096, 512,
        )
        self.assertEqual(
            [row["prompt"] for row, *_ in first],
            ["p19", "q1", "p16", "p18", "q0", "p18", "p15", "p15", "q1", "q4", "q0", "p6", "q2", "p15", "q0", "p6"],
        )
        step, rng, save = next(rounds)
        self.assertEqual((step, save), (1, False))
        states = optd_minimal.sample_states(
            pools, sorted(pools), hints, rng,
            FakeProcessor(), ".", 16, 4096, 512,
        )
        self.assertEqual(
            [row["prompt"] for row, *_ in states],
            ["q3", "q1", "q3", "q1", "q1", "q4", "p10", "q1", "p7", "q4", "q2", "p18", "p16", "q2", "q1", "q3"],
        )

    def test_checkpoint_rounds(self):
        rounds = list(optd_minimal.training_rounds(200, 20, 42))
        self.assertEqual([step for step, _, _ in rounds], list(range(200)))
        self.assertEqual([step for step, _, save in rounds if save], [*range(20, 200, 20), 199])

    def test_teacher_length_does_not_change_state_draws(self):
        row = make_records()[0]
        hints = {"s1": make_hints("s1")}
        processor = FakeProcessor()
        teacher = optd_minimal.privileged_context(row, hints["s1"], processor, ".")
        limit = len(teacher["input_ids"]) + 2
        states = optd_minimal.sample_states(
            {"s1": [row]}, ["s1"], hints, random.Random(42), processor, ".", 1, limit, 64,
        )
        selected, student, privileged, _ = states[0]
        self.assertIs(selected, row)
        self.assertLessEqual(len(student["input_ids"]) + 64, limit)
        self.assertEqual(len(privileged["input_ids"]) + 2, limit)

    def test_reservoir_rejects_malformed_rows(self):
        bad = {"session_id": "s1", "prompt": "<image>", "response": json.dumps({"action": {"type": "click"}}), "image": []}
        with self.assertRaises(ValueError):
            optd_minimal.reservoir([bad], random.Random(0))
        bad = dict(bad, prompt="text", image=["a"] * 7)
        with self.assertRaises(ValueError):
            optd_minimal.reservoir([bad], random.Random(0))
        bad = dict(bad, image=[], response=json.dumps({"other": 1}))
        with self.assertRaises(ValueError):
            optd_minimal.reservoir([bad], random.Random(0))


class PromptTests(unittest.TestCase):
    def test_privileged_prompt_exact_text(self):
        row = {"session_id": "s1", "prompt": "观察历史", "response": "{}", "image": []}
        processor = FakeProcessor()
        hint = [{"type": entry["type"], "content": entry["content"], "confidence": entry["confidence"]} for entry in make_hints("s1")]
        context = optd_minimal.privileged_context(row, hint, processor, ".")
        expected = "\n\n".join(
            (
                optd_minimal.INTENT_HEADER + json.dumps(hint, ensure_ascii=False),
                optd_minimal.TURN_TRANSITION,
                row["prompt"],
            )
        )
        self.assertEqual(processor.assembled_text(), expected)
        self.assertNotIn("evidence_steps", processor.last_text)
        self.assertIsNotNone(context)

    def test_encode_row_appends_eos_and_rejects_budget(self):
        row = {"session_id": "s1", "prompt": "p", "response": json.dumps({"action": {"type": "click"}}), "image": []}
        context, gold = optd_minimal.encode_row(row, FakeProcessor(), ".", 4096, 512)
        self.assertEqual(int(gold[-1]), FakeTokenizer.eos_token_id)
        self.assertEqual(len(gold), len(FakeTokenizer().encode(row["response"])) + 1)
        self.assertIsNone(optd_minimal.encode_row(row, FakeProcessor(), ".", 4096, 2))
        self.assertIsNone(optd_minimal.encode_row(row, FakeProcessor(), ".", 8, 512))

    def test_anchor_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "anchors.jsonl"
            record = {"schema_version": 2, "session_id": "s1", "intent_anchors": make_hints("s1")}
            path.write_text(json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")
            hints = optd_minimal.load_anchor_hints(path)
            self.assertEqual(hints["s1"][0], {"type": "preference", "content": "偏好 低价", "confidence": 0.9})
            bad = dict(record, schema_version=1)
            path.write_text(json.dumps(bad) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                optd_minimal.load_anchor_hints(path)
            path.write_text(json.dumps(record) + "\n" + json.dumps(record) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                optd_minimal.load_anchor_hints(path)
            short = dict(record, intent_anchors=make_hints("s1")[:2])
            path.write_text(json.dumps(short) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                optd_minimal.load_anchor_hints(path)


class AdapterIntegrationTests(unittest.TestCase):
    def test_freeze_matches_only_the_vision_tower(self):
        student = torch.nn.Module()
        student.model = torch.nn.Module()
        student.model.visual = torch.nn.Sequential(torch.nn.Linear(2, 2))
        student.model.visual_extra = torch.nn.Linear(2, 2)
        student.model.language_model = torch.nn.Linear(2, 2)
        optd_minimal.freeze_vision_tower(student)
        for name, parameter in student.named_parameters():
            self.assertEqual(parameter.requires_grad, not name.startswith("model.visual."))
        with self.assertRaisesRegex(ValueError, "No vision parameters"):
            optd_minimal.freeze_vision_tower(student, "missing")

    def test_overflow_masks_only_distillation_and_preserves_gold_weights(self):
        student, teacher, optimizer = Mock(), Mock(), Mock()
        logits = torch.nn.Parameter(torch.tensor([[[1.0, -1.0]]], dtype=torch.float64))
        student.model.parameters.return_value = [logits]
        student.generate.side_effect = [torch.tensor([0, 1, 0]), torch.tensor([1, 0])]
        student.score.side_effect = lambda context, response: logits.expand(1, len(response), 2)
        target = torch.zeros(1, 2, 2, dtype=torch.float64)
        teacher.score.return_value = target
        states = [
            TrainingState("a", "a", "hint-a", torch.tensor([1]), teacher_response_budget=2),
            TrainingState("b", "b", "hint-b", torch.tensor([0]), teacher_response_budget=2),
        ]
        result = OPDTrainerAdapter(student, teacher).step(states, optimizer, gold_weights=torch.tensor([1.5, 0.5]))
        self.assertEqual(result.sampled_token_ids, ((0, 1, 0), (1, 0)))
        self.assertEqual([call.args[0] for call in teacher.score.call_args_list], ["b", "hint-b"])
        kd = generalized_jsd_loss(
            logits.expand(1, 2, 2), target.log_softmax(-1), torch.ones(1, 2, dtype=torch.bool),
        )
        nll = -logits.log_softmax(-1)[0, 0]
        gt = (1.5 * nll[1] + 0.5 * nll[0]) / 2
        self.assertAlmostEqual(result.distillation, kd.item())
        self.assertAlmostEqual(result.supervised, gt.item())
        expected, = torch.autograd.grad(kd + 0.1 * gt, logits)
        torch.testing.assert_close(logits.grad, expected)
        optimizer.step.assert_called_once()

    def test_no_valid_teacher_target_stops_before_update(self):
        student, teacher, optimizer = Mock(), Mock(), Mock()
        student.generate.return_value = torch.tensor([1])
        state = TrainingState("a", "a", "hint", torch.tensor([1]), teacher_response_budget=0)
        with self.assertRaisesRegex(ValueError, "No valid teacher targets"):
            OPDTrainerAdapter(student, teacher).step([state], optimizer)
        teacher.score.assert_not_called()
        student.score.assert_not_called()
        optimizer.step.assert_not_called()

    def test_prepare_multimodal(self):
        context = {"input_ids": torch.tensor([1, 2, 3]), "pixel_values": torch.zeros(1)}
        prepared = optd_minimal.prepare_multimodal(context, torch.tensor([4, 5]))
        self.assertEqual(prepared.response_start, 3)
        self.assertEqual(prepared.inputs["input_ids"].tolist(), [[1, 2, 3, 4, 5]])
        self.assertIn("pixel_values", prepared.inputs)

    def test_clipped_optimizer_bounds_grad_norm(self):
        parameter = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
        optimizer = torch.optim.SGD([parameter], lr=0.1)
        clipped = optd_minimal.ClippedOptimizer(optimizer, [parameter], 1.0)
        parameter.grad = torch.tensor([30.0, 40.0])
        clipped.step()
        self.assertLessEqual(float(torch.norm(parameter.grad)), 1.0 + 1e-6)

    def test_tiny_end_to_end_update(self):
        try:
            from transformers import LlamaConfig, LlamaForCausalLM
        except ImportError:
            self.skipTest("transformers is not installed")
        torch.manual_seed(1)
        config = LlamaConfig(
            vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
            num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=128,
        )
        student = LlamaForCausalLM(config)
        teacher = LlamaForCausalLM(config)
        teacher_before = [p.detach().clone() for p in teacher.parameters()]
        generation_kwargs = {
            "do_sample": True, "temperature": 0.8, "top_p": 0.95, "top_k": 0,
            "max_new_tokens": 8, "pad_token_id": 0,
        }
        adapter = OPDTrainerAdapter(
            TorchBackend(student, prepare=optd_minimal.prepare_multimodal, generation_kwargs=generation_kwargs),
            TorchBackend(teacher, prepare=optd_minimal.prepare_multimodal),
        )
        states = [
            TrainingState("s1", {"input_ids": torch.tensor([1, 2, 3])}, {"input_ids": torch.tensor([1, 2, 3, 4, 5])}, torch.tensor([6, 7])),
            TrainingState("s2", {"input_ids": torch.tensor([2, 3, 4])}, {"input_ids": torch.tensor([2, 3, 4, 5, 6])}, torch.tensor([7, 8])),
        ]
        optimizer = torch.optim.AdamW(student.parameters(), lr=1e-4)
        clipped = optd_minimal.ClippedOptimizer(optimizer, student.parameters(), 1.0)
        before = [p.detach().clone() for p in student.parameters()]
        result = adapter.step(states, clipped, gold_weights=torch.tensor([1.0, 1.0]))
        self.assertEqual(result.states, 2)
        self.assertTrue(torch.isfinite(torch.tensor(result.loss)))
        self.assertGreater(result.distillation, 0.0)
        self.assertTrue(any(not torch.equal(a, b) for a, b in zip(before, student.parameters())))
        for before_p, after_p in zip(teacher_before, teacher.parameters()):
            self.assertTrue(torch.equal(before_p, after_p))
            self.assertFalse(after_p.requires_grad)


if __name__ == "__main__":
    unittest.main()
