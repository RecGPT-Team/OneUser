import json
import multiprocessing
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import yaml

from oneuser.training import sft, sft_shared, SFTExample
from oneuser.types import Block, Message


RECIPE = Path(__file__).resolve().parents[1] / "src/oneuser/recipes/sft/alignuser.yaml"


def _examples(names):
    for name in names:
        yield SFTExample(
            ("catalog", "1", name), 1, (Message("user", (Block("text", name),)),), "ok"
        )


def _rank(root, rank, launch, *, train=("a", "b"), val=("c",), port="29300"):
    with (
        patch.dict(
            os.environ,
            ONEUSER_MODEL_PATH=str(root),
            ONEUSER_RUN_DIR=str(root / "run"),
            RANK=str(rank),
            LOCAL_RANK="0",
            WORLD_SIZE="16",
            MASTER_ADDR="localhost",
            MASTER_PORT=port,
        ),
        patch.object(sft.subprocess, "run", side_effect=launch),
    ):
        return sft.LlamaFactoryTrainer().fit_sft(
            _examples(train), recipe=RECIPE, validation_examples=_examples(val)
        )


def _first_worker(root, preparing, release, joined):
    def train():
        preparing.set()
        if not release.wait(15):
            raise TimeoutError("Second rank did not enter the shared directory")
        yield from ("a", "b")

    def launch(*args, **kwargs):
        if not joined.wait(15):
            raise TimeoutError("Second rank did not reach the trainer")

    _rank(root, 15, launch, train=train())


@unittest.skipUnless(os.name == "posix", "Distributed SFT requires POSIX file locks")
class SharedSFT(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        (self.root / "config.json").write_text("{}")
        self.run = self.root / "run"

    def test_nonzero_rank_publishes_once_while_rank_zero_waits(self):
        ctx = multiprocessing.get_context("spawn")
        preparing, release, joined = ctx.Event(), ctx.Event(), ctx.Event()
        first = ctx.Process(
            target=_first_worker, args=(self.root, preparing, release, joined)
        )
        wait = sft_shared._wait_for_publisher

        def observe(ready):
            self.assertFalse(ready.exists())
            self.assertFalse((self.run / "llamafactory_sft.yaml").exists())
            release.set()
            wait(ready)

        def launch(command, **kwargs):
            cfg = yaml.safe_load(Path(command[-1]).read_text())
            data = Path(cfg["dataset_dir"])
            self.assertEqual(data, self.run / "dataset")
            for split, names in (("train", ["a", "b"]), ("val", ["c"])):
                rows = (data / f"{split}.jsonl").read_text().splitlines()
                self.assertEqual(
                    [json.loads(row)["session_key"][-1] for row in rows], names
                )
            step = yaml.safe_load(RECIPE.read_text())["expected_final_step"]
            checkpoint = self.run / "model" / f"checkpoint-{step}"
            checkpoint.mkdir(parents=True)
            (checkpoint / "model.safetensors").write_bytes(b"weights")
            (checkpoint / "trainer_state.json").write_text(
                json.dumps({"global_step": step})
            )
            joined.set()

        first.start()
        try:
            self.assertTrue(preparing.wait(15))
            with (
                patch.object(
                    sft, "prepare_sft", side_effect=AssertionError("second write")
                ),
                patch.object(sft_shared, "_WAIT_SECONDS", 10),
                patch.object(sft_shared, "_wait_for_publisher", side_effect=observe),
            ):
                result = _rank(self.root, 0, launch)
                self.assertEqual(result.run_manifest, self.run / "oneuser.json")
                self.assertTrue(result.run_manifest.is_file())
        finally:
            release.set()
            joined.set()
            first.join(15)
            if first.is_alive():
                first.terminate()
                first.join()
        self.assertEqual(first.exitcode, 0)

    def test_reject_different_inputs_duplicate_rank_and_reused_directory(self):
        def launch(*args, **kwargs):
            for change in (
                {"port": "29301"},
                {"train": ("a", "x")},
                {"val": ("z",)},
                {"train": ("a",), "val": ("b", "c")},
            ):
                with (
                    self.subTest(change=change),
                    self.assertRaisesRegex(ValueError, "differs"),
                ):
                    _rank(self.root, 2, self.fail, **change)
            with self.assertRaises(FileExistsError):
                _rank(self.root, 1, self.fail)
            config = self.run / "llamafactory_sft.yaml"
            original = config.read_bytes()
            config.write_text("stage: altered")
            with self.assertRaisesRegex(ValueError, "configuration"):
                _rank(self.root, 2, self.fail)
            config.write_bytes(original)
            data = self.run / "dataset/train.jsonl"
            original = data.read_bytes()
            data.write_bytes(original.replace(b'"ok"', b'"no"'))
            self.assertNotEqual(original, data.read_bytes())
            with self.assertRaisesRegex(ValueError, "differs"):
                _rank(self.root, 2, self.fail)
            data.write_bytes(original)

        self.assertIsNone(_rank(self.root, 1, launch))
        with self.assertRaisesRegex(FileExistsError, "Previous SFT run"):
            _rank(self.root, 2, self.fail)

    def test_failed_preparation_stops_followers(self):
        with self.assertRaisesRegex(ValueError, "No teacher samples"):
            _rank(self.root, 1, self.fail, val=())
        with self.assertRaisesRegex(RuntimeError, "preparation failed"):
            _rank(self.root, 2, self.fail)
        self.assertFalse((self.run / "dataset").exists())
        self.assertFalse((self.run / "llamafactory_sft.yaml").exists())

    def test_wait_is_bounded(self):
        (self.run / ".sft").mkdir(parents=True)
        with (
            patch.object(sft_shared, "_WAIT_SECONDS", 0),
            self.assertRaises(TimeoutError),
        ):
            _rank(self.root, 2, self.fail)

    def test_stale_model_directory_is_not_reused(self):
        prior = self.run / "model/checkpoint-1"
        prior.mkdir(parents=True)
        with self.assertRaises(FileExistsError):
            _rank(self.root, 1, self.fail)
        self.assertTrue(prior.is_dir())
        self.assertFalse((self.run / "dataset").exists())
