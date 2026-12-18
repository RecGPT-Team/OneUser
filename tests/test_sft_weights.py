import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from oneuser.training.sft import _finish_sft


INDEX = "model.safetensors.index.json"
FIRST = "model-00001-of-00002.safetensors"
SECOND = "model-00002-of-00002.safetensors"


def weight_index(first, second):
    return json.dumps(
        {"weight_map": {"a.weight": first, "a.bias": first, "b.weight": second}}
    ).encode()


class SFTWeights(unittest.TestCase):
    def check_manifest(self, files, *, valid):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            checkpoint = root / "model" / "checkpoint-1"
            manifest = root / "oneuser.json"
            recipe = root / "sft.yaml"
            for name, content in files.items():
                path = checkpoint / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(content)
            if valid:
                result = _finish_sft(checkpoint, manifest, recipe)
                self.assertEqual(result.run_manifest, manifest)
                record = json.loads(manifest.read_text(encoding="utf-8"))
                self.assertEqual(record["checkpoint"], str(checkpoint))
            else:
                with self.assertRaises(RuntimeError):
                    _finish_sft(checkpoint, manifest, recipe)
                self.assertFalse(manifest.exists())

    def test_full_model_and_indexed_shards(self):
        for stem, suffix in (("model", "safetensors"), ("pytorch_model", "bin")):
            with self.subTest(format=suffix):
                model = f"{stem}.{suffix}"
                self.check_manifest(
                    {model: b"weights", "optimizer.pt": b"state"}, valid=True
                )
                first = f"{stem}-00001-of-00002.{suffix}"
                second = f"{stem}-00002-of-00002.{suffix}"
                self.check_manifest(
                    {
                        f"{model}.index.json": weight_index(first, second),
                        first: b"one",
                        second: b"two",
                    },
                    valid=True,
                )

    def test_optimizer_only_does_not_publish(self):
        self.check_manifest({"optimizer.pt": b"state"}, valid=False)

    def test_training_state_and_partial_models_do_not_publish(self):
        for files in (
            {"optimizer.pt": b"state", "training_args.bin": b"args"},
            {"global_step1/optimizer.pt": b"state", "trainer_state.json": b"{}"},
            {"nested/model.safetensors": b"weights"},
            {"adapter_model.safetensors": b"adapter"},
            {"model.safetensors": b"", "optimizer.pt": b"state"},
            {FIRST: b"one", SECOND: b"two"},
        ):
            with self.subTest(files=list(files)):
                self.check_manifest(files, valid=False)

    def test_missing_and_empty_shards_do_not_publish(self):
        files = {INDEX: weight_index(FIRST, SECOND), FIRST: b"one"}
        for extra in ({}, {SECOND: b""}, {"model.safetensors": b"weights"}):
            with self.subTest(extra=extra):
                self.check_manifest({**files, **extra}, valid=False)

    def test_invalid_index_does_not_publish(self):
        for index in (
            b"{",
            b"[]",
            b"{}",
            b'{"weight_map": {}}',
            b'{"weight_map": {"a": []}}',
            weight_index(FIRST, FIRST),
            weight_index(FIRST, "optimizer.pt"),
            weight_index(FIRST, "../" + SECOND),
        ):
            with self.subTest(index=index):
                self.check_manifest(
                    {
                        INDEX: index,
                        FIRST: b"one",
                        "optimizer.pt": b"state",
                        "../" + SECOND: b"two",
                    },
                    valid=False,
                )
