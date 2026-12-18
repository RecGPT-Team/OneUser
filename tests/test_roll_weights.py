import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from oneuser.training.roll import _finish


class RollWeights(unittest.TestCase):
    def test_only_complete_actor_or_student_exports_publish(self):
        first = "model-00001-of-00002.safetensors"
        second = "model-00002-of-00002.safetensors"
        index = "model.safetensors.index.json"
        shards = {
            index: json.dumps({"weight_map": {"a": first, "b": second}}).encode(),
            first: b"one",
        }
        for files, valid in (
            ({"optimizer.pt": b"state"}, False),
            (
                {
                    "pipeline/optimizer.pt": b"state",
                    "critic/model.safetensors": b"critic",
                },
                False,
            ),
            ({"dcp/.metadata": b"meta", "dcp/__0_0.distcp": b"state"}, False),
            ({**shards, f"critic/{second}": b"two"}, False),
            ({"model.safetensors": b"full", "dcp/__0_0.distcp": b"state"}, True),
            ({**shards, second: b"two"}, True),
        ):
            for mode in ("rl", "opd"):
                with (
                    self.subTest(mode=mode, files=list(files)),
                    TemporaryDirectory() as tmp,
                ):
                    run = Path(tmp).resolve()
                    checkpoint = run / "checkpoints/20260101-120000/checkpoint-2"
                    for name, data in files.items():
                        path = checkpoint / name
                        path.parent.mkdir(parents=True, exist_ok=True)
                        path.write_bytes(data)
                    output = {"checkpoint": str(checkpoint), "manifest": "oneuser.json"}
                    args = (output, run, run / f"{mode}.yaml")
                    if valid:
                        result = _finish(*args, actor_only=mode == "rl")
                        self.assertEqual(result.checkpoint_uri, checkpoint.as_uri())
                    else:
                        with self.assertRaises(RuntimeError):
                            _finish(*args, actor_only=mode == "rl")
                    self.assertEqual((run / "oneuser.json").exists(), valid)
