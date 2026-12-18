import base64
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


ROOT = Path(__file__).resolve().parents[1]
CONFIG = Path("examples/training/prepare_sft.yaml")


class TrainingExampleTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name).resolve()
        self.run_dir = self.work / "runs/training-example"
        self.samples = self.run_dir / "teacher.jsonl"
        self.dataset = self.run_dir / "dataset"
        (self.work / CONFIG.parent).mkdir(parents=True)
        shutil.copyfile(ROOT / CONFIG, self.work / CONFIG)
        self.invoke(ROOT / "examples/export_teacher.py", self.samples)

    def invoke(self, *args, check=True):
        result = subprocess.run(
            [sys.executable, *args],
            cwd=self.work,
            env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
            text=True,
            capture_output=True,
            timeout=30,
        )
        if check:
            self.assertEqual(result.returncode, 0, result.stderr)
        return result

    def test_exported_frames_match_their_training_turns(self):
        result = self.invoke("-m", "oneuser", "run", CONFIG)
        self.assertEqual(Path(result.stdout.strip()), self.dataset)
        metadata = self.dataset / "dataset_info.json"
        info = json.loads(metadata.read_text(encoding="utf-8"))["oneuser_train"]
        self.assertEqual(info["formatting"], "sharegpt")
        self.assertEqual(info["columns"]["messages"], "conversations")
        data = self.dataset / info["file_name"]
        examples = [json.loads(line) for line in data.read_text(encoding="utf-8").splitlines()]
        raw = [json.loads(line) for line in self.samples.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(raw), 5)
        expected_files = set()
        for turn, (source, row) in enumerate(zip(raw, examples, strict=True), 1):
            with self.subTest(turn=turn):
                self.assertEqual(row["session_key"], ["catalog", "1", source["session_id"]])
                self.assertEqual(row["step"], turn)
                self.assertEqual(row["step"], source["step"])
                self.assertEqual(
                    row["conversations"][-1],
                    {"role": "assistant", "content": source["response"]},
                )
                self.assertEqual(row["conversations"][-2]["content"].count("<image>"), 1)
                [url] = [
                    part["image_url"]["url"]
                    for message in source["messages"]
                    for part in message["content"]
                    if part["type"] == "image_url"
                ]
                payload = base64.b64decode(url.split(",", 1)[1], validate=True)
                name = f"images/{sha256(payload).hexdigest()}.png"
                self.assertEqual(row["images"], [name])
                self.assertEqual((self.dataset / name).read_bytes(), payload)
                expected_files.add(self.dataset / name)
        self.assertEqual(set((self.dataset / "images").iterdir()), expected_files)

    def test_invalid_final_frame_leaves_no_partial_dataset(self):
        lines = self.samples.read_text(encoding="utf-8").splitlines()
        last = json.loads(lines[-1])
        frame = next(p for m in last["messages"] for p in m["content"] if p["type"] == "image_url")
        frame["image_url"]["url"] = "missing.png"
        lines[-1] = json.dumps(last)
        self.samples.write_text("\n".join(lines) + "\n", encoding="utf-8")
        result = self.invoke("-m", "oneuser", "run", CONFIG, check=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Expected base64 data:image URL", result.stderr)
        self.assertFalse(self.dataset.exists())
        self.assertTrue(self.samples.is_file())
