import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from examples.userarena.training_free.checkpoints import PROTOCOL, canonical, filenames, run_sessions


class SessionRecovery(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.people = [SimpleNamespace(session_id=f"s{n}") for n in range(4)]
        self.calls = []
        self.phase = "replay"

    def raw(self, tag):
        path = self.root / tag
        path.mkdir()
        (path / "run.json").write_bytes(canonical(dict(protocol=PROTOCOL, phase=self.phase,
                                                   method="abagent", model=tag)))
        (path / "model.json").write_bytes(canonical({"weights": "identical"}))
        return path

    def infer(self, s, path):
        self.calls.append(s.session_id)
        status, output, trajectory, log = filenames(self.phase)
        payload = canonical(dict(session_id=s.session_id, text="商品")) + b"\n"
        (path / output).write_bytes(payload)
        (path / trajectory).write_bytes(payload)
        (path / log).write_text("log\n")
        (path / status).write_bytes(canonical(dict(session_id=s.session_id,
                                      error="policy_error" if s.session_id == "s1" else "")) + b"\n")

    def run_phase(self, directory, prior=None, stop=False):
        def call(s, path):
            self.infer(s, path)
            if stop and s.session_id == "s2":
                raise InterruptedError("after partial output")
        result = run_sessions(directory, self.phase, self.people, call,
                              lambda rows: {"errors": sum(bool(r["error"]) for r in rows)}, prior)
        result["sessions"] = [s.session_id for s in self.people]
        (directory / "completed.json").write_bytes(canonical(result))
        return result

    def test_resume_local_sessions_after_interruption(self):
        for phase in ("replay", "rollout"):
            with self.subTest(phase=phase):
                self.phase = phase
                a, b, clean = [self.raw(phase + name) for name in ("a", "b", "clean")]
                with self.assertRaises(InterruptedError):
                    self.run_phase(a, stop=True)
                self.assertEqual(len(list((a / "checkpoints").glob("*.json"))), 2)
                self.assertFalse((a / "completed.json").exists())
                self.calls.clear()
                self.assertEqual(self.run_phase(b, a)["restored"], 2)
                self.assertEqual(self.calls, ["s2", "s3"])
                self.run_phase(clean)
                for name in filenames(phase) + ["metrics.json"]:
                    self.assertEqual((b / name).read_bytes(), (clean / name).read_bytes())
                self.assertEqual(json.loads((b / "metrics.json").read_bytes())["errors"], 1)
                self.calls.clear()
                self.run_phase(self.raw(phase + "full"), b)
                self.assertEqual(self.calls, [])

    def test_refuse_gaps_corruption_and_changed_model(self):
        a = self.raw("old")
        self.run_phase(a)
        self.calls.clear()
        b = self.raw("other")
        (b / "model.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "inputs differ"):
            self.run_phase(b, a)
        middle = a / "checkpoints/00002.json"
        data = middle.read_bytes()
        middle.write_bytes(data.replace(b"s1", b"s5"))
        with self.assertRaisesRegex(ValueError, "Corrupt"):
            self.run_phase(self.raw("corrupt"), a)
        middle.rename(a / "ignored")
        with self.assertRaisesRegex(ValueError, "Non-contiguous"):
            self.run_phase(self.raw("gap"), a)
        self.assertEqual(self.calls, [])
