"""One immutable, ordered checkpoint per finished session, including policy errors."""
from __future__ import annotations

from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

PROTOCOL = "oneuser-native-v2"


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def atomic(path: Path, data: bytes):
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_bytes(data)
    tmp.replace(path)


def run_identity(raw):
    run = json.loads((raw / "run.json").read_bytes())
    model = json.loads((raw / "model.json").read_bytes())
    identity = {k: v for k, v in run.items() if k not in ("model", "embedding")}
    if identity.get("protocol") != PROTOCOL:
        raise ValueError("Incompatible checkpoint protocol")
    return sha256(canonical([identity, model])).hexdigest()


def filenames(phase):
    stem = {"replay": "replay", "rollout": "eval"}[phase]
    return [stem + suffix for suffix in
            ("_sessions.jsonl", "_outputs.jsonl", "_trajectory.jsonl", "_trace.log")]


def verify(data, identity, index, session_id, previous, names):
    row = json.loads(data)
    checksum = row.pop("sha256")
    if sha256(canonical(row)).hexdigest() != checksum:
        raise ValueError("Corrupt session checkpoint")
    if (row["identity"], row["index"], row["session_id"], row["previous"]) != (
            identity, index, session_id, previous):
        raise ValueError("Wrong method, phase, session order or checkpoint lineage")
    files = row["files"]
    if set(files) != set(names):
        raise ValueError("Incomplete session payload")
    for name in names[:3]:
        lines = files[name].splitlines(keepends=True)
        if any(not line.endswith("\n") or json.loads(line)["session_id"] != session_id for line in lines):
            raise ValueError("Incomplete or foreign session record")
    record = json.loads(files[names[0]])
    return checksum, files, record


def run_sessions(output, phase, cohort, run_one, aggregate, resume_from=None):
    """Keep the full population and a single policy. Only skip verified sessions."""
    names = filenames(phase)
    identity = run_identity(output)
    journal = output / "checkpoints"
    journal.mkdir()
    prior = []
    if resume_from is not None:
        if run_identity(resume_from) != identity:
            raise ValueError("Resume inputs differ from the current run")
        prior = sorted((resume_from / "checkpoints").glob("*.json"))
        if not prior or len(prior) > len(cohort):
            raise ValueError("Invalid checkpoint count")
    previous = ""
    records = []
    with ExitStack() as stack:
        writers = {n: stack.enter_context((output / n).open("xb")) for n in names}
        for i, session in enumerate(cohort, 1):
            sid = session.session_id
            target = journal / f"{i:05d}.json"
            if i <= len(prior):
                if prior[i-1].name != target.name:
                    raise ValueError("Non-contiguous checkpoint sequence")
                data = prior[i-1].read_bytes()
            else:
                with TemporaryDirectory(dir=output, prefix=".inflight-") as temp:
                    run_one(session, Path(temp))
                    payload = {name: (Path(temp) / name).read_text(encoding="utf-8") for name in names}
                content = dict(identity=identity, previous=previous, index=i, session_id=sid, files=payload)
                data = canonical(dict(**content, sha256=sha256(canonical(content)).hexdigest()))
            previous, files, record = verify(data, identity, i, sid, previous, names)
            atomic(target, data)
            for name, stream in writers.items():
                stream.write(files[name].encode())
            records.append(record)
            atomic(output / "progress.json", canonical(dict(
                completed=i, total=len(cohort), current_session=sid, restored=min(i, len(prior)),
                checkpoint_sha256=previous)))
    atomic(output / "metrics.json", canonical(aggregate(records)))
    return dict(identity=identity, last_checkpoint_sha256=previous, restored=len(prior))
