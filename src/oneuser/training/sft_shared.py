"""Publish one set of SFT inputs per platform run directory."""

from contextlib import contextmanager
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time


_WAIT_SECONDS = 1800


def _tracked(rows, digest, split):
    digest.update(split)
    for example in rows:
        digest.update(json.dumps(asdict(example), ensure_ascii=False).encode())
        yield example


def _signature(dataset, digest, has_val):
    files = [dataset / "dataset_info.json", dataset / "train.jsonl"]
    if has_val:
        files.append(dataset / "val.jsonl")
    for folder in ("images", "videos", "audios"):
        files.extend(sorted((dataset / folder).glob("*")))
    for path in files:
        size = path.stat().st_size
        if not size:
            raise RuntimeError(f"Empty SFT dataset file: {path}")
        digest.update(json.dumps([str(path.relative_to(dataset)), size]).encode())
        with path.open("rb") as stream:
            while chunk := stream.read(1024 * 1024):
                digest.update(chunk)
    return digest.hexdigest()


def _wait_for_publisher(ready: Path):
    deadline = time.monotonic() + _WAIT_SECONDS
    while True:
        if ready.with_name("failed").exists():
            raise RuntimeError("SFT input preparation failed on another rank")
        if ready.exists():
            return
        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"Timed out waiting for SFT inputs in {ready.parent.parent}"
            )
        time.sleep(0.1)


def _require_publisher(marker, run):
    import fcntl

    try:
        fcntl.flock(marker, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError:
        return
    raise FileExistsError(f"Previous SFT run in {run}")


@contextmanager
def platform_inputs(
    config_path,
    config_text,
    examples,
    validation_examples,
    *,
    rank,
    steps,
    env,
    prepare,
):
    """The first rank on each filesystem publishes. Only live publishers can be joined."""
    import fcntl

    run = config_path.parent
    dataset = run / "dataset"
    state = run / ".sft"
    ready = state / "ready"
    claim = state / f"rank-{rank}"
    run.mkdir(parents=True, exist_ok=True)
    try:
        state.mkdir()
    except FileExistsError:
        publisher = False
    else:
        publisher = True

    group = (env["MASTER_ADDR"], env["MASTER_PORT"], env["WORLD_SIZE"], steps)
    digest = hashlib.sha256(json.dumps(group).encode())
    train = _tracked(examples, digest, b"train")
    val = (
        _tracked(validation_examples, digest, b"val")
        if validation_examples is not None
        else None
    )

    if publisher:
        pending = state / "pending"
        try:
            with pending.open("x") as marker:
                fcntl.flock(marker, fcntl.LOCK_EX | fcntl.LOCK_NB)
                claim.touch(exist_ok=False)
                if config_path.exists():
                    raise FileExistsError(config_path)
                model = run / "model"
                if model.exists() and any(model.iterdir()):
                    raise FileExistsError(model)
                prepare(train, dataset, validation_examples=val)
                staged = state / config_path.name
                staged.write_text(config_text, encoding="utf-8")
                staged.rename(config_path)
                marker.write(_signature(dataset, digest, val is not None))
                marker.flush()
                pending.rename(ready)
                yield
        except BaseException:
            (state / "failed").touch()
            raise
        return

    _wait_for_publisher(ready)
    with ready.open(encoding="utf-8") as marker:
        _require_publisher(marker, run)
        if config_path.read_text(encoding="utf-8") != config_text:
            raise ValueError("SFT configuration differs across ranks")
        for rows in (train, val):
            if rows is not None:
                for _ in rows:
                    pass
        if marker.read() != _signature(dataset, digest, val is not None):
            raise ValueError("SFT data or process group differs across ranks")
        _require_publisher(marker, run)
        claim.touch(exist_ok=False)
    yield
