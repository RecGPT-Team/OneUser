"""Check the layout of full-model Hugging Face checkpoints without loading tensors."""

import json
from pathlib import Path


def _require_weight(path: Path, backend: str) -> None:
    if backend == "ROLL" and path.is_symlink():
        raise RuntimeError(f"Linked ROLL model weight file: {path}")
    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError(f"Missing or empty {backend} model weight file: {path}")


def _validate_index(index: Path, filename: str, backend: str) -> None:
    if backend == "ROLL" and index.is_symlink():
        raise RuntimeError(f"Linked ROLL weight index: {index}")
    if not index.is_file():
        raise RuntimeError(f"Expected an {backend} weight index file: {index}")
    try:
        data = json.loads(index.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise RuntimeError(f"Invalid {backend} weight index: {index}") from exc
    weights = data.get("weight_map") if isinstance(data, dict) else None
    if (
        not isinstance(weights, dict)
        or not weights
        or not all(
            tensor.strip() and isinstance(shard, str)
            for tensor, shard in weights.items()
        )
    ):
        raise RuntimeError(f"Invalid weight_map in {index}")

    shards = set(weights.values())
    count = len(shards)
    stem, extension = filename.rsplit(".", 1)
    for number in range(1, count + 1):
        name = f"{stem}-{number:05d}-of-{count:05d}.{extension}"
        if name not in shards:
            raise RuntimeError(
                f"Incomplete or invalid {backend} shard names in {index}"
            )
        _require_weight(index.parent / name, backend)


def _check_hf_exports(checkpoint: Path, backend: str) -> bool:
    """Validate every standard HF export present at the root and report whether any exist."""
    found = False
    try:
        for filename in ("model.safetensors", "pytorch_model.bin"):
            index = checkpoint / f"{filename}.index.json"
            if index.exists():
                _validate_index(index, filename, backend)
                found = True
            weight = checkpoint / filename
            if weight.exists():
                _require_weight(weight, backend)
                found = True
    except OSError as exc:
        raise RuntimeError(f"Cannot inspect {backend} weights in {checkpoint}") from exc
    return found


def validate_sft_weights(checkpoint: Path) -> None:
    if not _check_hf_exports(checkpoint, "SFT"):
        raise RuntimeError(f"No full-model SFT weights found in {checkpoint}")


def validate_roll_weights(checkpoint: Path, *, actor_only: bool) -> None:
    """ROLL exports the actor or student at the root, alongside auxiliary directories."""
    if not _check_hf_exports(checkpoint, "ROLL"):
        role = "actor" if actor_only else "student"
        raise RuntimeError(
            f"No nonempty checkpoint weights for the {role} in {checkpoint}"
        )
