from __future__ import annotations

import json
from pathlib import Path
import yaml

from .api import TrainingResult
from .roll_launcher import launch_roll_opd, launch_roll_rl
from .sft import LlamaFactoryTrainer, prepare_sft as prepare_sft
from .sft_weights import validate_roll_weights


def _recipe(path):
    path = Path(path).resolve()
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or config.get("backend", "roll") != "roll":
        raise ValueError("Only the roll training backend is supported for OPD/RL")
    if {
        "native_config",
        "model_path",
        "dataset_dir",
        "checkpoint",
        "manifest",
    } & config.keys():
        raise ValueError("Use a public OneUser ROLL recipe")
    return config, path.parent


def _finish(config, base, recipe, *, actor_only=False):
    checkpoint = (base / config["checkpoint"]).resolve()
    if not checkpoint.exists() or (
        checkpoint.is_dir() and not any(checkpoint.iterdir())
    ):
        raise RuntimeError(
            f"ROLL exited without the specified checkpoint: {checkpoint}"
        )
    validate_roll_weights(checkpoint, actor_only=actor_only)
    manifest = (base / config["manifest"]).resolve()
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with manifest.open("x", encoding="utf-8") as out:
        json.dump(
            {
                "backend": "roll",
                "recipe": str(Path(recipe).resolve()),
                "checkpoint": str(checkpoint),
            },
            out,
        )
    return TrainingResult(checkpoint.as_uri(), manifest)


class RollTrainer:
    """Run SFT with LLaMA-Factory and RL or OPD with ROLL."""

    def fit_rl(self, *, recipe):
        config, base = _recipe(recipe)
        return _finish(launch_roll_rl(config, base), base, recipe, actor_only=True)

    def fit_opd(self, *, recipe):
        config, base = _recipe(recipe)
        return _finish(launch_roll_opd(config, base), base, recipe)

    def fit_sft(self, examples, *, recipe, validation_examples=None):
        return LlamaFactoryTrainer().fit_sft(
            examples, recipe=recipe, validation_examples=validation_examples
        )
