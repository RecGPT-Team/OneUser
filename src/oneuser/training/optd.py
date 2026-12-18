"""Launch single-process OPTD from a local recipe."""

from pathlib import Path
import subprocess
import sys

import yaml

_MINIMAL_SCRIPT = Path(__file__).resolve().parents[3] / "examples" / "training" / "optd_minimal.py"
_DEFAULT_RECIPE = _MINIMAL_SCRIPT.with_suffix(".yaml")
_MINIMAL_PATH_FIELDS = ("model", "data", "anchors", "image_root", "output_dir")
_MINIMAL_FIELDS = frozenset(_MINIMAL_PATH_FIELDS + (
    "max_steps", "states_per_round", "save_steps", "seed", "sequence_length",
    "max_new_tokens", "lr", "warmup_steps", "max_grad_norm", "beta",
    "trust_region_kl", "gold_coefficient", "class_power", "class_cap",
    "reservoir_limit", "freeze_prefix", "device", "dtype", "gradient_checkpointing",
))


def launch_optd_minimal(recipe: Path | str | None = None) -> None:
    request = _DEFAULT_RECIPE if recipe is None else Path(recipe).expanduser().resolve()
    if recipe is None and not request.is_file():
        print("OPTD not started. Run from the source checkout with examples/training/optd_minimal.yaml.")
        return
    settings = yaml.safe_load(request.read_text(encoding="utf-8"))
    if not isinstance(settings, dict):
        raise ValueError("OPTD minimal recipe must be a YAML mapping")
    unknown = sorted(set(settings) - _MINIMAL_FIELDS)
    if unknown:
        raise ValueError(f"Unknown OPTD minimal recipe fields: {unknown}")
    for key in ("model", "data", "anchors", "output_dir"):
        if settings.get(key) is None:
            raise ValueError(f"Missing OPTD minimal input: {key}")
    if request == _DEFAULT_RECIPE:
        missing = [key for key in ("model", "data", "anchors", "image_root")
                   if key in settings and not (request.parent / settings[key]).exists()]
        if missing:
            print(f"OPTD not started. Set {', '.join(missing)} in {request} to existing paths.")
            return
    if not _MINIMAL_SCRIPT.is_file():
        raise FileNotFoundError(f"Missing OPTD minimal script: {_MINIMAL_SCRIPT}")
    argv = [sys.executable, str(_MINIMAL_SCRIPT)]
    for key, value in settings.items():
        flag = "--" + key.replace("_", "-")
        if key in _MINIMAL_PATH_FIELDS:
            value = (request.parent / Path(value)).resolve()
        if isinstance(value, bool):
            argv.append(flag if value else "--no-" + key.replace("_", "-"))
        else:
            argv.extend((flag, str(value)))
    subprocess.run(argv, check=True)
