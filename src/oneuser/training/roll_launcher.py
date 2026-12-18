"""Launch RL and OPD from a local ROLL source directory."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Mapping

from oneuser.config import resolve_factory
from .opd import BUILTIN_OPD_OBJECTIVES

DEFAULT_REWARD_FACTORY = "oneuser.training.rewards:TaskGoalReward"

RL_ALGORITHM_ALIASES = {
    "ppo": "gae",
    "gae": "gae",
    "grpo": "grpo",
    "reinforce": "reinforce",
    "reinforce_plus_plus": "reinforce",
    "gigpo": "gigpo",
}
SUPPORTED_RL_ESTIMATORS = frozenset(RL_ALGORITHM_ALIASES)
_RL_RECIPES = Path(__file__).resolve().parents[1] / "recipes" / "roll"
_RL_PIPELINES = {
    "gae": "agentic_ppo.yaml",
    "grpo": "agentic_grpo.yaml",
    "reinforce": "agentic_reinforce.yaml",
    "reinforce_plus_plus": "agentic_reinforce_plus_plus.yaml",
    "gigpo": "agentic_gigpo.yaml",
}
_RL_UNAVAILABLE = {
    "rloo": "the OneUser ROLL recipes do not support RLOO",
}


def _rl_pipeline(config: Mapping[str, Any], base: Path) -> Path:
    """Select a bundled Hydra config or validate a custom pipeline."""
    algorithm = str(
        config.get("algorithm", config.get("adv_estimator", "grpo"))
    ).strip().lower()
    if algorithm not in RL_ALGORITHM_ALIASES:
        reason = _RL_UNAVAILABLE.get(algorithm, "unknown algorithm")
        raise ValueError(
            f"Unsupported RL algorithm {algorithm!r}: {reason}. "
            f"Choose from {sorted(SUPPORTED_RL_ESTIMATORS)}"
        )
    estimator = RL_ALGORITHM_ALIASES[algorithm]
    if "adv_estimator" in config:
        declared = str(config["adv_estimator"]).strip().lower()
        if declared == "ppo":
            declared = "gae"
        if declared not in {algorithm, estimator}:
            raise ValueError("Conflicting algorithm and adv_estimator in RL recipe")

    pipeline = (base / config["config"]).resolve(strict=True) if "config" in config else None
    if pipeline is None or pipeline == _RL_RECIPES / "agentic_rl.yaml":
        profile = "gae" if algorithm == "ppo" else algorithm
        return (_RL_RECIPES / _RL_PIPELINES[profile]).resolve(strict=True)

    from hydra import compose, initialize_config_dir

    with initialize_config_dir(config_dir=str(pipeline.parent), version_base=None):
        custom = compose(config_name=pipeline.stem)
    if custom.get("adv_estimator") != estimator:
        raise ValueError(f"Expected adv_estimator={estimator} in {pipeline}")
    if estimator == "gae" and not custom.get("critic"):
        raise ValueError(f"PPO requires a critic in {pipeline}")
    if algorithm == "reinforce_plus_plus":
        norm = custom.get("reward_normalization") or {}
        default_scope = "batch" if norm.get("method") == "mean_std" else None
        if not (
            norm.get("grouping", "batch") == "batch"
            and norm.get("norm_mean_type", default_scope) == "batch"
            and norm.get("norm_std_type", default_scope) == "batch"
            and custom.get("use_kl_loss")
            and custom.get("kl_loss_coef", 0) > 0
            and not custom.get("add_token_level_kl", False)
            and not custom.get("whiten_advantages", False)
        ):
            raise ValueError(f"REINFORCE++ requires batch normalization and actor KL loss in {pipeline}")
    if algorithm == "gigpo":
        custom_envs = custom.get("custom_envs") or {}
        tags = list((custom.get("train_env_manager") or {}).get("tags") or ())
        for val_tag in (custom.get("val_env_manager") or {}).get("tags") or ():
            if val_tag not in tags:
                tags.append(val_tag)
        if not tags and "OneUserEnv" in custom_envs:
            tags = ["OneUserEnv"]
        scenes = [custom_envs.get(tag) or {} for tag in tags]
        if not scenes or any(
            s.get("env_manager_cls") != "oneuser.training.roll_manager.OneUserVLStepEnvManager"
            or s.get("prompt_history", "current") != "current"
            for s in scenes
        ):
            raise ValueError(f"GiGPO requires OneUserVLStepEnvManager with current prompts in {pipeline}")
    return pipeline


def _resolve_reward_factory(config: Mapping[str, Any], base: Path) -> str:
    raw = config.get("reward_factory", DEFAULT_REWARD_FACTORY)
    if not isinstance(raw, str) or ":" not in raw or not raw.strip():
        raise ValueError(f"Invalid reward_factory {raw!r}; expected 'module:ClassName'")
    ref = raw.strip()
    mod_part, attr_part = ref.split(":", 1)
    if mod_part.endswith(".py"):
        file_path = (base / mod_part).resolve(strict=True)
        ref = f"{file_path}:{attr_part}"
    resolve_factory(ref, base)
    return ref


def _rl_checkpoint(run: Path, step: int) -> Path:
    folder = run / "checkpoints"
    name = f"checkpoint-{step}"
    matches = [p for p in folder.glob(f"????????-??????/{name}") if p.is_dir()]
    if (folder / name).is_dir():
        matches.append(folder / name)
    if len(matches) > 1:
        raise RuntimeError(f"Multiple ROLL checkpoints for step {step} in {folder}")
    return matches[0] if matches else folder / name


def resolve_roll_root(path=None) -> Path:
    value = path or os.environ.get("ONEUSER_ROLL_ROOT")
    if not value:
        raise ValueError("Set ONEUSER_ROLL_ROOT to the ROLL source directory")
    root = Path(value).expanduser().resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"Invalid ROLL source directory: {root}")
    return root


def _roll_entry(root: Path, launcher: str) -> Path:
    entry = root / launcher
    if not entry.is_file():
        raise FileNotFoundError(f"Missing ROLL entry point: {entry}")
    return entry


def runtime_paths() -> tuple[Path, Path]:
    paths = {}
    for key in ("ONEUSER_MODEL_PATH", "ONEUSER_RUN_DIR"):
        value = os.environ.get(key)
        if not value:
            raise ValueError(f"Set {key} on the training worker")
        paths[key] = Path(value).expanduser().resolve()
    model, run = paths.values()
    if not (model / "config.json").is_file():
        raise ValueError(f"No provisioned model config at {model}")
    if run.exists():
        raise FileExistsError(f"Choose a new run directory: {run}")
    return model, run


def _resolve_scenes(config: Mapping[str, Any], base: Path) -> tuple[Path, Path]:
    scene = (base / config["scene"]).resolve(strict=True)
    if config.get("val_scene") is not None:
        val_scene = (base / config["val_scene"]).resolve(strict=True)
        if val_scene == scene:
            raise ValueError("val_scene must point to a separate validation scene file")
    else:
        val_scene = scene
    return scene, val_scene


def launch_roll_rl(config: Mapping[str, Any], base: Path) -> dict[str, str]:
    pipeline = _rl_pipeline(config, base)
    reward_factory = _resolve_reward_factory(config, base)
    root = resolve_roll_root(config.get("roll_root"))
    entry = _roll_entry(root, "examples/start_agentic_pipeline.py")
    model, run = runtime_paths()
    steps = int(os.environ.get("ONEUSER_RL_STEPS", "0"))
    if steps < 2:
        raise ValueError(
            "Set ONEUSER_RL_STEPS >= 2 to obtain a saved actor (first save at step 1)"
        )
    scene, val_scene = _resolve_scenes(config, base)
    command = [
        sys.executable,
        str(entry),
        "--config_path",
        os.path.relpath(pipeline.parent, entry.parent),
        "--config_name",
        pipeline.stem,
    ]
    env = {
        **os.environ,
        "ONEUSER_MODEL_PATH": str(model),
        "ONEUSER_RUN_DIR": str(run),
        "ONEUSER_RL_STEPS": str(steps),
        "ONEUSER_SCENE": str(scene),
        "ONEUSER_VAL_SCENE": str(val_scene),
        "ONEUSER_REWARD_FACTORY": reward_factory,
        "PYTHONPATH": os.pathsep.join([str(root), os.environ.get("PYTHONPATH", "")]),
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
    }
    run.mkdir(parents=True)
    subprocess.run(command, cwd=run, env=env, check=True)
    return {
        "checkpoint": str(_rl_checkpoint(run, steps - 1)),
        "manifest": str(run / "oneuser.json"),
    }


def launch_roll_opd(config: Mapping[str, Any], base: Path) -> dict[str, str]:
    opd_steps = os.environ.get("ONEUSER_OPD_STEPS")
    rl_steps = os.environ.get("ONEUSER_RL_STEPS")
    steps = int(opd_steps or rl_steps or "0")
    if opd_steps and rl_steps and steps != int(rl_steps):
        raise ValueError("Conflicting ONEUSER_OPD_STEPS and ONEUSER_RL_STEPS")
    if steps < 2:
        raise ValueError(
            "Set ONEUSER_OPD_STEPS or ONEUSER_RL_STEPS to at least 2 to save a student checkpoint"
        )
    teacher_raw = os.environ.get("ONEUSER_TEACHER_MODEL_PATH")
    teacher = None
    if teacher_raw:
        teacher = Path(teacher_raw).expanduser().resolve()
        if not (teacher / "config.json").is_file():
            raise ValueError(f"No provisioned teacher model config at {teacher}")
    root = resolve_roll_root(config.get("roll_root"))
    launcher = str(config.get("launcher") or "examples/start_onpolicy_distill_pipeline.py")
    entry = _roll_entry(root, launcher)
    model, run = runtime_paths()
    objective_name = str(config.get("opd_objective") or "gkd").strip().lower()
    if objective_name not in BUILTIN_OPD_OBJECTIVES:
        raise ValueError(
            f"Unsupported OPD objective {objective_name!r}; choose from {sorted(BUILTIN_OPD_OBJECTIVES)}"
        )

    pipeline = (base / config["config"]).resolve(strict=True)
    scene, val_scene = _resolve_scenes(config, base)
    command = [
        sys.executable,
        str(entry),
        "--config_path",
        os.path.relpath(pipeline.parent, entry.parent),
        "--config_name",
        pipeline.stem,
    ]
    env = {
        **os.environ,
        "ONEUSER_MODEL_PATH": str(model),
        "ONEUSER_RUN_DIR": str(run),
        "ONEUSER_OPD_STEPS": str(steps),
        "ONEUSER_RL_STEPS": str(steps),
        "ONEUSER_OPD_OBJECTIVE": objective_name,
        "ONEUSER_SCENE": str(scene),
        "ONEUSER_VAL_SCENE": str(val_scene),
        "PYTHONPATH": os.pathsep.join([str(root), os.environ.get("PYTHONPATH", "")]),
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
    }
    if teacher is not None:
        env["ONEUSER_TEACHER_MODEL_PATH"] = str(teacher)
    run.mkdir(parents=True)
    subprocess.run(command, cwd=run, env=env, check=True)
    return {
        "checkpoint": str(_rl_checkpoint(run, steps - 1)),
        "manifest": str(run / "oneuser.json"),
    }
