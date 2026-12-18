from __future__ import annotations

from base64 import b64decode
from io import BytesIO
from pathlib import Path
import random
from typing import Any, Optional

from PIL import Image

from oneuser.config import assemble, load_config, resolve_factory
from oneuser.runtime.runner import load_sessions_from_config
from .episode import OneUserRLEpisode


def _observation(messages) -> dict[str, Any]:
    if messages is None:
        return {"prompt": ""}
    prompt, images, videos, audios = [], [], [], []
    for msg in messages:
        parts = []
        for block in msg.content:
            if block.kind == "text":
                parts.append({"type": "text", "text": block.value})
            elif block.kind == "image":
                source = (
                    BytesIO(b64decode(block.value.split(",", 1)[1], validate=True))
                    if block.value.startswith("data:image/")
                    else Path(block.value)
                )
                with Image.open(source) as image:
                    images.append(image.convert("RGB"))
                parts.append({"type": "image"})
            elif block.kind == "video":
                videos.append(block.value)
                parts.append({"type": "video", "video": block.value})
            elif block.kind == "audio":
                audios.append(block.value)
                parts.append({"type": "audio", "audio": block.value})
        prompt.append({"role": msg.role, "content": parts})
    obs: dict[str, Any] = {"prompt": prompt, "image": images}
    if videos:
        obs["video"] = videos
    if audios:
        obs["audio"] = audios
    return obs


def register_oneuser_env() -> None:
    import gem
    from gem.envs.registration import ENV_REGISTRY

    entry_point = "oneuser.training.roll_env:OneUserROLLEnv"
    existing = ENV_REGISTRY.get("oneuser-env")
    if existing is None or existing.entry_point != entry_point:
        gem.register("oneuser-env", entry_point=entry_point)


class OneUserROLLEnv:
    """Run a OneUser scene in GEM with a fresh reward instance per episode."""

    def __init__(
        self,
        recipe: Path | str,
        reward_factory: str = "oneuser.training.rewards:TaskGoalReward",
    ) -> None:
        cfg = load_config(recipe)
        simulator, env = assemble(cfg)
        sessions = load_sessions_from_config(cfg)
        self.reward_cls = resolve_factory(reward_factory, cfg.base_dir)
        self.eos_token: Optional[str] = None
        self.episode = OneUserRLEpisode(
            sessions,
            env,
            simulator,
            self.reward_cls(),
            max_attempts=cfg.max_attempts,
        )
        self.seed = cfg.seed

    def reset(self, seed: Optional[int] = None):
        chosen_seed = self.seed if seed is None else int(seed)
        session_idx = (
            0
            if len(self.episode.sessions) == 1
            else random.Random(chosen_seed).randrange(len(self.episode.sessions))
        )
        self.episode.reward = self.reward_cls()
        msgs, info = self.episode.reset(seed=chosen_seed, session_index=session_idx)
        return _observation(msgs), info

    def step(self, action: Any):
        if isinstance(action, str):
            text = action.removesuffix(self.eos_token) if self.eos_token else action
            msgs, reward, ended, truncated, info = self.episode.step(text)
        else:
            msgs, reward, ended, truncated, info = self.episode.truncate(
                str(getattr(action, "value", action))
            )
        return (
            _observation(msgs),
            reward,
            ended,
            truncated,
            {
                **info,
                "metrics": {
                    "reward": reward,
                    "action_is_valid": float(bool(info.get("valid", False))),
                },
                "metrics_agg_mode": {
                    "reward": "sum",
                    "action_is_valid": "mean",
                },
            },
        )
