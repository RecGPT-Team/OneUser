"""Load YAML settings and resolve component factories."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import importlib
from importlib.metadata import PackageNotFoundError, version
import inspect
import json
from pathlib import Path
from typing import Any, Mapping, Optional, Tuple

import yaml

from .datasets.catalog import ASSETS
from .plugins import standalone_module
from .simulator.modular import ModularSimulator


@dataclass(frozen=True)
class Config:
    """Experiment settings shared by simulation, evaluation, and training."""

    mode: str = "rollout"
    dataset: str = "catalog"
    data_schema: str = "auto"
    data_path: Optional[Path] = None
    image_root: Optional[Path] = None
    image_url_mounts: Optional[Mapping[str, str]] = None
    offline_images: bool = False
    scene_assets: Path = ASSETS
    feed_layout: str = "double_column"
    modality: str = "text"

    profile_factory: str = "oneuser.simulator.profiles:JsonProfile"
    memory_factory: str = "oneuser.simulator.memory:RecentMemory"
    codec_factory: str = "oneuser.simulator.codecs:ActionCodec"
    policy_factory: Optional[str] = None
    generator_factory: str = "oneuser.simulator.generators:DemoGenerator"
    simulator_factory: Optional[str] = None
    environment_factory: str = "oneuser.environment:InteractiveEnvironment"
    image_store_factory: Optional[str] = None
    rule_factories: Tuple[str, ...] = ()
    enabled_actions: Optional[Tuple[str, ...]] = None

    seed: int = 42
    max_attempts: int = 12
    max_sessions: Optional[int] = None
    session_key: Tuple[str, str, str] = ("oneuser-sample", "1", "session-01")
    attributes: Optional[Mapping[str, Any]] = None
    click_history: Tuple[Mapping[str, Any], ...] = ()
    purchase_history: Tuple[Mapping[str, Any], ...] = ()

    traces_path: Optional[Path] = None
    references_path: Optional[Path] = None
    model_label: str = "OneUser"
    output_dir: Optional[Path] = None
    samples_path: Optional[Path] = None
    dataset_revision: str = "1"
    training_recipe: Optional[Path] = None

    base_dir: Path = Path(".")

    def __post_init__(self) -> None:
        if self.image_store_factory and (
            self.offline_images or self.image_url_mounts is not None
        ):
            raise ValueError(
                "image_store_factory cannot be combined with offline_images=true "
                "or image_url_mounts"
            )

    @property
    def resolved_codec_factory(self) -> str:
        return self.policy_factory or self.codec_factory


Recipe = Config


def _resolve_optional_path(base_dir: Path, val: Any) -> Optional[Path]:
    if val is None:
        return None
    return (base_dir / Path(val)).resolve()


def load_config(path: Path | str) -> Config:
    path = Path(path).resolve()
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or "base_dir" in raw:
        raise ValueError("Expected a declarative YAML mapping")
    fields = dict(raw)
    base = path.parent
    for key in (
        "scene_assets",
        "data_path",
        "image_root",
        "traces_path",
        "references_path",
        "output_dir",
        "samples_path",
        "training_recipe",
    ):
        if key in fields and fields[key] is not None:
            fields[key] = _resolve_optional_path(base, fields[key])
    for seq_key in ("rule_factories", "click_history", "purchase_history"):
        if seq_key in fields and fields[seq_key] is not None:
            fields[seq_key] = tuple(fields[seq_key])
    if "offline_images" in fields and type(fields["offline_images"]) is not bool:
        raise ValueError("offline_images must be a boolean")
    if "image_url_mounts" in fields and fields["image_url_mounts"] is not None:
        if not isinstance(fields["image_url_mounts"], Mapping):
            raise ValueError("image_url_mounts must map HTTPS prefixes to local directories")
        fields["image_url_mounts"] = {
            str(k): str(_resolve_optional_path(base, v))
            for k, v in fields["image_url_mounts"].items()
        }
    if "enabled_actions" in fields and fields["enabled_actions"] is not None:
        fields["enabled_actions"] = tuple(fields["enabled_actions"])
    if "session_key" in fields and fields["session_key"] is not None:
        fields["session_key"] = tuple(str(x) for x in fields["session_key"])
    return Config(**fields, base_dir=base)


load_recipe = load_config


def resolve_factory(ref: str, base_dir: Path = Path(".")):
    module_name, attr_name = ref.split(":", 1)
    if module_name.endswith(".py"):
        file_path = (base_dir / module_name).resolve()
        mod_id = "_oneuser_plugin_" + hashlib.sha256(str(file_path).encode()).hexdigest()
        module = standalone_module(mod_id, file_path)
    else:
        module = importlib.import_module(module_name)
    return getattr(module, attr_name)


factory = resolve_factory


def assemble(config: Config):
    def build(ref: str):
        return resolve_factory(ref, config.base_dir)()

    if config.simulator_factory:
        simulator = build(config.simulator_factory)
    else:
        simulator = ModularSimulator(
            profile=build(config.profile_factory),
            memory=build(config.memory_factory),
            codec=build(config.resolved_codec_factory),
            generator=build(config.generator_factory),
        )

    image_store = None
    if config.image_store_factory:
        store_builder = resolve_factory(config.image_store_factory, config.base_dir)
        sig = inspect.signature(store_builder)
        image_store = store_builder(config) if len(sig.parameters) >= 1 else store_builder()
    elif config.image_url_mounts is not None or config.offline_images:
        from .environment.renderers import ImageStore

        default_root = config.image_root or (
            config.data_path.parent if config.data_path is not None else config.base_dir
        )
        image_store = ImageStore(
            root=default_root,
            url_prefix_mounts=config.image_url_mounts,
            offline=config.offline_images,
        )

    env_cls = resolve_factory(config.environment_factory, config.base_dir)
    env_kwargs: dict[str, Any] = {
        "modality": config.modality,
        "enabled_actions": config.enabled_actions,
        "rules": [build(r) for r in config.rule_factories],
        "max_steps": config.max_attempts,
    }
    if image_store is not None:
        env_kwargs["image_store"] = image_store
    env = env_cls(**env_kwargs)
    return simulator, env


def component_digests(config: Config) -> dict[str, str]:
    refs = [config.environment_factory, *config.rule_factories]
    if config.image_store_factory:
        refs.append(config.image_store_factory)
    if config.simulator_factory:
        refs.append(config.simulator_factory)
    else:
        refs.extend(
            (
                config.profile_factory,
                config.memory_factory,
                config.resolved_codec_factory,
                config.generator_factory,
            )
        )
    digests: dict[str, str] = {}
    for ref in refs:
        target = resolve_factory(ref, config.base_dir)
        src = inspect.getsourcefile(target)
        if src:
            digests[ref] = hashlib.sha256(Path(src).read_bytes()).hexdigest()
    return digests


def package_version() -> str:
    try:
        return version("oneuser")
    except PackageNotFoundError:
        return "source"


def dump_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )


def config_manifest(config: Config, status: str = "running", **extra: Any) -> dict[str, Any]:
    return {
        "format": "oneuser.v1",
        "oneuser_version": package_version(),
        "status": status,
        "recipe": asdict(config),
        "component_sha256": component_digests(config),
        **extra,
    }
