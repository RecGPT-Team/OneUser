from __future__ import annotations

import base64
from contextlib import nullcontext
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from PIL import Image
import yaml

from .api import TrainingResult
from .sft_shared import platform_inputs
from .sft_weights import validate_sft_weights


def _store_image(value, directory):
    if value.startswith("data:image/"):
        header, encoded = value.split(",", 1)
        if not header.endswith(";base64"):
            raise ValueError("Expected a base64 image")
        data = base64.b64decode(encoded, validate=True)
    else:
        data = Path(value).read_bytes()
    with Image.open(io.BytesIO(data)) as image:
        image.verify()
        suffix = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp"}[image.format]
    name = hashlib.sha256(data).hexdigest() + suffix
    path = directory / name
    if not path.exists():
        path.write_bytes(data)
    return "images/" + name


def _store_binary_media(value: str, directory: Path, folder_name: str, default_ext: str) -> str:
    prefix = f"data:{folder_name[:-1]}/"
    if value.startswith(prefix):
        header, encoded = value.split(",", 1)
        if not header.endswith(";base64"):
            raise ValueError(f"Expected base64 {folder_name[:-1]} data URL")
        sub = header.split(";")[0].removeprefix(prefix)
        ext_map = {
            "webm": ".webm",
            "mp4": ".mp4",
            "wav": ".wav",
            "x-wav": ".wav",
            "mp3": ".mp3",
            "mpeg": ".mp3",
            "ogg": ".ogg",
        }
        suffix = ext_map.get(sub, default_ext)
        data = base64.b64decode(encoded, validate=True)
    else:
        src = Path(value)
        suffix = src.suffix.lower() or default_ext
        data = src.read_bytes()
    if not data:
        raise ValueError(f"Empty {folder_name[:-1]} payload")
    directory.mkdir(parents=True, exist_ok=True)
    name = hashlib.sha256(data).hexdigest() + suffix
    path = directory / name
    if not path.exists():
        path.write_bytes(data)
    return f"{folder_name}/{name}"


_MEDIA_PLACEHOLDERS = ("<image>", "<video>", "<audio>")


def _has_reserved_placeholder(text: str) -> bool:
    return any(tag in text for tag in _MEDIA_PLACEHOLDERS)


def _write_split(examples, stage, filename):
    images_dir = stage / "images"
    videos_dir = stage / "videos"
    audios_dir = stage / "audios"
    images_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    any_videos = False
    any_audios = False
    with (stage / filename).open("w", encoding="utf-8") as rows:
        for example in examples:
            if (
                not example.response
                or not example.messages
                or example.messages[-1].role != "user"
            ):
                raise ValueError(
                    "Expected prompt ending in user message and a teacher response"
                )
            system, conversation = "", []
            images, videos, audios = [], [], []
            for pos, message in enumerate(example.messages):
                parts = []
                for block in message.content:
                    if block.kind == "image":
                        images.append(_store_image(block.value, images_dir))
                        parts.append("<image>")
                    elif block.kind == "video":
                        videos.append(
                            _store_binary_media(block.value, videos_dir, "videos", ".webm")
                        )
                        parts.append("<video>")
                        any_videos = True
                    elif block.kind == "audio":
                        audios.append(
                            _store_binary_media(block.value, audios_dir, "audios", ".wav")
                        )
                        parts.append("<audio>")
                        any_audios = True
                    elif block.kind == "text" and not _has_reserved_placeholder(block.value):
                        parts.append(block.value)
                    else:
                        raise ValueError(
                            "Unsupported block or ambiguous media placeholder"
                        )
                body = "".join(parts)
                if message.role == "system" and pos == 0:
                    system = body
                elif message.role in ("user", "assistant"):
                    conversation.append({"role": message.role, "content": body})
                else:
                    raise ValueError("Unexpected role or misplaced system message")
            if _has_reserved_placeholder(example.response):
                raise ValueError("Unexpected teacher media placeholder")
            conversation.append({"role": "assistant", "content": example.response})
            row = {
                "system": system,
                "conversations": conversation,
                "images": images,
                "session_key": example.session_key,
                "step": example.step,
            }
            if videos:
                row["videos"] = videos
            if audios:
                row["audios"] = audios
            rows.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    if not count:
        raise ValueError("No teacher samples")
    columns = {
        "messages": "conversations",
        "system": "system",
        "images": "images",
    }
    if any_videos:
        columns["videos"] = "videos"
    if any_audios:
        columns["audios"] = "audios"
    return {
        "file_name": filename,
        "formatting": "sharegpt",
        "columns": columns,
        "tags": {
            "role_tag": "role",
            "content_tag": "content",
            "user_tag": "user",
            "assistant_tag": "assistant",
        },
    }


def prepare_sft(examples, destination, *, validation_examples=None):
    """Write ShareGPT splits and their media to a new LLaMA-Factory dataset directory."""
    destination = Path(destination).resolve()
    destination.parent.mkdir(exist_ok=True, parents=True)
    if destination.exists():
        raise FileExistsError(destination)
    with TemporaryDirectory(dir=destination.parent) as work:
        stage = Path(work) / "dataset"
        info = {"oneuser_train": _write_split(examples, stage, "train.jsonl")}
        if validation_examples is not None:
            info["oneuser_val"] = _write_split(validation_examples, stage, "val.jsonl")
        (stage / "dataset_info.json").write_text(
            json.dumps(info, indent=2), encoding="utf-8"
        )
        stage.rename(destination)
    return destination


def _load_sft_recipe(path: Path | str) -> tuple[dict, Path]:
    recipe_path = Path(path).resolve()
    config = yaml.safe_load(recipe_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or config.get("backend", "llamafactory") != "llamafactory":
        raise ValueError("SFT recipes must declare backend: llamafactory")
    if {"model_path", "dataset_dir", "checkpoint", "manifest"} & config.keys():
        raise ValueError("Use a OneUser LLaMA-Factory SFT recipe")
    if not isinstance(config.get("llamafactory_args"), dict):
        raise ValueError("SFT recipe must contain a llamafactory_args mapping")
    return config, recipe_path.parent


def _runtime_paths() -> tuple[Path, Path]:
    model = os.environ.get("ONEUSER_MODEL_PATH")
    run = os.environ.get("ONEUSER_RUN_DIR")
    if not model or not run:
        raise ValueError("Set ONEUSER_MODEL_PATH and ONEUSER_RUN_DIR on the training host")
    return Path(model).resolve(), Path(run).resolve()


def _finish_sft(checkpoint: Path, manifest: Path, recipe: Path | str) -> TrainingResult:
    if not checkpoint.exists() or (checkpoint.is_dir() and not any(checkpoint.iterdir())):
        raise RuntimeError(f"Training exited without the specified checkpoint: {checkpoint}")
    validate_sft_weights(checkpoint)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with manifest.open("x", encoding="utf-8") as out:
        json.dump(
            {
                "backend": "llamafactory",
                "recipe": str(Path(recipe).resolve()),
                "checkpoint": str(checkpoint),
            },
            out,
        )
    return TrainingResult(checkpoint.as_uri(), manifest)


class LlamaFactoryTrainer:
    """Fine-tune text and multimodal models with LLaMA-Factory."""

    def fit_sft(self, examples, *, recipe, validation_examples=None) -> TrainingResult | None:
        """Train on ShareGPT splits. Only rank zero returns a checkpoint manifest."""
        config, base = _load_sft_recipe(recipe)
        model, run = _runtime_paths()
        dataset_dir = run / "dataset"
        manifest = run / "oneuser.json"
        args = dict(config["llamafactory_args"])

        steps = args.get("max_steps")
        if steps is None or steps <= 0:
            if args.get("num_train_epochs", 0) <= 0:
                raise ValueError("Specify positive num_train_epochs or max_steps")
            steps = config.get("expected_final_step")
        if type(steps) is not int or steps <= 0:
            raise ValueError("Expected a positive final checkpoint step")

        callback = config.get("checkpoint_callback")
        if callback is not None:
            if callback != "recverse_600":
                raise ValueError(f"Unknown SFT checkpoint callback: {callback}")
            if (
                config.get("platform_world_size") != 16
                or steps != 600
                or "max_steps" in args
                or args.get("num_train_epochs") != 10
                or args.get("save_steps") != steps
                or args.get("save_strategy") != "steps"
            ):
                raise ValueError("RecVerse requires 16 workers and a step-600 save on a 10-epoch schedule")

        checkpoint = (run / "model" / f"checkpoint-{steps}").resolve()
        for target in (checkpoint, manifest):
            if target.exists():
                raise FileExistsError(target)
        if not model.is_dir() or not (model / "config.json").is_file():
            raise ValueError("Use a provisioned local HuggingFace model directory")

        flags = (
            "freeze_vision_tower",
            "freeze_multi_modal_projector",
            "freeze_language_model",
        )
        if any(type(args.get(key)) is not bool for key in flags):
            raise ValueError(
                "Set all three model freezing switches explicitly as YAML booleans"
            )
        controlled = {
            "stage",
            "dataset_dir",
            "media_dir",
            "dataset",
            "model_name_or_path",
            "train_on_prompt",
            "do_train",
            "output_dir",
        }
        if controlled.intersection(args):
            raise ValueError(
                "Set managed data, supervision, and output fields via the OneUser recipe"
            )

        if validation_examples is not None:
            if "eval_dataset" in args or args.get("val_size", 0):
                raise ValueError("Validation examples require a separate, unsplit dataset")
            args.update(eval_dataset="oneuser_val", do_eval=True)
        elif args.get("do_eval") and not (args.get("eval_dataset") or args.get("val_size")):
            raise ValueError("Validation data is required for do_eval")

        if "deepspeed" in args and args["deepspeed"]:
            ds_path = Path(args["deepspeed"])
            if not ds_path.is_absolute():
                ds_path = (base / ds_path).resolve()
            if not ds_path.is_file():
                raise FileNotFoundError(f"DeepSpeed config not found: {ds_path}")
            args["deepspeed"] = str(ds_path)

        rank = 0
        platform = config.get("platform_world_size")
        nproc = config.get("nproc_per_node", 1)
        if type(nproc) is not int or nproc <= 0:
            raise ValueError("nproc_per_node must be a positive integer")
        if platform is not None:
            size = int(os.environ.get("WORLD_SIZE", "0"))
            rank = int(os.environ.get("RANK", "-1"))
            local_rank = int(os.environ.get("LOCAL_RANK", "-1"))
            if (
                size != platform
                or not 0 <= rank < size
                or not os.environ.get("MASTER_ADDR")
                or not os.environ.get("MASTER_PORT")
                or nproc != 1
                or local_rank != 0
            ):
                raise ValueError(
                    "Expected one process per worker in the declared process group"
                )

        args.update(
            stage="sft",
            dataset_dir=str(dataset_dir),
            media_dir=str(dataset_dir),
            dataset="oneuser_train",
            model_name_or_path=str(model),
            output_dir=str(run / "model"),
            do_train=True,
            train_on_prompt=False,
        )
        args.setdefault("mask_history", False)

        config_out = run / "llamafactory_sft.yaml"
        config_text = yaml.safe_dump(args, sort_keys=False)

        command = [sys.executable]
        if platform is None and nproc > 1:
            command.extend(
                ["-m", "torch.distributed.run", "--nproc_per_node", str(nproc)]
            )
        if callback:
            command.append(str(Path(__file__).with_name("recverse_sft.py")))
        else:
            command.extend(["-m", "llamafactory.cli"])
        command.extend(["train", str(config_out)])

        env = {
            **os.environ,
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
        }
        if callback:
            env["FORCE_TORCHRUN"] = "0"
        elif platform is not None or nproc > 1:
            env.setdefault("FORCE_TORCHRUN", "0")
        if platform is None:
            prepare_sft(examples, dataset_dir, validation_examples=validation_examples)
            run.mkdir(parents=True, exist_ok=True)
            config_out.write_text(config_text, encoding="utf-8")
            inputs = nullcontext()
        else:
            inputs = platform_inputs(
                config_out, config_text, examples, validation_examples,
                rank=rank, steps=steps, env=env, prepare=prepare_sft,
            )
        with inputs:
            subprocess.run(command, cwd=base, check=True, env=env)
        if rank:
            return None
        if platform is not None:
            state_file = checkpoint / "trainer_state.json"
            state = json.loads(state_file.read_text(encoding="utf-8"))
            if state["global_step"] != steps:
                raise RuntimeError("Unexpected SFT checkpoint step")
            if callback:
                final = json.loads((run / "model/trainer_state.json").read_text(encoding="utf-8"))
                if not final["global_step"] == steps < final["max_steps"]:
                    raise RuntimeError("RecVerse must stop at step 600 before the scheduled end")
        return _finish_sft(checkpoint, manifest, recipe)
