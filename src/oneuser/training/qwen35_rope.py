"""Qwen3.5 position IDs backed by the Transformers implementation."""

from __future__ import annotations

from functools import lru_cache
from importlib import import_module
from types import MethodType, SimpleNamespace


_MODEL_CLASSES = {
    "qwen3_5": ("transformers.models.qwen3_5", "Qwen3_5Model"),
    "qwen3_5_moe": (
        "transformers.models.qwen3_5_moe",
        "Qwen3_5MoeModel",
    ),
}


@lru_cache(maxsize=None)
def qwen35_position_provider(model_name_or_path: str):
    """Return ROLL's extra-data provider for a dense or MoE Qwen3.5 model."""

    transformers = import_module("transformers")
    config = transformers.AutoConfig.from_pretrained(
        model_name_or_path,
        trust_remote_code=True,
    )
    model_spec = _MODEL_CLASSES.get(config.model_type)
    if model_spec is None:
        return None

    module_name, class_name = model_spec
    model_class = getattr(import_module(module_name), class_name)
    get_rope_index = MethodType(
        model_class.get_rope_index,
        SimpleNamespace(config=config),
    )

    def provide(
        input_ids,
        image_grid_thw=None,
        video_grid_thw=None,
        attention_mask=None,
    ):
        position_ids, _ = get_rope_index(
            input_ids=input_ids,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            attention_mask=attention_mask,
        )

        if position_ids.ndim == 3 and position_ids.shape[0] == 3:
            torch = import_module("torch")
            if attention_mask is None:
                text_position_ids = torch.arange(
                    input_ids.shape[1],
                    dtype=position_ids.dtype,
                    device=position_ids.device,
                ).view(1, 1, -1).expand(1, input_ids.shape[0], -1)
            else:
                text_position_ids = attention_mask.long().cumsum(-1) - 1
                text_position_ids = text_position_ids.clamp(min=0).to(
                    dtype=position_ids.dtype,
                    device=position_ids.device,
                ).unsqueeze(0)
            position_ids = torch.cat((text_position_ids, position_ids), dim=0)

        if position_ids.ndim != 3 or position_ids.shape[0] != 4:
            raise ValueError(
                "Qwen3.5 get_rope_index must return three MRoPE channels "
                "or four text-plus-MRoPE channels"
            )

        return {"position_ids": position_ids.transpose(0, 1)}

    return provide
