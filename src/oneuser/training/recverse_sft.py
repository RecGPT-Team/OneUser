"""Run the LLaMA-Factory CLI with RecVerse's step-600 stop callback."""

from multiprocessing import freeze_support


def main():
    import torch
    from llamafactory.cli import main as train
    from llamafactory.extras.misc import is_env_enabled, use_ray
    from transformers.trainer import DEFAULT_CALLBACKS
    from transformers.trainer_callback import TrainerCallback

    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("RecVerse expects one visible BF16 GPU per worker")
    if use_ray() or any(
        is_env_enabled(key) for key in ("USE_MCA", "USE_V1", "FORCE_TORCHRUN")
    ):
        raise RuntimeError(
            "RecVerse requires the single-worker LLaMA-Factory CLI on each rank"
        )

    stopped = False

    class StopAtCheckpoint(TrainerCallback):
        def on_train_begin(self, args, state, control, **kwargs):
            if (
                state.global_step != 0
                or state.max_steps <= 600
                or args.world_size != 16
                or args.per_device_train_batch_size != 1
                or args.gradient_accumulation_steps != 16
                or args.num_train_epochs != 10
                or args.eval_steps != 200
                or args.save_steps != 600
                or args.seed != 42
            ):
                raise RuntimeError("Unexpected RecVerse training schedule")

        def on_save(self, args, state, control, **kwargs):
            nonlocal stopped
            if state.global_step != 600:
                raise RuntimeError("Expected the first RecVerse checkpoint at step 600")
            control.should_training_stop = True
            stopped = True
            return control

    DEFAULT_CALLBACKS.append(StopAtCheckpoint)
    try:
        train()
    finally:
        DEFAULT_CALLBACKS.remove(StopAtCheckpoint)
    if not stopped:
        raise RuntimeError(
            "RecVerse training exited without the step-600 save callback"
        )


if __name__ == "__main__":
    freeze_support()
    main()
