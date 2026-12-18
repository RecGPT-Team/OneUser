"""Supervised fine-tuning, on-policy distillation and agentic RL."""

from .api import RLEpisode, RLStep, SFTExample, TrainingResult
from .episode import OneUserRLEpisode
from .io import read_native_examples
from .opd import (
    BUILTIN_OPD_OBJECTIVES,
    ForwardKLOPD,
    GKDOPD,
    OPDLoss,
    OPDLossConfig,
    OPDObjective,
    OPDTrainerAdapter,
    ReverseKLOPD,
    TrustRegionOPD,
    build_opd_objective,
    opd_loss,
    roll_opd_loss,
    verl_opd_loss,
)
from .roll_launcher import (
    SUPPORTED_RL_ESTIMATORS,
    launch_roll_opd,
    launch_roll_rl,
    resolve_roll_root,
)
from .rewards import (
    AlignmentReward,
    ConversionReward,
    TaskGoalReward,
)
from .roll import RollTrainer
from .roll_env import OneUserROLLEnv, register_oneuser_env
from .sft import LlamaFactoryTrainer, prepare_sft
from .supervision import (
    export_teacher_examples,
    iter_teacher_examples,
    read_teacher_examples,
)

Trainer = RollTrainer

__all__ = [
    "AlignmentReward",
    "BUILTIN_OPD_OBJECTIVES",
    "ConversionReward",
    "ForwardKLOPD",
    "GKDOPD",
    "LlamaFactoryTrainer",
    "OPDLoss",
    "OPDLossConfig",
    "OPDObjective",
    "OPDTrainerAdapter",
    "OneUserRLEpisode",
    "OneUserROLLEnv",
    "RLEpisode",
    "RLStep",
    "ReverseKLOPD",
    "RollTrainer",
    "SFTExample",
    "SUPPORTED_RL_ESTIMATORS",
    "TaskGoalReward",
    "Trainer",
    "TrainingResult",
    "TrustRegionOPD",
    "build_opd_objective",
    "export_teacher_examples",
    "iter_teacher_examples",
    "launch_roll_opd",
    "launch_roll_rl",
    "opd_loss",
    "prepare_sft",
    "read_native_examples",
    "read_teacher_examples",
    "register_oneuser_env",
    "resolve_roll_root",
    "roll_opd_loss",
    "verl_opd_loss",
]
