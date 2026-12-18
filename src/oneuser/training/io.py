"""Backward-compatible alias for reading serialized SFT teacher examples."""

from .supervision import read_teacher_examples as read_native_examples

__all__ = ["read_native_examples"]
