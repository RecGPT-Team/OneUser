"""Independent one-step memory plugin for operator-swap experiments."""

from oneuser.simulator import RecentMemory


def build_memory():
    return RecentMemory(capacity=1)
