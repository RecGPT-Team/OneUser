from __future__ import annotations

from typing import Callable, Optional, Sequence

from oneuser.types import (
    ActionSpec,
    Blocks,
    Decision,
    Messages,
    Observation,
    Transition,
    Usage,
    UserContext,
)
from .api import Codec, Memory, Profile
from .codecs import ActionCodec


class ModularSimulator:
    """Combine a profile, memory, generator, and action codec into a user simulator."""

    def __init__(
        self,
        profile: Profile,
        memory: Memory,
        codec: Optional[Codec] = None,
        generator: Optional[Callable[[Messages], object]] = None,
        *,
        policy: Optional[Codec] = None,
    ) -> None:
        resolved_codec = codec or policy or ActionCodec()
        if generator is None:
            raise ValueError("ModularSimulator requires a generator callable")
        self.profile = profile
        self.memory = memory
        self.codec: Codec = resolved_codec
        self.generator = generator
        self.profile_blocks: Blocks = ()

    @property
    def policy(self) -> Codec:
        return self.codec

    def reset(self, user: UserContext, *, seed: int = 0) -> None:
        self.profile_blocks = self.profile.build(user)
        self.memory.reset()
        if hasattr(self.generator, "reset"):
            self.generator.reset(seed=seed)

    def _memory_schema(self):
        fn = getattr(self.memory, "write_schema", None)
        return fn() if callable(fn) else None

    def messages(
        self, observation: Observation, actions: Sequence[ActionSpec]
    ) -> Messages:
        return self.codec.messages(
            self.profile_blocks,
            self.memory.read(observation),
            observation,
            actions,
            memory_schema=self._memory_schema(),
        )

    def act(
        self, observation: Observation, actions: Sequence[ActionSpec]
    ) -> Decision:
        msgs = self.messages(observation, actions)
        output = self.generator(msgs)
        usage = Usage()
        if isinstance(output, tuple) and len(output) >= 1:
            raw_text = str(output[0])
            in_tok = int(output[1] or 0) if len(output) > 1 else 0
            out_tok = int(output[2] or 0) if len(output) > 2 else 0
            lat = float(output[3]) if len(output) > 3 and output[3] is not None else None
            usage = Usage(
                input_tokens=in_tok,
                output_tokens=out_tok,
                llm_calls=1,
                latency_ms=lat,
            )
        else:
            raw_text = str(output)
            usage = Usage(llm_calls=1)
        decision = self.codec.decode(raw_output=raw_text)
        return Decision(
            raw_output=decision.raw_output,
            action=decision.action,
            thought=decision.thought,
            memory_write=decision.memory_write,
            usage=usage,
        )

    def observe(
        self, before: Observation, decision: Decision, result: Transition
    ) -> None:
        self.memory.write(before, decision, result)


ComposedSimulator = ModularSimulator
