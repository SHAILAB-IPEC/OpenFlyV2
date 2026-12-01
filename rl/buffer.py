from dataclasses import dataclass, field
from typing import Any

from .context import ActorContext
from .sde_sampler import FlowTrace


@dataclass
class PolicyDecision:
    context: ActorContext
    flow: FlowTrace | None        # Present for ALL stochastic chunks, including stops.
    raw_chunk: Any                 # decoded dataset action units, before canonical conversion
    policy_version: str
    history_seed: int
    primitive_indices: list[int] = field(default_factory=list)
    prefix_width: int | None = None  # Preserve the sampled VLM chunk/padding layout on replay.
    gaussian: Any = None  # EG-FPO action density, never an SDE transition trace.

    @property
    def stop(self):
        """Whether the FIRST native action stops (later rows may also stop)."""
        from .contracts import native_action
        return bool(native_action(self.raw_chunk[0, 0].tolist())[-1])


@dataclass
class PrimitiveStep:
    receipt: dict
    decision_index: int


@dataclass
class Member:
    member_id: int
    policy_seed: int
    attempt_id: str
    decisions: list[PolicyDecision]
    primitives: list[PrimitiveStep]
    reward: dict | None
    anchor_fingerprint: str
    history_fingerprint: str
    effective_budget: int
    reset_provenance: dict = field(default_factory=dict)
    timings: dict = field(default_factory=dict)


@dataclass
class RolloutGroup:
    group_id: str
    task_id: str
    env_id: str
    policy_version: str
    reward_version: str
    sampler_version: str
    members: list[Member]
    advantages: Any = None
    metadata: dict = field(default_factory=dict)

    def summary(self):
        return {"group_id": self.group_id, "task_id": self.task_id, "env_id": self.env_id,
                "policy_version": self.policy_version, "rewards": [m.reward for m in self.members],
                "advantages": None if self.advantages is None else self.advantages.tolist(),
                # bundled frame bytes (disagg bundle_frames) stay out of JSON summaries
                "metadata": {k: v for k, v in self.metadata.items() if k != "frames"},
                "member_timings": [m.timings for m in self.members],
                "environment_steps": sum(len(m.primitives) for m in self.members)}
