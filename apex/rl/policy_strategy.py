"""A trained policy behind the :class:`~apex.sim.strategy.Strategy` interface.

Lets a PPO policy be raced by :meth:`RaceSimulator.run` exactly like every other strategy, so the
experiment drives all of them through one code path.
"""

from __future__ import annotations

from dataclasses import dataclass

from apex.agents.model import RaceModel
from apex.rl.env import action_mask, observe
from apex.rl.ppo import Policy
from apex.sim.strategy import CarView, PitCall

__all__ = ["PolicyStrategy"]


@dataclass
class PolicyStrategy:
    policy: Policy
    model: RaceModel
    context: list[float]

    def reset(self) -> None:
        """The policy is a pure function of the view."""

    def decide(self, view: CarView) -> PitCall | None:
        mask = action_mask(view, self.model)
        action = self.policy.act_greedy(observe(view, self.model, self.context), mask)
        return None if action == 0 else PitCall(compound=self.model.compounds[action - 1])
