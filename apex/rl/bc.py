"""Behaviour cloning: start the learner from the planner, then let RL improve on it.

This is the recipe behind most practical deep-RL systems that work, from AlphaGo's supervised
policy network to the supervised fine-tune that precedes RLHF: imitate a competent policy first, so
that reinforcement learning spends its samples *improving* behaviour rather than discovering it.

Here the competent policy is the dynamic program, which is optimal for the clean-air race but blind
to traffic. Cloning it into the network gives PPO a starting point that already knows tyre strategy;
fine-tuning in the full simulator is then a direct test of the project's question -- is there
anything about the real race, beyond what DP can model, that experience can teach?

The value head is fitted too, to the Monte Carlo returns of the expert's own races. Starting PPO
with a sharp actor and a random critic is a known way to destroy a cloned policy in the first
update: the advantages are noise, and the clipped objective faithfully follows them.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import torch
from torch import nn

from apex.agents.dp import DPPolicy, solve
from apex.rl.env import RaceEnv
from apex.rl.ppo import Policy

__all__ = ["Demonstrations", "clone", "collect"]

_REWARD_GAMMA = 1.0


@dataclass
class Demonstrations:
    obs: npt.NDArray[np.float32]
    mask: npt.NDArray[np.bool_]
    action: npt.NDArray[np.int64]
    ret: npt.NDArray[np.float32]


def collect(env: RaceEnv, episodes: int, *, seed: int = 0) -> Demonstrations:
    """Race the DP policy (solved for each circuit's model) and record what it saw and did."""
    rng = np.random.default_rng(seed)
    policies: dict[str, DPPolicy] = {}
    obs: list[npt.NDArray[np.float32]] = []
    mask: list[npt.NDArray[np.bool_]] = []
    act: list[int] = []
    ret: list[float] = []
    for _ in range(episodes):
        o, info = env.reset(seed=int(rng.integers(2**31)))
        model, _ = env.model_for(env.circuit)
        policy = policies.setdefault(env.circuit, solve(model))
        rewards: list[float] = []
        done = False
        while not done:
            assert env._decision is not None
            view = env._decision.view
            call = policy.act(
                view.lap,
                view.phase,
                view.phase_laps_remaining,
                view.compound,
                view.tyre_age,
                view.has_run_two_compounds,
            )
            action = 0 if call is None else 1 + model.compounds.index(call.compound)
            if not info["action_mask"][action]:
                action = int(np.flatnonzero(info["action_mask"])[0])
            obs.append(o)
            mask.append(info["action_mask"])
            act.append(action)
            o, r, done, _, info = env.step(action)
            rewards.append(float(r))
        acc = 0.0
        returns = []
        for r in reversed(rewards):
            acc = r + _REWARD_GAMMA * acc
            returns.append(acc)
        ret.extend(reversed(returns))
    return Demonstrations(
        obs=np.asarray(obs, dtype=np.float32),
        mask=np.asarray(mask, dtype=np.bool_),
        action=np.asarray(act, dtype=np.int64),
        ret=np.asarray(ret, dtype=np.float32),
    )


def clone(
    policy: Policy,
    data: Demonstrations,
    *,
    epochs: int = 30,
    batch: int = 2_048,
    lr: float = 1e-3,
    seed: int = 0,
    log: Callable[[str], None] = print,
) -> float:
    """Fit the actor to the expert's actions and the critic to its returns. Returns accuracy."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    optimiser = torch.optim.Adam(policy.parameters(), lr=lr)
    obs = torch.as_tensor(data.obs)
    mask = torch.as_tensor(data.mask)
    act = torch.as_tensor(data.action)
    ret = torch.as_tensor(data.ret)
    # Stops are rare -- two or three decisions in sixty -- so an unweighted loss is minimised by
    # never stopping. Weight each class by its inverse frequency among the decisions where a stop
    # was legal.
    counts = np.bincount(data.action, minlength=data.mask.shape[1]).astype(np.float64)
    weights = torch.as_tensor(
        counts.sum() / np.maximum(counts, 1.0) / len(counts), dtype=torch.float32
    ).clamp(max=50.0)
    ce = nn.CrossEntropyLoss(weight=weights)
    n = len(act)
    for epoch in range(epochs):
        order = torch.as_tensor(rng.permutation(n))
        for start in range(0, n, batch):
            idx = order[start : start + batch]
            logits = policy.actor(obs[idx]).masked_fill(~mask[idx], -1e9)
            loss = ce(logits, act[idx]) + 0.5 * ((policy.value(obs[idx]) - ret[idx]) ** 2).mean()
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
        if (epoch + 1) % 10 == 0:
            log(f"clone epoch {epoch + 1}/{epochs}  stop agreement {accuracy(policy, data):.3f}")
    return accuracy(policy, data)


@torch.no_grad()
def accuracy(policy: Policy, data: Demonstrations) -> float:
    """Agreement with the expert on the decisions that matter: those where it stopped.

    Plain per-decision accuracy is about 96% for a policy that never stops, so it says nothing.
    """
    logits = policy.actor(torch.as_tensor(data.obs)).masked_fill(~torch.as_tensor(data.mask), -1e9)
    chosen = logits.argmax(-1).numpy()
    stops = data.action > 0
    return float((chosen[stops] == data.action[stops]).mean()) if stops.any() else 1.0
