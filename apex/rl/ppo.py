"""Proximal Policy Optimisation, in one file, with invalid-action masking.

Written out rather than imported so that every choice is visible and the comparison with dynamic
programming is between two methods rather than between one method and a library's defaults. It is
the standard clipped-surrogate PPO (Schulman et al., 2017) with the implementation details that are
known to matter (Huang et al., "The 37 Implementation Details of PPO", 2022): generalised advantage
estimation, per-minibatch advantage normalisation, a clipped value loss, orthogonal initialisation,
a linearly annealed learning rate, global gradient-norm clipping, and an early stop on approximate
KL.

Two choices specific to this problem:

* **Masking, not penalties.** Illegal pit calls get a logit of minus infinity, so the policy never
  samples them and no gradient is spent learning that the pit lane is closed on lap one.
* **No discounting.** The reward is minus lap time and the episode is a race of fixed length, so the
  undiscounted return *is* the objective. Discounting would make a stop's cost today loom larger
  than the time it saves at the end of the race -- an agent that systematically pits late for no
  reason.

Environments are stepped in lock-step in one process so that each policy forward pass is a batch;
the simulator itself is single-threaded Python, so this is where the throughput comes from.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from apex.rl.env import RaceEnv

__all__ = ["PPOConfig", "Policy", "evaluate_greedy", "train"]


@dataclass(frozen=True)
class PPOConfig:
    total_steps: int = 600_000
    n_envs: int = 16
    rollout_steps: int = 256
    """Per environment, per update: 16 x 256 = 4,096 decisions, about 70 races."""
    epochs: int = 4
    minibatch: int = 1_024
    learning_rate: float = 3e-4
    gamma: float = 1.0
    gae_lambda: float = 0.95
    clip: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    max_grad_norm: float = 0.5
    target_kl: float = 0.03
    hidden: int = 128
    seed: int = 0


STAY_PRIOR = 60.0
"""Initial odds of staying out against any one stop."""


class Policy(nn.Module):
    """Separate actor and critic MLPs on the same observation."""

    def __init__(self, n_obs: int, n_actions: int, hidden: int = 128) -> None:
        super().__init__()

        def mlp(out: int, gain: float) -> nn.Sequential:
            layers: list[nn.Module] = [
                _init(nn.Linear(n_obs, hidden)),
                nn.Tanh(),
                _init(nn.Linear(hidden, hidden)),
                nn.Tanh(),
                _init(nn.Linear(hidden, out), gain),
            ]
            return nn.Sequential(*layers)

        self.actor = mlp(n_actions, 0.01)
        # A prior on the action, not a constraint. With uniform initial logits a fresh policy asks
        # to stop on three laps in four, finishes every early race forty pit stops down, and learns
        # one thing very fast: never stop. Its entropy then collapses before it has explored *when*
        # to stop, and the stint-limit mask ends up making every stop for it -- which is exactly
        # what the first trained policies in this repository did. Starting the "stay out" logit at
        # log(60) makes a fresh policy stop about once in twenty laps instead: wrong, but in the
        # right neighbourhood for learning to be about timing.
        last = self.actor[-1]
        assert isinstance(last, nn.Linear)
        with torch.no_grad():
            last.bias[0] = float(np.log(STAY_PRIOR))
        self.critic = mlp(1, 1.0)

    def distribution(
        self, obs: torch.Tensor, mask: torch.Tensor
    ) -> torch.distributions.Categorical:
        logits = self.actor(obs).masked_fill(~mask, -1e9)
        return torch.distributions.Categorical(logits=logits)

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.critic(obs)
        return out.squeeze(-1)

    @torch.no_grad()
    def act_greedy(self, obs: np.ndarray, mask: np.ndarray) -> int:
        logits = self.actor(torch.as_tensor(obs[None]))[0].masked_fill(~torch.as_tensor(mask), -1e9)
        return int(logits.argmax())


def _init(layer: nn.Linear, gain: float = float(np.sqrt(2))) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, gain)
    nn.init.constant_(layer.bias, 0.0)
    return layer


def train(  # noqa: PLR0915 -- one readable loop beats five helpers that share its state
    make_env: Callable[[int], RaceEnv],
    config: PPOConfig,
    *,
    log: Callable[[str], None] = print,
    checkpoint: Path | None = None,
    init: Policy | None = None,
) -> tuple[Policy, list[dict[str, float]]]:
    """Train a policy, from scratch or from ``init``. Returns it and per-update diagnostics."""
    torch.manual_seed(config.seed)
    rng = np.random.default_rng(config.seed)
    envs = [make_env(i) for i in range(config.n_envs)]
    n_obs = envs[0].observation_space.shape[0]  # type: ignore[index]
    n_act = envs[0].n_actions
    policy = init or Policy(n_obs, n_act, config.hidden)
    optimiser = torch.optim.Adam(policy.parameters(), lr=config.learning_rate, eps=1e-5)

    obs = np.zeros((config.n_envs, n_obs), dtype=np.float32)
    masks = np.zeros((config.n_envs, n_act), dtype=bool)
    for i, env in enumerate(envs):
        o, info = env.reset(seed=int(rng.integers(2**31)))
        obs[i], masks[i] = o, info["action_mask"]

    T, N = config.rollout_steps, config.n_envs  # noqa: N806 -- the paper's notation
    updates = max(1, config.total_steps // (T * N))
    history: list[dict[str, float]] = []
    finished_returns: list[float] = []
    started = time.time()

    for update in range(updates):
        lr = config.learning_rate * (1.0 - update / updates)
        for group in optimiser.param_groups:
            group["lr"] = lr

        b_obs = np.zeros((T, N, n_obs), dtype=np.float32)
        b_mask = np.zeros((T, N, n_act), dtype=bool)
        b_act = np.zeros((T, N), dtype=np.int64)
        b_logp = np.zeros((T, N), dtype=np.float32)
        b_rew = np.zeros((T, N), dtype=np.float32)
        b_done = np.zeros((T, N), dtype=np.float32)
        b_val = np.zeros((T, N), dtype=np.float32)
        running = [0.0] * N

        for t in range(T):
            with torch.no_grad():
                current = torch.as_tensor(obs)
                dist = policy.distribution(current, torch.as_tensor(masks))
                action = dist.sample()  # type: ignore[no-untyped-call]
                b_logp[t] = dist.log_prob(action).numpy()  # type: ignore[no-untyped-call]
                b_val[t] = policy.value(current).numpy()
            b_obs[t], b_mask[t], b_act[t] = obs, masks, action.numpy()
            for i, env in enumerate(envs):
                o_i, r, done, _, info = env.step(int(action[i]))
                b_rew[t, i], b_done[t, i] = r, float(done)
                running[i] += r
                if done:
                    finished_returns.append(running[i])
                    running[i] = 0.0
                    o_i, info = env.reset(seed=int(rng.integers(2**31)))
                obs[i], masks[i] = o_i, info["action_mask"]

        with torch.no_grad():
            next_value = policy.value(torch.as_tensor(obs)).numpy()
        advantages = np.zeros((T, N), dtype=np.float32)
        last = np.zeros(N, dtype=np.float32)
        for t in reversed(range(T)):
            nonterminal = 1.0 - b_done[t]
            following = next_value if t == T - 1 else b_val[t + 1]
            delta = b_rew[t] + config.gamma * following * nonterminal - b_val[t]
            last = delta + config.gamma * config.gae_lambda * nonterminal * last
            advantages[t] = last
        returns = advantages + b_val

        flat = {
            "obs": torch.as_tensor(b_obs.reshape(T * N, n_obs)),
            "mask": torch.as_tensor(b_mask.reshape(T * N, n_act)),
            "act": torch.as_tensor(b_act.reshape(-1)),
            "logp": torch.as_tensor(b_logp.reshape(-1)),
            "adv": torch.as_tensor(advantages.reshape(-1)),
            "ret": torch.as_tensor(returns.reshape(-1)),
            "val": torch.as_tensor(b_val.reshape(-1)),
        }
        stats = _optimise(policy, optimiser, flat, config, rng)
        recent = finished_returns[-200:]
        row = {
            "update": float(update + 1),
            "steps": float((update + 1) * T * N),
            "mean_return": float(np.mean(recent)) if recent else float("nan"),
            "lr": lr,
            **stats,
        }
        history.append(row)
        if (update + 1) % 10 == 0 or update == updates - 1:
            log(
                f"update {update + 1:4d}/{updates}  steps {int(row['steps']):>8,}  "
                f"return {row['mean_return']:8.3f}  entropy {row['entropy']:.3f}  "
                f"kl {row['approx_kl']:.4f}  {time.time() - started:6.0f}s"
            )
            if checkpoint is not None:
                save(policy, config, checkpoint)
    return policy, history


def _optimise(
    policy: Policy,
    optimiser: torch.optim.Optimizer,
    batch: dict[str, torch.Tensor],
    config: PPOConfig,
    rng: np.random.Generator,
) -> dict[str, float]:
    size = batch["obs"].shape[0]
    approx_kl = entropy = clipfrac = 0.0
    for _ in range(config.epochs):
        order = torch.as_tensor(rng.permutation(size))
        for start in range(0, size, config.minibatch):
            idx = order[start : start + config.minibatch]
            dist = policy.distribution(batch["obs"][idx], batch["mask"][idx])
            logp = dist.log_prob(batch["act"][idx])  # type: ignore[no-untyped-call]
            ratio = (logp - batch["logp"][idx]).exp()
            adv = batch["adv"][idx]
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
            policy_loss = torch.max(
                -adv * ratio, -adv * ratio.clamp(1 - config.clip, 1 + config.clip)
            ).mean()

            value = policy.value(batch["obs"][idx])
            clipped = batch["val"][idx] + (value - batch["val"][idx]).clamp(
                -config.clip, config.clip
            )
            value_loss = (
                0.5
                * torch.max(
                    (value - batch["ret"][idx]) ** 2, (clipped - batch["ret"][idx]) ** 2
                ).mean()
            )
            ent = dist.entropy().mean()  # type: ignore[no-untyped-call]
            loss = policy_loss + config.value_coef * value_loss - config.entropy_coef * ent

            optimiser.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), config.max_grad_norm)
            optimiser.step()

            with torch.no_grad():
                log_ratio = logp - batch["logp"][idx]
                approx_kl = float(((log_ratio.exp() - 1) - log_ratio).mean())
                clipfrac = float(((ratio - 1).abs() > config.clip).float().mean())
                entropy = float(ent)
        if approx_kl > config.target_kl:
            break
    return {"approx_kl": approx_kl, "entropy": entropy, "clipfrac": clipfrac}


def evaluate_greedy(
    policy: Policy, env: RaceEnv, episodes: Sequence[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Race the policy, acting greedily, through each set of reset options."""
    out = []
    for options in episodes:
        obs, info = env.reset(options=options)
        done = False
        while not done:
            obs, _, done, _, info = env.step(policy.act_greedy(obs, info["action_mask"]))
        out.append({**options, **info})
    return out


def save(policy: Policy, config: PPOConfig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state": policy.state_dict(),
            "config": asdict(config),
            "n_obs": policy.actor[0].in_features,
            "n_actions": policy.actor[-1].out_features,
        },
        path,
    )


def load(path: Path) -> Policy:
    blob = torch.load(path, weights_only=False)
    policy = Policy(blob["n_obs"], blob["n_actions"], blob["config"]["hidden"])
    policy.load_state_dict(blob["state"])
    policy.eval()
    return policy
