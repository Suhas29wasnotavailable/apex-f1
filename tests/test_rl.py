"""The reinforcement-learning environment and the PPO learner."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("gymnasium")
pytest.importorskip("torch")

from gymnasium.utils.env_checker import check_env

from apex.rl.env import DETERMINISTIC, EGO, STOCHASTIC, RaceEnv
from apex.rl.policy_strategy import PolicyStrategy
from apex.rl.ppo import Policy, PPOConfig, evaluate_greedy, train
from tests.test_sim import CIRCUIT, parameters, settings


def _env(world=STOCHASTIC, laps: int = 20) -> RaceEnv:  # type: ignore[no-untyped-def]
    return RaceEnv(
        parameters(safety_car_probability=0.04),
        {CIRCUIT: laps},
        world=world,
        settings=settings(),
    )


def test_the_environment_satisfies_the_gymnasium_api() -> None:
    check_env(_env(), skip_render_check=True)


def test_rewards_sum_to_minus_race_time_over_the_reference() -> None:
    env = _env(DETERMINISTIC)
    _, info = env.reset(seed=1, options={"slot": 4})
    # A car starting fourth is already three grid slots behind the line when the race begins.
    assert env._decision is not None
    start = env._decision.elapsed_s
    assert start > 0.0
    total, done = 0.0, False
    while not done:
        action = 0 if info["action_mask"][0] else 3
        _, reward, done, _, info = env.step(action)
        total += reward
    assert env.scenario is not None
    reference = env.scenario.anchor.reference_lap_s * env.scenario.total_laps
    assert total * 10.0 == pytest.approx(-(info["race_time_s"] - start - reference), abs=1e-6)


def test_the_mask_forbids_what_the_simulator_would_refuse() -> None:
    env = _env()
    _, info = env.reset(seed=2)
    # Lap one: the pit lane is closed, so only staying out is allowed.
    assert info["action_mask"].tolist() == [True, False, False, False]


def test_the_mask_forces_a_stop_at_the_stint_limit() -> None:
    env = _env(DETERMINISTIC, laps=60)
    _, info = env.reset(seed=3)
    laps_on_tyre = 0
    done = False
    while not done:
        mask = info["action_mask"]
        if not mask[0]:
            assert laps_on_tyre + 2 > env.support.max_laps["MEDIUM"]
            break
        _, _, done, _, info = env.step(0)
        laps_on_tyre += 1
    else:  # pragma: no cover
        pytest.fail("never reached the stint limit")


def test_the_same_episode_is_the_same_race() -> None:
    first, second = _env(), _env()
    a, _ = first.reset(options={"episode": 7, "slot": 3})
    b, _ = second.reset(options={"episode": 7, "slot": 3})
    for _ in range(10):
        a, ra, *_ = first.step(0)
        b, rb, *_ = second.step(0)
        assert ra == rb
    assert np.array_equal(a, b)


def test_ppo_runs_end_to_end_and_its_policy_races_legally() -> None:
    policy, history = train(
        lambda _: _env(),
        PPOConfig(total_steps=2_048, n_envs=4, rollout_steps=128, minibatch=256),
        log=lambda _: None,
    )
    assert isinstance(policy, Policy)
    assert history
    results = evaluate_greedy(policy, _env(), [{"episode": e, "slot": 5} for e in range(3)])
    assert all(1 <= r["finish_position"] <= 20 for r in results)

    env = _env()
    model, context = env.model_for(CIRCUIT)
    strategy = PolicyStrategy(policy, model, context)
    from apex.sim import RaceSimulator  # noqa: PLC0415

    env.reset(seed=0)
    assert env.scenario is not None
    rules = env.field
    strategies = {e.driver: rules for e in env.scenario.entrants}
    strategies[EGO] = strategy
    trace = RaceSimulator(env.params, env.settings).run(
        env.scenario, strategies, env.bundle.derive("x").episode(0)
    )
    assert len({s.compound for s in trace.stints if s.driver == EGO}) >= 2
