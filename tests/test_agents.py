"""The planners: that they solve the race the simulator runs, and solve it correctly.

Three kinds of claim, each tested against an independent answer rather than against itself:

* the decision model computes the same lap times the simulator does (checked lap by lap against a
  simulated race),
* dynamic programming is exact (checked against brute-force enumeration of every plan, and against
  Monte Carlo estimates of its own policy's value),
* MCTS approaches the exact optimum.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from apex.agents.dp import DPStrategy, solve
from apex.agents.evaluate import sample_race_time
from apex.agents.mcts import MCTSPlanner
from apex.agents.model import RaceModel, StintSupport
from apex.sim import FixedStops, PitCall, RaceSimulator, ReactiveRules, TrackPhase, from_grid
from apex.sim.race import Decision
from tests.test_sim import CIRCUIT, bundle, parameters, settings

LAPS = 24


def _race(laps: int = LAPS, *, cars: int = 2, sc: float = 0.0):  # type: ignore[no-untyped-def]
    config = settings(lap_time_noise=False)
    params = parameters(safety_car_probability=sc)
    scenario = from_grid(
        params,
        circuit=CIRCUIT,
        season=2024,
        total_laps=laps,
        grid=[f"D{index:02d}" for index in range(1, cars + 1)],
        starting_compound="MEDIUM",
        # The first car is far faster than the rest, so it never meets traffic and its race is
        # exactly the clean-air race the model describes.
        pace_overrides={"D01": -20.0},
        settings=config,
    )
    return params, config, scenario


# --------------------------------------------------------------------------- the model


def test_model_lap_times_match_the_simulator_lap_for_lap() -> None:
    params, config, scenario = _race()
    plan = FixedStops(laps=(9, 17), compounds=("HARD", "SOFT"))
    trace = RaceSimulator(params, config).run(scenario, plan, bundle())
    model = RaceModel.for_scenario(
        params, scenario, driver="D01", settings=config, stochastic=False
    )

    compound, laps = "MEDIUM", 0
    for record in sorted((r for r in trace.laps if r.driver == "D01"), key=lambda r: r.lap):
        expected = model.lap_time(record.lap, compound, laps, TrackPhase.GREEN)
        if record.is_pit_lap:
            expected += model.pit_loss(TrackPhase.GREEN)
        assert record.lap_time_s == pytest.approx(expected, abs=1e-9), record.lap
        if record.is_pit_lap:
            compound = plan.compounds[[9, 17].index(record.lap)]
            laps = 0
        else:
            laps += 1


def test_flag_transitions_are_distributions() -> None:
    params, config, scenario = _race(sc=0.05)
    model = RaceModel.for_scenario(params, scenario, settings=config)
    for lap in range(1, LAPS + 1):
        for phase, remaining in model.phase_states():
            total = sum(p for p, _, _ in model.flag_transitions(lap, phase, remaining))
            assert total == pytest.approx(1.0)


# --------------------------------------------------------------------------- dynamic programming


def _plan_time(model: RaceModel, stops: tuple[tuple[int, str], ...]) -> float:
    """Race time of an open-loop plan in an all-green race, or inf if it breaks a rule."""
    compound, laps, two, total = model.starting_compound, 0, False, 0.0
    calls = dict(stops)
    for lap in range(1, model.total_laps + 1):
        if not model.support.allows(compound, laps):
            return float("inf")
        total += model.lap_time(lap, compound, laps, TrackPhase.GREEN)
        if lap in calls:
            if not model.may_pit(lap, laps):
                return float("inf")
            total += model.pit_loss(TrackPhase.GREEN)
            two = two or calls[lap] != compound
            compound, laps = calls[lap], 0
        else:
            laps += 1
    return total if two else float("inf")


def test_dp_matches_brute_force_over_every_one_and_two_stop_plan() -> None:
    params, config, scenario = _race(laps=20)
    support = StintSupport(max_laps={"SOFT": 9, "MEDIUM": 13, "HARD": 18})
    model = RaceModel.for_scenario(
        params, scenario, settings=config, support=support, stochastic=False
    )
    policy = solve(model)

    best = float("inf")
    compounds = model.compounds
    for n in (1, 2):
        for laps in itertools.combinations(range(2, model.total_laps), n):
            for tyres in itertools.product(compounds, repeat=n):
                best = min(best, _plan_time(model, tuple(zip(laps, tyres, strict=True))))

    assert policy.expected_time() == pytest.approx(best, abs=1e-6)
    assert _plan_time(model, policy.plan().stops) == pytest.approx(best, abs=1e-6)


def test_dp_respects_the_stint_limits_and_the_two_compound_rule() -> None:
    params, config, scenario = _race(laps=40)
    support = StintSupport(max_laps={"SOFT": 12, "MEDIUM": 15, "HARD": 20})
    model = RaceModel.for_scenario(
        params, scenario, settings=config, support=support, stochastic=False
    )
    plan = solve(model).plan()
    boundaries = [0, *[lap for lap, _ in plan.stops], model.total_laps]
    tyres = [model.starting_compound, *[c for _, c in plan.stops]]
    for (start, end), tyre in zip(itertools.pairwise(boundaries), tyres, strict=True):
        assert end - start <= support.max_laps[tyre]
    assert len(set(tyres)) >= 2


def test_stochastic_dp_value_is_its_policys_expected_time() -> None:
    params, config, scenario = _race(laps=30, sc=0.04)
    model = RaceModel.for_scenario(params, scenario, settings=config, stochastic=True)
    policy = solve(model)
    rng = np.random.default_rng(3)
    samples = np.array([sample_race_time(model, policy.act, rng) for _ in range(4_000)])
    error = 4 * samples.std() / np.sqrt(len(samples))
    assert abs(samples.mean() - policy.expected_time()) < error


def test_no_rule_beats_the_stochastic_optimum() -> None:
    params, config, scenario = _race(laps=30, sc=0.04)
    model = RaceModel.for_scenario(params, scenario, settings=config, stochastic=True)
    optimum = solve(model).expected_time()
    deterministic = solve(
        RaceModel.for_scenario(params, scenario, settings=config, stochastic=False)
    )
    rng = np.random.default_rng(5)
    blind = np.mean([sample_race_time(model, deterministic.act, rng) for _ in range(3_000)])
    assert blind >= optimum - 1.0


def test_the_stochastic_policy_takes_the_discounted_stop_under_a_safety_car() -> None:
    params, config, scenario = _race(laps=30, sc=0.04)
    policy = solve(RaceModel.for_scenario(params, scenario, settings=config, stochastic=True))
    # On the last lap of the deployment the discount is about to disappear: stop.
    assert policy.act(14, TrackPhase.SAFETY_CAR, 0, "MEDIUM", 13, False) is not None
    # With two more neutralised laps to come the discount is still there next lap, and the new set
    # would be a lap older at the flag: the exact solution waits. A rule that stops on the first
    # safety-car lap gives this away.
    assert policy.act(14, TrackPhase.SAFETY_CAR, 2, "MEDIUM", 13, False) is None
    # Under green, the same car does not stop on that lap.
    assert policy.act(14, TrackPhase.GREEN, 0, "MEDIUM", 13, False) is None


def test_dp_strategy_drives_the_simulator_legally() -> None:
    params, config, scenario = _race(laps=30, cars=6, sc=0.04)
    policy = solve(RaceModel.for_scenario(params, scenario, settings=config))
    trace = RaceSimulator(params, config).run(scenario, DPStrategy(policy), bundle("dp"))
    for driver in {r.driver for r in trace.results}:
        assert len({s.compound for s in trace.stints if s.driver == driver}) >= 2


# --------------------------------------------------------------------------- MCTS


def test_mcts_comes_close_to_the_exact_optimum() -> None:
    params, config, scenario = _race(laps=24, sc=0.04)
    model = RaceModel.for_scenario(params, scenario, settings=config, stochastic=True)
    policy = solve(model)
    gaps = []
    for seed in range(12):
        planner = MCTSPlanner(model, simulations=150, seed=seed)
        mine = sample_race_time(model, planner.decide, np.random.default_rng(seed))
        exact = sample_race_time(model, policy.act, np.random.default_rng(seed))
        gaps.append(mine - exact)
    # Within half a second a lap of the optimum on average, on common random numbers.
    assert np.mean(gaps) < 0.5 * model.total_laps


# --------------------------------------------------------------------------- stepping a race


def test_a_race_stepped_by_hand_is_the_race_run_by_a_strategy() -> None:
    params, config, scenario = _race(laps=20, cars=5, sc=0.05)
    simulator = RaceSimulator(params, config)
    rules = ReactiveRules(target_stops=1)
    reference = simulator.run(scenario, rules, bundle("same"))

    race = simulator.simulate(scenario, rules, bundle("same"), controlled="D03")
    decision: Decision = next(race)
    with pytest.raises(StopIteration) as finished:
        while True:
            call: PitCall | None = rules.decide(decision.view)
            decision = race.send(call)
    assert finished.value.value.results == reference.results
    assert finished.value.value.laps == reference.laps
