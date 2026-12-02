"""The experiment the repository exists for: does reinforcement learning beat dynamic programming?

Every strategy drives one car -- ``EGO``, starting tenth -- through the same races, against a field
of nineteen cars running the rule-based one-stop. Races are seeded per (world, circuit, episode), so
every strategy meets the same safety cars, the same lap-time noise and the same overtaking draws:
the comparison is *paired*, and differences are reported with paired confidence intervals.

Two worlds, as the claim is stated:

* **deterministic** -- no safety cars and no lap-time noise. The claim says DP is enough here.
* **stochastic** -- the fitted race in full. The claim says this is where RL might earn its place.

Strategies:

=====================  ==========================================================================
Rules, 1 stop          the field's own strategy: a plan, plus taking a cheap stop under a safety car
Rules, 2 stops         the same with two planned stops
DP, deterministic      the exact optimum of the clean-air model with no safety cars, as an
                       open-loop plan
DP, stochastic         the exact optimum of the clean-air model *with* the fitted flag process: a
                       closed-loop policy that knows what a safety car is worth
MCTS                   UCT on the stochastic clean-air model, re-planned every lap
PPO                    trained in the full simulator, at circuits other than the held-out ones
=====================  ==========================================================================
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from apex.agents.dp import DPStrategy, solve
from apex.agents.mcts import MCTSPlanner, MCTSStrategy
from apex.agents.model import RaceModel
from apex.calibrate.params import ParameterSet
from apex.config import AppSettings
from apex.rl.env import EGO, FIELD_SIZE, World, circuit_context, world_settings
from apex.sim.race import RaceSimulator
from apex.sim.scenario import RaceScenario, from_grid
from apex.sim.strategies import ReactiveRules
from apex.sim.strategy import Strategy

__all__ = [
    "Outcome",
    "StrategyFactory",
    "race_distances",
    "run_experiment",
    "split_circuits",
    "summarise",
]

EGO_SLOT = 10
"""Midfield. At the front a car mostly needs to not lose places, and at the back it has little to
lose; tenth is where a strategy call moves a car most, in both directions."""

StrategyFactory = Callable[[RaceScenario, RaceModel, RaceModel, World], Strategy]
"""``(scenario, deterministic model, stochastic model, world) -> strategy for the EGO car``."""


@dataclass(frozen=True)
class Outcome:
    world: str
    circuit: str
    agent: str
    episode: int
    position: int
    time_s: float


def race_distances(processed_laps: Path) -> dict[str, int]:
    """Race distance per circuit, from the most recent ingested race there.

    Distance is pre-race information -- it is printed on the ticket -- so reading it from a held-out
    race leaks nothing about how that race went.
    """
    frames = [
        pl.read_parquet(path, columns=["season", "circuit", "lap"])
        for path in sorted(processed_laps.glob("*.parquet"))
    ]
    laps = pl.concat(frames)
    latest = laps.group_by("circuit").agg(pl.col("season").max().alias("season"))
    distance = (
        laps.join(latest, on=["circuit", "season"])
        .group_by("circuit")
        .agg(pl.col("lap").max().alias("laps"))
    )
    return {str(row["circuit"]): int(row["laps"]) for row in distance.iter_rows(named=True)}


def split_circuits(
    circuits: Iterable[str], *, holdout: int, seed: int
) -> tuple[list[str], list[str]]:
    """A fixed random split, so the held-out circuits were chosen by a seed and not by hand."""
    names = sorted(circuits)
    order = np.random.default_rng(seed).permutation(len(names))
    held = sorted(names[i] for i in order[:holdout])
    return [n for n in names if n not in held], held


def _scenario(params: ParameterSet, settings: AppSettings, circuit: str, laps: int) -> RaceScenario:
    rivals = [f"R{index:02d}" for index in range(1, FIELD_SIZE)]
    grid = [*rivals[: EGO_SLOT - 1], EGO, *rivals[EGO_SLOT - 1 :]]
    return from_grid(
        params, circuit=circuit, season=2025, total_laps=laps, grid=grid, settings=settings
    )


def standard_agents(
    policies: dict[str, object] | None = None, *, mcts_simulations: int = 200
) -> dict[str, StrategyFactory]:
    """The strategies of the experiment, by display name."""

    def dp(stochastic: bool) -> StrategyFactory:
        def build(_: RaceScenario, det: RaceModel, sto: RaceModel, __: World) -> Strategy:
            return DPStrategy(solve(sto if stochastic else det))

        return build

    def mcts(_: RaceScenario, __: RaceModel, sto: RaceModel, ___: World) -> Strategy:
        return MCTSStrategy(MCTSPlanner(sto, simulations=mcts_simulations, seed=0))

    agents: dict[str, StrategyFactory] = {
        "Rules, 1 stop": lambda *_: ReactiveRules(target_stops=1),
        "Rules, 2 stops": lambda *_: ReactiveRules(target_stops=2),
        "DP, deterministic model": dp(stochastic=False),
        "DP, stochastic model": dp(stochastic=True),
        f"MCTS, {mcts_simulations} rollouts": mcts,
    }
    for name, policy in (policies or {}).items():
        agents[name] = _policy_factory(policy)
    return agents


def _policy_factory(policy: object) -> StrategyFactory:
    # Imported here so the planners run without torch installed.
    from apex.rl.policy_strategy import PolicyStrategy  # noqa: PLC0415

    def build(_: RaceScenario, __: RaceModel, sto: RaceModel, _world: World) -> Strategy:
        # The observation's circuit context always describes the fitted race, flags included, so a
        # policy reads the same description of a circuit in either world.
        return PolicyStrategy(policy, sto, circuit_context(sto))  # type: ignore[arg-type]

    return build


def run_experiment(
    params: ParameterSet,
    settings: AppSettings,
    distances: dict[str, int],
    agents: dict[str, StrategyFactory],
    worlds: Iterable[World],
    *,
    episodes: int,
    episodes_for: dict[str, int] | None = None,
    log: Callable[[str], None] = print,
) -> list[Outcome]:
    """Race every agent through every (world, circuit, episode)."""
    outcomes: list[Outcome] = []
    for world in worlds:
        ws = world_settings(settings, world)
        simulator = RaceSimulator(params, ws)
        field = ReactiveRules(target_stops=1)
        root = settings.seeds().derive("compete").derive(world.name)
        for circuit, laps in sorted(distances.items()):
            scenario = _scenario(params, ws, circuit, laps)
            det = RaceModel.for_scenario(
                params, scenario, driver=EGO, settings=ws, stochastic=False
            )
            sto = RaceModel.for_scenario(params, scenario, driver=EGO, settings=ws, stochastic=True)
            for name, factory in agents.items():
                ego = factory(scenario, det, sto, world)
                n = (episodes_for or {}).get(name, episodes)
                for episode in range(n):
                    strategies: dict[str, Strategy] = {
                        e.driver: field for e in scenario.entrants if e.driver != EGO
                    }
                    strategies[EGO] = ego
                    trace = simulator.run(
                        scenario,
                        strategies,
                        root.derive(circuit).episode(episode),
                        schedule=world.schedule,
                    )
                    result = next(r for r in trace.results if r.driver == EGO)
                    outcomes.append(
                        Outcome(
                            world.name,
                            circuit,
                            name,
                            episode,
                            result.finish_position,
                            result.total_time_s,
                        )
                    )
            log(f"  {world.name:13s} {circuit}")
    return outcomes


@dataclass(frozen=True)
class Row:
    world: str
    agent: str
    races: int
    mean_position: float
    delta_time_s: float
    delta_time_ci_s: float
    delta_position: float
    better_share: float
    worse_share: float


def summarise(
    outcomes: list[Outcome], *, baseline: str, circuits: set[str] | None = None
) -> list[Row]:
    """Paired comparison of each agent against ``baseline``, over common races."""
    frame = pl.DataFrame([o.__dict__ for o in outcomes])
    if circuits is not None:
        frame = frame.filter(pl.col("circuit").is_in(sorted(circuits)))
    base = frame.filter(pl.col("agent") == baseline).select(
        "world",
        "circuit",
        "episode",
        pl.col("time_s").alias("base_time"),
        pl.col("position").alias("base_pos"),
    )
    joined = frame.join(base, on=["world", "circuit", "episode"])
    rows: list[Row] = []
    for (world, agent), group in joined.group_by(["world", "agent"], maintain_order=True):
        dt = (group["time_s"] - group["base_time"]).to_numpy()
        dp = (group["position"] - group["base_pos"]).to_numpy()
        n = len(dt)
        ci = 1.96 * float(dt.std(ddof=1)) / math.sqrt(n) if n > 1 else float("nan")
        rows.append(
            Row(
                world=str(world),
                agent=str(agent),
                races=n,
                mean_position=float(group["position"].mean()),  # type: ignore[arg-type]
                delta_time_s=float(dt.mean()),
                delta_time_ci_s=ci,
                delta_position=float(dp.mean()),
                better_share=float((dp < 0).mean()),
                worse_share=float((dp > 0).mean()),
            )
        )
    return rows
