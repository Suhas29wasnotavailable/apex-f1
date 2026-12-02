"""A Gymnasium environment: one car's pit wall, inside the full twenty-car simulator.

This is where reinforcement learning gets its chance to beat dynamic programming. The planners in
:mod:`apex.agents` solve a single car's race in clean air; this environment is the race itself --
traffic, failed passes, the queue behind a safety car, nineteen rivals running their own plan. If
RL earns its place anywhere in this project, it is by learning something about that race the
clean-air model cannot represent.

**Observation.** The controlled car's :class:`~apex.sim.strategy.CarView`, flattened, and nothing
else about the race -- plus a fixed description of the circuit (pit loss, tyre curves, flag hazards)
taken from the same fitted parameters the planners read. The circuit description is what lets one
policy race at every circuit, and is what makes it meaningful to test the policy at circuits it was
never trained on.

**Action.** Stay out, or stop for one of the compounds. Illegal actions are *masked*, not punished:
the mask is in ``info["action_mask"]`` and the policy's logits are set to minus infinity before
sampling (Huang & Ontañón, 2020). The mask encodes the simulator's own legality rules plus the stint
limits in :data:`apex.agents.model.DEFAULT_MAX_STINT`, so the learner is held to the same range of
tyre life the planners are.

**Reward.** Minus each lap's time over the scenario's reference lap, in tens of seconds. Summed over
a race this is minus race time up to a constant -- exactly the quantity the dynamic program
minimises, so whatever the comparison shows is a difference in *method*, not in objective.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import gymnasium as gym
import numpy as np
import numpy.typing as npt

from apex.agents.model import RaceModel, StintSupport
from apex.calibrate.params import ParameterSet
from apex.config import AppSettings, get_settings
from apex.config.settings import SimulationSettings
from apex.seeding import SeedBundle
from apex.sim.race import Decision, RaceSimulator
from apex.sim.scenario import RaceScenario, from_grid
from apex.sim.strategies import ReactiveRules
from apex.sim.strategy import CarView, PitCall, Strategy, TrackPhase
from apex.sim.trace import RaceTrace

__all__ = ["EGO", "FIELD_SIZE", "RaceEnv", "World", "action_mask", "observe", "world_settings"]

EGO = "EGO"
FIELD_SIZE = 20
_REWARD_SCALE_S = 10.0
_MAX_LAPS = 80.0
_MAX_STINT = 45.0
_GAP_CLIP_S = 30.0


@dataclass(frozen=True)
class World:
    """Which race the agent is in.

    ``deterministic`` is the world of the project's claim: no safety cars and no lap-time noise.
    Overtaking is still a draw against the fitted pass probability, because a pass that always
    succeeded or always failed would delete the one interaction between cars the simulator has.
    ``stochastic`` is the fitted race in full.
    """

    name: str
    stochastic: bool

    @property
    def schedule(self) -> dict[int, TrackPhase] | None:
        """An empty imposed schedule means every lap is green; ``None`` means draw the flags."""
        return None if self.stochastic else {}


DETERMINISTIC = World("deterministic", stochastic=False)
STOCHASTIC = World("stochastic", stochastic=True)


def world_settings(settings: AppSettings, world: World) -> AppSettings:
    """The simulator's settings for a world: lap-time noise is off in the deterministic one."""
    simulation = SimulationSettings(
        **{**settings.simulation.model_dump(), "lap_time_noise": world.stochastic}
    )
    return settings.model_copy(update={"simulation": simulation})


def circuit_context(model: RaceModel) -> list[float]:
    """A fixed description of the circuit, from the fitted parameters alone."""
    features = [
        model.pit_loss_green_s / 30.0,
        model.pit_loss_neutralised_s / 30.0,
        model.total_laps / _MAX_LAPS,
    ]
    for compound in model.compounds:
        delta = model.tyre_delta[compound]
        features += [delta[1] / 3.0, delta[10] / 3.0, delta[20] / 3.0]
    hazards = {f.phase: f.per_lap_probability for f in model.flags}
    features += [
        hazards.get(TrackPhase.SAFETY_CAR, 0.0) * 50.0,
        hazards.get(TrackPhase.VIRTUAL_SAFETY_CAR, 0.0) * 50.0,
    ]
    return features


def observe(view: CarView, model: RaceModel, context: list[float]) -> npt.NDArray[np.float32]:
    """Flatten a view, plus the circuit context, into the policy's input."""
    compounds = model.compounds
    cap = model.support.max_laps.get(view.compound, model.total_laps)
    gap = [
        1.0 if g is None else min(max(g, 0.0), _GAP_CLIP_S) / _GAP_CLIP_S
        for g in (view.gap_ahead_s, view.gap_behind_s)
    ]
    state = [
        view.race_progress,
        view.laps_remaining / _MAX_LAPS,
        *[1.0 if view.compound == c else 0.0 for c in compounds],
        view.tyre_age / _MAX_STINT,
        (cap - view.tyre_age) / _MAX_STINT,
        min((cap - view.tyre_age), view.laps_remaining + 1) / _MAX_STINT,
        1.0 if view.has_run_two_compounds else 0.0,
        *[1.0 if view.phase is p else 0.0 for p in TrackPhase],
        view.phase_laps_remaining / 5.0,
        view.position / FIELD_SIZE,
        *gap,
        view.stops / 3.0,
    ]
    return np.asarray(state + context, dtype=np.float32)


def action_mask(view: CarView, model: RaceModel) -> npt.NDArray[np.bool_]:
    """Which of (stay, stop for compound 0, 1, ...) are allowed."""
    pit = model.may_pit(view.lap, view.tyre_age)
    support = model.support
    mask = np.array([True] + [pit] * len(model.compounds), dtype=np.bool_)
    # Staying out is masked when the set could not then run the next lap.
    if pit and view.lap < view.total_laps and not support.allows(view.compound, view.tyre_age + 1):
        mask[0] = False
    return mask


class RaceEnv(gym.Env[npt.NDArray[np.float32], int]):
    """One controlled car racing a field that runs a fixed rule-based strategy.

    Args:
        params: Fitted parameters.
        circuits: ``{circuit: race laps}`` to sample from at each reset.
        world: Deterministic or stochastic.
        grid_slots: Starting positions to sample the controlled car's slot from.
        field: The strategy every other car runs.
        settings: Base configuration; lap-time noise is set by ``world``.
        seed: Root seed. Episode ``k`` of a given circuit and world is a fixed race, so evaluation
            episodes can be replayed against any other strategy under common random numbers.
    """

    metadata = {"render_modes": []}  # noqa: RUF012 -- gymnasium declares it on the instance

    def __init__(
        self,
        params: ParameterSet,
        circuits: dict[str, int],
        *,
        world: World = STOCHASTIC,
        grid_slots: tuple[int, ...] = tuple(range(1, FIELD_SIZE + 1)),
        field: Strategy | None = None,
        settings: AppSettings | None = None,
        support: StintSupport | None = None,
        bundle: SeedBundle | None = None,
    ) -> None:
        base = settings or get_settings()
        self.params = params
        self.circuits = dict(sorted(circuits.items()))
        self.world = world
        self.grid_slots = grid_slots
        self.field = field or ReactiveRules(target_stops=1)
        self.settings = world_settings(base, world)
        self.support = support or StintSupport()
        self.simulator = RaceSimulator(params, self.settings)
        self.bundle = (bundle or base.seeds()).derive("rl").derive(world.name)

        probe = self._scenario(next(iter(self.circuits)), 1)
        model = self._model(probe)
        self.n_actions = 1 + len(model.compounds)
        size = len(observe(_dummy_view(model), model, circuit_context(model)))
        self.observation_space = gym.spaces.Box(-5.0, 5.0, shape=(size,), dtype=np.float32)
        self.action_space = gym.spaces.Discrete(self.n_actions)

        self._race: Any = None
        self._decision: Decision | None = None
        self._model_cache: dict[str, tuple[RaceModel, list[float]]] = {}
        self.scenario: RaceScenario | None = None
        self.trace: RaceTrace | None = None

    # ------------------------------------------------------------------ building a race

    def _scenario(self, circuit: str, slot: int) -> RaceScenario:
        rivals = [f"R{index:02d}" for index in range(1, FIELD_SIZE)]
        grid = [*rivals[: slot - 1], EGO, *rivals[slot - 1 :]]
        return from_grid(
            self.params,
            circuit=circuit,
            season=2025,
            total_laps=self.circuits[circuit],
            grid=grid,
            settings=self.settings,
        )

    def _model(self, scenario: RaceScenario) -> RaceModel:
        return RaceModel.for_scenario(
            self.params,
            scenario,
            driver=EGO,
            settings=self.settings,
            support=self.support,
            stochastic=self.world.stochastic,
        )

    def model_for(self, circuit: str) -> tuple[RaceModel, list[float]]:
        if circuit not in self._model_cache:
            model = self._model(self._scenario(circuit, 1))
            self._model_cache[circuit] = (model, circuit_context(model))
        return self._model_cache[circuit]

    # ------------------------------------------------------------------ gymnasium

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[npt.NDArray[np.float32], dict[str, Any]]:
        super().reset(seed=seed)
        options = options or {}
        names = list(self.circuits)
        circuit = options.get("circuit") or names[int(self.np_random.integers(len(names)))]
        slot = int(
            options.get("slot")
            or self.grid_slots[int(self.np_random.integers(len(self.grid_slots)))]
        )
        episode = int(options.get("episode", self.np_random.integers(2**31)))

        self.scenario = self._scenario(circuit, slot)
        self.circuit = circuit
        bundle = self.bundle.derive(circuit).episode(episode)
        self._race = self.simulator.simulate(
            self.scenario, self.field, bundle, schedule=self.world.schedule, controlled=EGO
        )
        self.trace = None
        self._decision = next(self._race)
        return self._obs(), self._info()

    def step(
        self, action: int
    ) -> tuple[npt.NDArray[np.float32], float, bool, bool, dict[str, Any]]:
        assert self._decision is not None, "call reset() first"
        model, _ = self.model_for(self.circuit)
        before = self._decision
        call = None if action == 0 else PitCall(compound=model.compounds[action - 1])
        try:
            self._decision = self._race.send(call)
        except StopIteration as finished:
            self.trace = finished.value
            assert self.trace is not None
            result = next(r for r in self.trace.results if r.driver == EGO)
            reward = -(result.total_time_s - before.elapsed_s - before.reference_lap_s)
            info = {"finish_position": result.finish_position, "race_time_s": result.total_time_s}
            return self._obs(before.view), reward / _REWARD_SCALE_S, True, False, info
        reward = -(self._decision.elapsed_s - before.elapsed_s - before.reference_lap_s)
        return self._obs(), reward / _REWARD_SCALE_S, False, False, self._info()

    def _obs(self, view: CarView | None = None) -> npt.NDArray[np.float32]:
        model, context = self.model_for(self.circuit)
        assert self._decision is not None
        return observe(view or self._decision.view, model, context)

    def _info(self) -> dict[str, Any]:
        model, _ = self.model_for(self.circuit)
        assert self._decision is not None
        return {"action_mask": action_mask(self._decision.view, model)}


def _dummy_view(model: RaceModel) -> CarView:
    return CarView(
        driver=EGO,
        lap=1,
        total_laps=model.total_laps,
        position=1,
        compound=model.starting_compound,
        tyre_age=0,
        stops=0,
        gap_ahead_s=None,
        gap_behind_s=None,
        phase=TrackPhase.GREEN,
        phase_laps_remaining=0,
        compounds_used=frozenset({model.starting_compound}),
        available_compounds=model.compounds,
        must_still_use_another_compound=True,
    )
