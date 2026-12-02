"""The single-car decision model every planner in this package solves.

The simulator is a twenty-car system with traffic; a planner needs something it can enumerate. This
module extracts, from the same fitted parameters the simulator runs on, the part of a race that one
car's pit wall controls -- its own lap time as a function of its own tyres, the cost of a stop under
each flag, and the process that throws safety cars at it -- and nothing else.

**What is deliberately left out is traffic.** Dirty air, failed passes and the queue behind a safety
car all depend on nineteen other cars, and a model that tracked them would be the simulator again.
So the planners here solve the race a car would have in clean air, and are then *evaluated* in the
full simulator, where traffic exists. The gap between what a planner predicts and what it achieves
is exactly the value of the information it threw away, and is one of the things the experiment
measures. That is the honest version of the project's claim: dynamic programming is exact for the
model it is given, and the question is whether the model it is given is the race.

Every number here is looked up the way :class:`~apex.sim.race.RaceSimulator` looks it up. A test
asserts that lap for lap, so a planner can never be optimising a different race from the one it is
scored in.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from apex.calibrate.params import ParameterSet
from apex.calibrate.safety_car import NeutralisationModel
from apex.config import AppSettings, get_settings
from apex.sim.scenario import RaceScenario
from apex.sim.strategy import TrackPhase

__all__ = ["DEFAULT_MAX_STINT", "Flag", "RaceModel", "StintSupport"]

DEFAULT_MAX_STINT: dict[str, int] = {"SOFT": 25, "MEDIUM": 31, "HARD": 42}
"""The 90th percentile of stint length per compound, measured over every stint of the 2022-24
training seasons (743 soft, 1,462 medium, 1,332 hard stints).

The fitted degradation curves are quadratics with negative curvature, which PROGRESS.md already
records as almost certainly selection: a stint only runs long when the tyres are behaving. Past the
quadratic's vertex the model says a tyre gets *faster* with age -- Silverstone's hard tyre is 0.3 s
quicker at forty-five laps than at thirty. An optimiser handed that curve without limits finds the
error immediately and runs one-stop races on tyres no team would leave out. Holding every planner
to the range the data actually covers is the difference between solving the race and solving the
fit's extrapolation."""


@dataclass(frozen=True, slots=True)
class StintSupport:
    """The longest stint, per compound, a planner may plan for."""

    max_laps: dict[str, int] = field(default_factory=lambda: dict(DEFAULT_MAX_STINT))

    def allows(self, compound: str, laps_completed: int) -> bool:
        """Whether a set that has completed ``laps_completed`` laps may run one more."""
        return laps_completed + 1 <= self.max_laps.get(compound, 10_000)


@dataclass(frozen=True, slots=True)
class Flag:
    """One neutralisation kind, as the simulator draws it."""

    phase: TrackPhase
    per_lap_probability: float
    duration_laps: int
    lap_time_ratio: float


@dataclass(frozen=True)
class RaceModel:
    """One car's race, reduced to what its own decisions change.

    Built with :meth:`for_scenario`. All times are seconds; laps count from one.
    """

    total_laps: int
    compounds: tuple[str, ...]
    starting_compound: str
    reference_lap_s: float
    pace_s: float
    fuel_effect_s: float
    standing_start_s: float
    pit_loss_green_s: float
    pit_loss_neutralised_s: float
    min_stint_laps: int
    pit_lane_reopens_after_lap: int
    require_two_compounds: bool
    flags: tuple[Flag, ...]
    """Full safety car first, then virtual: the order the simulator offers them in."""
    tyre_delta: dict[str, tuple[float, ...]]
    """Lap time relative to a fresh reference-compound tyre, indexed by the age handed to the pace
    model (index 0 unused, so ``tyre_delta[c][age]`` reads naturally)."""
    support: StintSupport

    @classmethod
    def for_scenario(
        cls,
        params: ParameterSet,
        scenario: RaceScenario,
        *,
        driver: str | None = None,
        settings: AppSettings | None = None,
        support: StintSupport | None = None,
        stochastic: bool = True,
    ) -> RaceModel:
        """Extract the model for one car of one scenario.

        Args:
            params: The same fitted parameters the simulator runs on.
            scenario: The race.
            driver: Whose race. Only the car's pace offset depends on it, and that offset adds the
                same constant to every green lap whatever the strategy, so every car at a circuit
                gets the same optimal policy. Defaults to the first entrant.
            settings: Simulator mechanics: compounds, minimum stint, the two-compound rule.
            support: Stint-length limits. Defaults to the measured ones.
            stochastic: Include the safety-car process. ``False`` is the deterministic world of the
                project's claim, in which the only uncertainty left is traffic.
        """
        settings = settings or get_settings()
        sim = settings.simulation
        try:
            pace = params.circuit_pace_at(scenario.circuit)
        except KeyError:
            pace = params.pace
        try:
            green = params.pit_loss.circuit(scenario.circuit).seconds.value
        except KeyError:
            green = params.pit_loss.pooled.seconds.value
        neutral = (
            params.pit_loss.under_safety_car.seconds.value
            if params.pit_loss.under_safety_car is not None
            else green
        )
        entrant = next(
            (e for e in scenario.entrants if driver is None or e.driver == driver),
            None,
        )
        if entrant is None:
            raise KeyError(f"{driver!r} is not in this scenario")

        support = support or StintSupport()
        longest = max(support.max_laps.get(c, scenario.total_laps) for c in sim.compounds)
        horizon = max(longest, scenario.total_laps) + 2
        deltas = {
            compound: (
                0.0,
                *(pace.compound(compound).lap_time_delta(float(age)) for age in range(1, horizon)),
            )
            for compound in sim.compounds
        }

        flags: list[Flag] = []
        if stochastic:
            for model, phase in (
                (params.safety_car.safety_car, TrackPhase.SAFETY_CAR),
                (params.safety_car.virtual_safety_car, TrackPhase.VIRTUAL_SAFETY_CAR),
            ):
                flags.append(_flag(model, phase, scenario.circuit))

        opening = params.baseline.standing_start_s
        return cls(
            total_laps=scenario.total_laps,
            compounds=sim.compounds,
            starting_compound=entrant.starting_compound,
            reference_lap_s=scenario.anchor.reference_lap_s,
            pace_s=entrant.pace_s,
            fuel_effect_s=pace.fuel_effect_s.value,
            standing_start_s=0.0 if opening is None else opening.value,
            pit_loss_green_s=green,
            pit_loss_neutralised_s=neutral,
            min_stint_laps=sim.min_stint_laps,
            pit_lane_reopens_after_lap=sim.pit_lane_reopens_after_lap,
            require_two_compounds=sim.require_two_compounds and len(sim.compounds) > 1,
            flags=tuple(flags),
            tyre_delta=deltas,
            support=support,
        )

    # ------------------------------------------------------------------ one lap

    def progress(self, lap: int) -> float:
        return (lap - 1) / (self.total_laps - 1) if self.total_laps > 1 else 0.0

    def lap_time(self, lap: int, compound: str, laps_on_tyre: int, phase: TrackPhase) -> float:
        """Expected clean-air lap time, without pit loss, exactly as the simulator computes it."""
        if phase.is_neutralised:
            flag = next(f for f in self.flags if f.phase is phase)
            return self.reference_lap_s * flag.lap_time_ratio
        return (
            self.reference_lap_s
            + self.pace_s
            + self.tyre_delta[compound][laps_on_tyre + 1]
            + self.fuel_effect_s * self.progress(lap)
            + (self.standing_start_s if lap == 1 else 0.0)
        )

    def pit_loss(self, phase: TrackPhase) -> float:
        return self.pit_loss_neutralised_s if phase.is_neutralised else self.pit_loss_green_s

    def may_pit(self, lap: int, laps_on_tyre: int) -> bool:
        """Whether the simulator would accept a stop this lap."""
        return (
            lap > self.pit_lane_reopens_after_lap
            and laps_on_tyre >= self.min_stint_laps
            and lap < self.total_laps
        )

    # ------------------------------------------------------------------ the flag process

    def flag_transitions(
        self, lap: int, phase: TrackPhase, remaining: int
    ) -> list[tuple[float, TrackPhase, int]]:
        """Distribution of the flags shown on lap ``lap + 1``, given those on ``lap``.

        Mirrors ``RaceSimulator._advance_flags``: an active neutralisation counts down; otherwise
        the full safety car gets the first draw and the virtual one is drawn only if it fails; none
        may begin on the final lap; and a duration is capped at the laps left.
        """
        nxt = lap + 1
        if remaining > 0:
            return [(1.0, phase, remaining - 1)]
        if nxt >= self.total_laps or not self.flags:
            return [(1.0, TrackPhase.GREEN, 0)]
        out: list[tuple[float, TrackPhase, int]] = []
        survive = 1.0
        for flag in self.flags:
            capped = min(max(1, flag.duration_laps), self.total_laps - nxt)
            out.append((survive * flag.per_lap_probability, flag.phase, max(capped - 1, 0)))
            survive *= 1.0 - flag.per_lap_probability
        out.append((survive, TrackPhase.GREEN, 0))
        return out

    def phase_states(self) -> list[tuple[TrackPhase, int]]:
        """Every (phase, laps remaining) pair the flag process can be in."""
        states = [(TrackPhase.GREEN, 0)]
        for flag in self.flags:
            states.extend((flag.phase, k) for k in range(max(1, flag.duration_laps)))
        return states


def _flag(model: NeutralisationModel, phase: TrackPhase, circuit: str) -> Flag:
    try:
        probability = model.circuit(circuit).per_lap_probability.value
    except KeyError:
        probability = model.pooled.per_lap_probability.value
    duration = model.duration_laps
    ratio = model.lap_time_ratio
    return Flag(
        phase=phase,
        per_lap_probability=probability,
        duration_laps=max(1, round(duration.value)) if duration is not None else 1,
        lap_time_ratio=ratio.value if ratio is not None else 1.0,
    )
