"""Exact race strategy by dynamic programming.

The project's central claim is that under deterministic dynamics Formula 1 strategy is a small
enough Markov decision process to solve exactly, so a learner has nothing to add. This module is the
"solve exactly" half: backward induction over every state one car's pit wall can be in.

**The state** at the start of a lap, after the flags for that lap are known:

* the lap,
* the compound fitted and the laps it has completed,
* whether the two-compound regulation is already satisfied,
* the flag state -- green, or which neutralisation and how many more laps it runs.

That last component is what makes the stochastic version solvable too. The flag process is a Markov
chain with known transition probabilities (the fitted hazards and durations), so folding it into the
state turns "react to a safety car" into an ordinary expectation inside the Bellman backup. With no
flags it collapses to a shortest path, and the optimal policy is an open-loop plan.

**The action** is the simulator's: stay out, or stop for one of the compounds.

**The objective** is expected race time in clean air (see :mod:`apex.agents.model` for what that
leaves out and why). With safety cars, a 57-lap race is about 135 thousand states and solves in
about fifty milliseconds, which is the quantitative content of "small enough": there is nothing here
a function approximator is needed for.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from apex.agents.model import RaceModel
from apex.sim.strategy import CarView, PitCall, TrackPhase

__all__ = ["DPPolicy", "DPStrategy", "Plan", "solve"]

_INFEASIBLE = np.inf
_STAY = 0


@dataclass(frozen=True)
class Plan:
    """An open-loop strategy: the stops a policy makes when every lap is green."""

    stops: tuple[tuple[int, str], ...]
    """``(lap, compound)`` for each stop, in order."""
    starting_compound: str
    expected_time_s: float

    def describe(self) -> str:
        legs = [self.starting_compound[0]]
        legs += [f"{compound[0]}@{lap}" for lap, compound in self.stops]
        return " -> ".join(legs)


@dataclass(frozen=True)
class DPPolicy:
    """The solved MDP: a value and an action for every reachable state.

    Arrays are indexed ``[lap, phase_state, compound, laps_on_tyre, two_compounds_done]``. Actions
    are 0 for stay out and ``1 + j`` for a stop onto ``model.compounds[j]``; -1 marks a state from
    which the race cannot be finished legally within the stint limits.
    """

    model: RaceModel
    value: npt.NDArray[np.float64]
    action: npt.NDArray[np.int8]
    phase_index: dict[tuple[TrackPhase, int], int]

    # ------------------------------------------------------------------ lookups

    def _phase(self, phase: TrackPhase, remaining: int) -> int:
        """Index of a flag state, clamping a remaining-duration the model has no state for.

        Under an imposed schedule -- validation replays real safety cars -- a neutralisation can run
        longer than the fitted mean duration. The nearest state the model has is the right answer:
        it is the same flag with as long a tail as the model can represent.
        """
        known = [k for (p, k) in self.phase_index if p is phase]
        if phase is TrackPhase.GREEN or not known:
            # A policy solved without the flag process has no state for a safety car and treats the
            # lap as green: that blindness is the deterministic world's defining assumption.
            return self.phase_index[(TrackPhase.GREEN, 0)]
        longest = max(known)
        return self.phase_index[(phase, min(max(remaining, 0), longest))]

    def expected_time(self, compound: str | None = None) -> float:
        """Expected race time from the start, on ``compound`` (the scenario's by default)."""
        start = compound or self.model.starting_compound
        green = self._phase(TrackPhase.GREEN, 0)
        return float(self.value[1, green, self.model.compounds.index(start), 0, 0])

    def best_start(self) -> str:
        """The starting compound with the lowest expected time."""
        return min(self.model.compounds, key=self.expected_time)

    def act(  # noqa: PLR0917 -- the shared Decide signature
        self, lap: int, phase: TrackPhase, remaining: int, compound: str, laps: int, two: bool
    ) -> PitCall | None:
        model = self.model
        laps = min(laps, self.action.shape[3] - 1)
        choice = int(
            self.action[
                lap, self._phase(phase, remaining), model.compounds.index(compound), laps, int(two)
            ]
        )
        if choice < 0:
            # Outside the region the policy can finish legally from, which only happens when some
            # other strategy put the car there. Stop for the best tyre available and recover.
            if not model.may_pit(lap, laps):
                return None
            return PitCall(compound=min(model.compounds, key=lambda c: model.tyre_delta[c][1]))
        if choice == _STAY:
            return None
        return PitCall(compound=model.compounds[choice - 1])

    def plan(self, compound: str | None = None) -> Plan:
        """Roll the policy forward through an all-green race."""
        model = self.model
        current = compound or model.starting_compound
        laps, two = 0, False
        stops: list[tuple[int, str]] = []
        for lap in range(1, model.total_laps + 1):
            call = self.act(lap, TrackPhase.GREEN, 0, current, laps, two)
            if call is None:
                laps += 1
                continue
            stops.append((lap, call.compound))
            two = two or call.compound != current
            current, laps = call.compound, 0
        return Plan(
            stops=tuple(stops),
            starting_compound=compound or model.starting_compound,
            expected_time_s=self.expected_time(compound),
        )


def solve(model: RaceModel) -> DPPolicy:
    """Backward induction over the whole race. Exact for ``model``."""
    compounds = model.compounds
    n_c = len(compounds)
    caps = np.array([model.support.max_laps.get(c, model.total_laps) for c in compounds])
    n_a = int(min(caps.max(), model.total_laps)) + 1  # laps_on_tyre 0 .. longest stint
    phases = model.phase_states()
    index = {state: i for i, state in enumerate(phases)}
    n_p = len(phases)
    total = model.total_laps

    value = np.full((total + 2, n_p, n_c, n_a, 2), _INFEASIBLE)
    action = np.full((total + 2, n_p, n_c, n_a, 2), -1, dtype=np.int8)

    # After the flag: zero to go if the race was run on two compounds, impossible otherwise.
    value[total + 1, :, :, :, 1] = 0.0
    value[total + 1, :, :, :, 0] = np.inf if model.require_two_compounds else 0.0

    ages = np.arange(n_a)
    within = ages[None, :] + 1 <= caps[:, None]  # may this set run one more lap?

    for lap in range(total, 0, -1):
        for p, (phase, remaining) in enumerate(phases):
            # Expected value of each post-lap tyre state, over the flags of the next lap.
            nxt = np.zeros((n_c, n_a, 2))
            for probability, next_phase, next_remaining in model.flag_transitions(
                lap, phase, remaining
            ):
                if probability > 0.0:  # 0 * inf is nan, and an impossible branch costs nothing
                    nxt += probability * value[lap + 1, index[(next_phase, next_remaining)]]

            run = np.array(
                [[model.lap_time(lap, c, int(a), phase) for a in ages] for c in compounds]
            )
            run = np.where(within, run, np.inf)

            # Stay out: the set ages by one lap.
            shifted = np.full((n_c, n_a, 2), np.inf)
            shifted[:, :-1, :] = nxt[:, 1:, :]
            best = run[:, :, None] + shifted
            choice = np.zeros((n_c, n_a, 2), dtype=np.int8)

            # Stop: same lap on the old set, plus the pit loss, then a fresh set next lap.
            pit_ok = np.array([model.may_pit(lap, int(a)) for a in ages])
            if pit_ok.any():
                loss = model.pit_loss(phase)
                for j, _target in enumerate(compounds):
                    for two in (0, 1):
                        # Changing compound satisfies the rule; refitting the same one does not.
                        after = np.array(
                            [nxt[j, 0, 1 if (two or i != j) else 0] for i in range(n_c)]
                        )
                        candidate = run + loss + after[:, None]
                        candidate = np.where(pit_ok[None, :], candidate, np.inf)
                        better = candidate < best[:, :, two] - 1e-9
                        best[:, :, two] = np.where(better, candidate, best[:, :, two])
                        choice[:, :, two] = np.where(better, j + 1, choice[:, :, two])

            feasible = np.isfinite(best)
            value[lap, p] = best
            action[lap, p] = np.where(feasible, choice, -1)

    return DPPolicy(model=model, value=value, action=action, phase_index=index)


@dataclass(frozen=True)
class DPStrategy:
    """A solved policy behind the :class:`~apex.sim.strategy.Strategy` interface.

    Stateless: every decision is a table lookup on the view, so one instance may serve a whole field
    -- and because a car's pace offset adds the same constant to every green lap whatever it does,
    the optimal policy really is the same for every car at a circuit.
    """

    policy: DPPolicy

    def reset(self) -> None:
        """Nothing to reset."""

    def decide(self, view: CarView) -> PitCall | None:
        return self.policy.act(
            view.lap,
            view.phase,
            view.phase_laps_remaining,
            view.compound,
            view.tyre_age,
            view.has_run_two_compounds,
        )
