"""Score a decision rule inside the decision model itself, by sampling races from it.

The full simulator is where strategies are compared for the experiment's headline numbers. This is
the other half: inside the model a planner was built for, the dynamic program's value is the exact
optimum, so any other rule's shortfall here is pure planning error with no model error mixed in.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from apex.agents.model import RaceModel
from apex.sim.strategy import PitCall, TrackPhase

__all__ = ["Decide", "sample_race_time"]

Decide = Callable[[int, TrackPhase, int, str, int, bool], PitCall | None]
"""``(lap, phase, phase_remaining, compound, laps_on_tyre, two_compounds_done) -> call``."""

_PENALTY_S = 1_000.0


def sample_race_time(model: RaceModel, decide: Decide, rng: np.random.Generator) -> float:
    """One race drawn from the model under ``decide``; illegal calls are treated as staying out.

    A rule that runs a set past its stint limit, or reaches the flag on one compound, is charged a
    fixed penalty. Every lap is still run: stopping the race at the violation would make a rule
    that breaks the limit early look *faster*, which is how the first version of this function
    reported a search beating the exact optimum by thirteen minutes.
    """
    lap, phase, remaining = 1, TrackPhase.GREEN, 0
    compound, laps, two = model.starting_compound, 0, False
    total = 0.0
    while lap <= model.total_laps:
        if not model.support.allows(compound, laps):
            total += _PENALTY_S
            laps = 0  # charged, then allowed to continue on the same compound
        call = decide(lap, phase, remaining, compound, laps, two)
        total += model.lap_time(lap, compound, laps, phase)
        if call is not None and model.may_pit(lap, laps):
            total += model.pit_loss(phase)
            two = two or call.compound != compound
            compound, laps = call.compound, 0
        else:
            laps += 1
        transitions = model.flag_transitions(lap, phase, remaining)
        weights = np.array([t[0] for t in transitions])
        _, phase, remaining = transitions[
            int(rng.choice(len(transitions), p=weights / weights.sum()))
        ]
        lap += 1
    if model.require_two_compounds and not two:
        total += _PENALTY_S
    return total
