"""Monte Carlo tree search over the same decision model the dynamic program solves exactly.

Why have both? Because they fail differently. Dynamic programming needs the whole state space
enumerated and every transition probability written down; it is exact, and it is only possible
because :mod:`apex.agents.model` keeps the race small. MCTS needs only a *generative* model -- a
function that samples what happens next -- and spends its compute on the states the race actually
visits. It is the standard tool when the model is too large to tabulate, which is the direction any
richer simulator of this race goes in.

Run on a model DP can solve, MCTS has a ground truth to be measured against, which is the point:
the experiment reports how much of the exact optimum a given search budget recovers, so the cost of
giving up exactness is a number rather than an assumption.

The search is UCT (UCB1 applied to trees) with:

* **closed-loop nodes** keyed by the full state, so a safety car on lap 20 and a green lap 20 are
  different nodes -- the flag process is sampled, not averaged, and the tree learns the reaction;
* **transpositions**: two action sequences arriving at the same state share statistics;
* **a sensible default policy** for rollouts -- run each set to its stint limit, take the stop a
  neutralisation offers when the set is past half life, and satisfy the two-compound rule -- because
  uniform random rollouts in a 50-lap race mostly measure how bad random pit stops are.

Costs are race seconds and are minimised, so the exploration term is subtracted.

The one departure from textbook UCT is a variance reduction that the structure of this race makes
exact: see ``_neutral`` in :class:`MCTSPlanner`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from apex.agents.model import RaceModel
from apex.sim.strategy import CarView, PitCall, TrackPhase

__all__ = ["MCTSPlanner", "MCTSStrategy"]

_PENALTY_S = 1_000.0
"""Cost of finishing without two compounds, or of running a set past its stint limit. Large next to
any real difference between strategies, finite so the search can still rank two bad branches."""

State = tuple[int, TrackPhase, int, int, int, bool]
"""``(lap, phase, phase_remaining, compound_index, laps_on_tyre, two_compounds_done)``."""


@dataclass
class _Node:
    visits: int = 0
    action_visits: dict[int, int] = field(default_factory=dict)
    action_cost: dict[int, float] = field(default_factory=dict)


class MCTSPlanner:
    """UCT search from any state of one car's race.

    Args:
        model: The decision model. Usually stochastic; with no flags the search is planning against
            a deterministic model and should match the DP plan once it has enough budget.
        simulations: Rollouts per decision.
        exploration: UCB exploration weight, in units of ``scale_s``.
        scale_s: Typical spread of cost-to-go between actions, which puts the exploration term in
            the same units as the costs it is trading against.
        seed: For the search's own sampling. The race's randomness is separate and untouched.
    """

    def __init__(
        self,
        model: RaceModel,
        *,
        simulations: int = 300,
        exploration: float = 1.0,
        scale_s: float = 20.0,
        seed: int = 0,
    ) -> None:
        self.model = model
        self.simulations = simulations
        self.exploration = exploration
        self.scale_s = scale_s
        self.rng = np.random.default_rng(seed)
        compounds = model.compounds
        self._caps = [model.support.max_laps.get(c, model.total_laps) for c in compounds]
        longest = max(self._caps)
        # Green-lap times tabulated once: the search spends nearly all of its time here.
        self._green = [
            [
                [model.lap_time(lap, c, age, TrackPhase.GREEN) for age in range(longest + 1)]
                for c in compounds
            ]
            for lap in range(model.total_laps + 1)
        ]
        # Search scores a neutralised lap at a green lap's typical cost rather than its true cost.
        # The flag process does not depend on the pit wall's actions, so this shifts every policy's
        # total by the same random amount and leaves the ranking of actions unchanged -- but it
        # removes most of the rollout variance, which is dominated by how many laps the race spent
        # behind a safety car. Without it, UCT compares two pit laps through ~150 s of noise that
        # neither caused, and locks onto whichever got the luckier first rollout.
        self._neutral = {f.phase: model.reference_lap_s + model.pace_s for f in model.flags}
        self._softest = int(np.argmin([model.tyre_delta[c][1] for c in compounds]))

    # ------------------------------------------------------------------ the generative model

    def _actions(self, state: State) -> list[int]:
        lap, _, _, c, laps, _ = state
        if laps + 1 > self._caps[c]:
            return []
        actions = [0]
        if self.model.may_pit(lap, laps):
            actions += [1 + j for j in range(len(self.model.compounds))]
        return actions

    def _step(self, state: State, action: int) -> tuple[float, State]:
        lap, phase, remaining, c, laps, two = state
        cost = self._green[lap][c][laps] if phase is TrackPhase.GREEN else self._neutral[phase]
        if action:
            cost += self.model.pit_loss(phase)
            j = action - 1
            c, laps, two = j, 0, two or j != state[3]
        else:
            laps += 1
        transitions = self.model.flag_transitions(lap, phase, remaining)
        if len(transitions) == 1:
            _, phase, remaining = transitions[0]
        else:
            draw, acc = float(self.rng.random()), 0.0
            for probability, next_phase, next_remaining in transitions:
                acc += probability
                if draw < acc:
                    phase, remaining = next_phase, next_remaining
                    break
            else:
                _, phase, remaining = transitions[-1]
        return cost, (lap + 1, phase, remaining, c, laps, two)

    def _violation(self, state: State) -> float:
        """Cost of a set that cannot legally run another lap: the penalty, plus the laps left.

        Charging the penalty alone ends the race early in the search's accounting, and with twenty
        laps to go the laps not run are worth more than the penalty -- the first version of this
        search learned to overrun a stint on purpose because it made the rest of the race free.
        """
        laps_left = self.model.total_laps - state[0] + 1
        return _PENALTY_S + laps_left * (self.model.reference_lap_s + self.model.pace_s)

    def _terminal_cost(self, state: State) -> float:
        two = state[5]
        return 0.0 if two or not self.model.require_two_compounds else _PENALTY_S

    def _fit_for(self, current: int, two: bool, laps_left: int) -> int:
        """The tyre a sensible pit wall fits with ``laps_left`` to go.

        The fastest compound that can reach the flag without another stop, if any can, and one that
        satisfies the two-compound rule if it is still open. Without the reach condition the default
        policy fits softs with thirty laps left and pays for an extra stop it never needed.
        """
        order = sorted(
            range(len(self._caps)), key=lambda j: self.model.tyre_delta[self.model.compounds[j]][1]
        )
        allowed = [j for j in order if two or j != current] or order
        reaching = [j for j in allowed if self._caps[j] >= laps_left]
        return (reaching or allowed)[0]

    def _default_action(self, state: State) -> int:
        lap, phase, _, c, laps, two = state
        actions = self._actions(state)
        if not actions:
            return -1
        pits = len(actions) > 1
        total = self.model.total_laps
        if not pits:
            return 0
        laps_left = total - lap
        if not two and self.model.require_two_compounds and lap >= total - 1:
            return 1 + self._fit_for(c, two, laps_left)
        # Stop now if staying out would leave a set that cannot run the next lap.
        if lap < total and laps + 2 > self._caps[c]:
            return 1 + self._fit_for(c, two, laps_left)
        # Take the discounted stop a neutralisation offers once the set is past half life, unless
        # the current set reaches the flag and the regulation is already satisfied.
        reaches = laps + laps_left + 1 <= self._caps[c]
        if phase is not TrackPhase.GREEN and laps * 2 >= self._caps[c] and not (reaches and two):
            return 1 + self._fit_for(c, two, laps_left)
        return 0

    def _rollout(self, state: State) -> float:
        total = 0.0
        while state[0] <= self.model.total_laps:
            action = self._default_action(state)
            if action < 0:
                return total + self._violation(state)
            cost, state = self._step(state, action)
            total += cost
        return total + self._terminal_cost(state)

    # ------------------------------------------------------------------ search

    def search(self, root: State) -> tuple[int, dict[int, tuple[int, float]]]:
        """Run the budget from ``root``. Returns the chosen action and per-action (visits, mean)."""
        tree: dict[State, _Node] = {}
        for _ in range(self.simulations):
            self._simulate(root, tree)
        node = tree.get(root)
        if node is None or not node.action_visits:
            return 0, {}
        stats = {a: (n, node.action_cost[a] / n) for a, n in node.action_visits.items() if n > 0}
        # The most visited action is the robust choice; ties go to the lower mean cost.
        best = max(stats, key=lambda a: (stats[a][0], -stats[a][1]))
        return best, stats

    def _simulate(self, state: State, tree: dict[State, _Node]) -> float:
        path: list[tuple[_Node, int, float]] = []
        while state[0] <= self.model.total_laps:
            actions = self._actions(state)
            if not actions:
                return self._backup(path, self._violation(state))
            node = tree.setdefault(state, _Node())
            untried = [a for a in actions if a not in node.action_visits]
            if untried:
                action = untried[int(self.rng.integers(len(untried)))]
                cost, nxt = self._step(state, action)
                path.append((node, action, cost))
                return self._backup(path, self._rollout(nxt))
            log_n = math.log(max(node.visits, 1))
            action = min(
                actions,
                key=lambda a: (
                    node.action_cost[a] / node.action_visits[a]
                    - self.exploration * self.scale_s * math.sqrt(log_n / node.action_visits[a])
                ),
            )
            cost, state = self._step(state, action)
            path.append((node, action, cost))
        return self._backup(path, self._terminal_cost(state))

    @staticmethod
    def _backup(path: list[tuple[_Node, int, float]], tail: float) -> float:
        total = tail
        for node, action, cost in reversed(path):
            total += cost
            node.visits += 1
            node.action_visits[action] = node.action_visits.get(action, 0) + 1
            node.action_cost[action] = node.action_cost.get(action, 0.0) + total
        return total

    def decide(  # noqa: PLR0917 -- the shared Decide signature
        self, lap: int, phase: TrackPhase, remaining: int, compound: str, laps: int, two: bool
    ) -> PitCall | None:
        state: State = (lap, phase, remaining, self.model.compounds.index(compound), laps, two)
        if not self.model.may_pit(lap, laps):
            return None
        action, _ = self.search(state)
        return None if action == 0 else PitCall(compound=self.model.compounds[action - 1])


@dataclass
class MCTSStrategy:
    """An :class:`MCTSPlanner` behind the strategy interface.

    Unlike the table-driven strategies this one searches on every lap, so it is meant to drive one
    car, not a field.
    """

    planner: MCTSPlanner

    def reset(self) -> None:
        """Each decision builds a fresh tree, so there is nothing to carry between races."""

    def decide(self, view: CarView) -> PitCall | None:
        # A planner built on the deterministic model has no state for a safety car, and plans the
        # lap as green -- which is precisely the blindness the deterministic world assumes.
        flags = {f.phase: f.duration_laps for f in self.planner.model.flags}
        phase, remaining = view.phase, view.phase_laps_remaining
        if phase not in flags:
            phase, remaining = TrackPhase.GREEN, 0
        else:
            remaining = min(remaining, max(flags[phase], 1) - 1)
        return self.planner.decide(
            view.lap,
            phase,
            remaining,
            view.compound,
            view.tyre_age,
            view.has_run_two_compounds,
        )
