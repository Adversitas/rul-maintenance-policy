"""Decision rules: when is an engine taken out of service?

An alert raised at cycle ``t`` grounds the engine ``lead`` cycles later. The failure is avoided
only if that happens before the end of life, i.e. ``t <= life - lead``.
A trajectory is the array of predicted RUL at cycles 1..life of one engine.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil, inf

import numpy as np


@dataclass(frozen=True)
class Outcome:
    """What happened to a fleet under one rule."""

    failures: int
    engines: int
    flown: float
    life: float

    @property
    def missed(self) -> float:
        return self.failures / self.engines

    @property
    def life_used(self) -> float:
        return self.flown / self.life

    def cost_rate(self, ratio: float) -> float:
        """Cost per 1,000 cycles flown; a planned removal costs 1, a failure ``ratio``."""
        planned = self.engines - self.failures
        return 1000 * (planned + ratio * self.failures) / self.flown


def _outcome(removal: np.ndarray, lives: np.ndarray) -> Outcome:
    failed = removal > lives
    return Outcome(
        int(failed.sum()), len(lives), float(np.minimum(removal, lives).sum()), float(lives.sum())
    )


def by_threshold(trajectories: list[np.ndarray], threshold: float, lead: int) -> Outcome:
    """Alert at the first cycle whose predicted RUL is at or below ``threshold``."""
    removal = []
    for pred in trajectories:
        hit = np.flatnonzero(pred <= threshold)
        removal.append(hit[0] + 1 + lead if len(hit) else inf)
    return _outcome(np.array(removal, float), np.array([len(p) for p in trajectories], float))


def by_age(lives: np.ndarray, age: float) -> Outcome:
    """Planned removal at a fixed age, whatever the sensors say."""
    return _outcome(np.full(len(lives), float(age)), np.asarray(lives, float))


def critical_thresholds(trajectories: list[np.ndarray], lead: int) -> np.ndarray:
    """Smallest threshold that would have alerted in time, for each engine."""
    return np.array([p[: len(p) - lead].min() if len(p) > lead else inf for p in trajectories])


def engine_conformal(trajectories: list[np.ndarray], lead: int, alpha: float) -> float:
    """Threshold that misses at most a share ``alpha`` of new engines, on average.

    Split-conformal argument on whole engines: if calibration and future engines are
    exchangeable, the k-th smallest critical threshold with k = ceil((n + 1)(1 - alpha))
    covers a new engine with probability at least 1 - alpha.
    """
    critical = np.sort(critical_thresholds(trajectories, lead))
    k = ceil((len(critical) + 1) * (1 - alpha) - 1e-9)
    return float(critical[k - 1]) if k <= len(critical) else inf


def row_conformal(
    trajectories: list[np.ndarray], lead: int, alpha: float, cap: float
) -> tuple[float, float]:
    """The usual shortcut: conformal margin over all cycles pooled together.

    Returns the threshold (lead + margin) and the margin. Cycles of one engine are not
    exchangeable, so this carries no guarantee for the engine-level miss rate.
    """
    scores = np.concatenate(
        [p - np.minimum(np.arange(len(p) - 1, -1, -1), cap) for p in trajectories]
    )
    k = min(ceil((len(scores) + 1) * (1 - alpha)), len(scores))
    margin = float(np.sort(scores)[k - 1])
    return lead + margin, margin


def tune_threshold(trajectories: list[np.ndarray], lead: int, ratio: float) -> float:
    """Threshold with the lowest cost rate on the calibration engines."""
    grid = np.unique(np.concatenate([critical_thresholds(trajectories, lead), [float(lead)]]))
    grid = grid[np.isfinite(grid)]
    costs = [by_threshold(trajectories, t, lead).cost_rate(ratio) for t in grid]
    return float(grid[int(np.argmin(costs))])


def tune_age(lives: np.ndarray, ratio: float) -> float:
    """Fixed removal age with the lowest cost rate on the calibration engines."""
    grid = np.unique(lives)
    return float(grid[int(np.argmin([by_age(lives, a).cost_rate(ratio) for a in grid]))])
