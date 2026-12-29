"""Causal features: at cycle t, only cycles 1..t of the same engine are used."""

from __future__ import annotations

import numpy as np

REGIME_ALTITUDES = np.array([0.0, 10.0, 20.0, 25.0, 35.0, 42.0])
WINDOW = 30
SHORT = 5
BASELINE = 20


def regimes(rows: np.ndarray) -> np.ndarray:
    """Operating condition of each row, from the altitude setting (six known levels)."""
    return np.abs(rows[:, 2:3] - REGIME_ALTITUDES).argmin(axis=1)


class RegimeScaler:
    """Standardise each sensor inside its operating condition, using training engines only."""

    def fit(self, rows: np.ndarray) -> RegimeScaler:
        sensors, regime = rows[:, 5:], regimes(rows)
        self.mean = np.tile(sensors.mean(0), (len(REGIME_ALTITUDES), 1))
        self.std = np.tile(sensors.std(0), (len(REGIME_ALTITUDES), 1))
        for r in np.unique(regime):
            self.mean[r] = sensors[regime == r].mean(0)
            self.std[r] = sensors[regime == r].std(0)
        used = np.unique(regime)
        self.keep = (self.std[used] > 1e-6).all(axis=0)
        return self

    def transform(self, rows: np.ndarray) -> np.ndarray:
        regime = regimes(rows)
        scaled = (rows[:, 5:] - self.mean[regime]) / np.maximum(self.std[regime], 1e-6)
        return scaled[:, self.keep]


def _trailing_mean(x: np.ndarray, width: int) -> np.ndarray:
    total = np.vstack([np.zeros(x.shape[1]), np.cumsum(x, axis=0)])
    end = np.arange(1, len(x) + 1)
    start = np.maximum(end - width, 0)
    return (total[end] - total[start]) / (end - start)[:, None]


def engine_features(sensors: np.ndarray, cycles: np.ndarray) -> np.ndarray:
    """Level, trend and drift from the engine's own early life."""
    short, long = _trailing_mean(sensors, SHORT), _trailing_mean(sensors, WINDOW)
    early = _trailing_mean(sensors, len(sensors))
    if len(sensors) > BASELINE:
        early[BASELINE:] = early[BASELINE - 1]
    return np.column_stack([cycles, short, long, short - long, long - early])


def build(rows: np.ndarray, scaler: RegimeScaler) -> np.ndarray:
    sensors = scaler.transform(rows)
    out = [
        engine_features(sensors[rows[:, 0] == e], rows[rows[:, 0] == e, 1])
        for e in np.unique(rows[:, 0])
    ]
    return np.vstack(out)


def remaining_life(rows: np.ndarray) -> np.ndarray:
    """Cycles left before the last recorded cycle (run-to-failure files only)."""
    out = np.empty(len(rows))
    for e in np.unique(rows[:, 0]):
        mask = rows[:, 0] == e
        out[mask] = rows[mask, 1].max() - rows[mask, 1]
    return out
