"""Train the RUL models on repeated engine-level splits and store their predictions."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import data, features

CAP = 125  # early-life RUL is not observable; the usual piece-wise linear target
SPLITS = 20
SCALE = 100  # predictions are stored, and used, rounded to 0.01 cycle
MODELS = ("ridge", "boosting")


def split_engines(n: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Whole engines only: 50% train, 30% calibration, 20% test."""
    order = np.random.default_rng(seed).permutation(n) + 1
    a, b = round(0.5 * n), round(0.8 * n)
    return np.sort(order[:a]), np.sort(order[a:b]), np.sort(order[b:])


def make_model(name: str, seed: int):
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    if name == "ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=10.0))
    return HistGradientBoostingRegressor(
        max_iter=250, learning_rate=0.05, min_samples_leaf=60, l2_regularization=1.0,
        random_state=seed,
    )  # fmt: skip


def encode(pred: np.ndarray) -> np.ndarray:
    return np.round(np.clip(pred, 0, CAP) * SCALE).astype(np.uint16)


def _run_split(args: tuple[str, str, int]) -> dict[str, np.ndarray]:
    raw, subset, seed = args
    rows = data.load(Path(raw), "train", subset)
    train, cal, test = split_engines(len(np.unique(rows[:, 0])), seed)
    fit = rows[np.isin(rows[:, 0], train)]
    held = rows[np.isin(rows[:, 0], np.concatenate([cal, test]))]
    scaler = features.RegimeScaler().fit(fit)
    x, y = features.build(fit, scaler), np.minimum(features.remaining_life(fit), CAP)
    x_held = features.build(held, scaler)
    out = {f"{subset}/{seed}/{m}": encode(make_model(m, seed).fit(x, y).predict(x_held))
           for m in MODELS}  # fmt: skip
    out[f"{subset}/{seed}/engine"] = held[:, 0].astype(np.uint16)
    out[f"{subset}/{seed}/cal"] = cal.astype(np.uint16)
    return out


def _run_official(args: tuple[str, str]) -> dict[str, np.ndarray]:
    raw, subset = args
    rows, test = data.load(Path(raw), "train", subset), data.load(Path(raw), "test", subset)
    scaler = features.RegimeScaler().fit(rows)
    x, y = features.build(rows, scaler), np.minimum(features.remaining_life(rows), CAP)
    last = np.flatnonzero(np.r_[test[1:, 0] != test[:-1, 0], True])
    x_test = features.build(test, scaler)[last]
    out = {f"official/{subset}/{m}": encode(make_model(m, 0).fit(x, y).predict(x_test))
           for m in MODELS}  # fmt: skip
    out[f"official/{subset}/true"] = data.load_final_rul(Path(raw), subset).astype(np.uint16)
    return out


def run(raw_dir: Path, out: Path, splits: int = SPLITS, workers: int = 4) -> None:
    jobs = [(str(raw_dir), s, seed) for s in data.SUBSETS for seed in range(splits)]
    store: dict[str, np.ndarray] = {}
    with ProcessPoolExecutor(workers) as pool:
        for part in pool.map(_run_official, [(str(raw_dir), s) for s in data.SUBSETS]):
            store.update(part)
        for part in pool.map(_run_split, jobs):
            store.update(part)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **store)
