from pathlib import Path

import numpy as np
import pytest

from rulpolicy import experiment as X
from rulpolicy import report as R

ROOT = Path(__file__).parents[1]


def test_split_keeps_engines_apart():
    parts = X.split_engines(249, 3)
    assert sorted(np.concatenate(parts).tolist()) == list(range(1, 250))
    assert [len(p) for p in parts] == [124, 75, 50]
    assert not np.array_equal(parts[0], X.split_engines(249, 4)[0])


def test_encode_clips_and_rounds():
    assert X.encode(np.array([-3.0, 10.004, 500.0])).tolist() == [0, 1000, 12500]


def test_models_learn_a_simple_signal():
    pytest.importorskip("sklearn")
    rng = np.random.default_rng(0)
    x = rng.normal(size=(600, 4))
    for name in X.MODELS:
        pred = X.make_model(name, 0).fit(x, 50 + 10 * x[:, 0]).predict(x)
        assert np.abs(pred - 50 - 10 * x[:, 0]).mean() < 2


def test_stored_predictions_cover_whole_engines():
    with np.load(ROOT / "results" / "predictions.npz") as store:
        cal, test = R.load_split(store, "FD001", 0, "boosting")
        assert (len(cal), len(test)) == (30, 20)
        assert min(len(t) for t in cal + test) >= 128  # shortest FD001 life


def test_splice_replaces_only_the_results():
    text = f"a\n{R.START}\nold\n{R.END}\nb"
    assert R.splice(text, "new\n") == f"a\n{R.START}\nnew\n{R.END}\nb"
