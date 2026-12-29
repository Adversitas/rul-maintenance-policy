import numpy as np

from rulpolicy import features as F


def fake_rows(lives=(40, 60), seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for e, life in enumerate(lives, start=1):
        alt = rng.choice(F.REGIME_ALTITUDES, life) + rng.normal(0, 0.003, life)
        sensors = rng.normal(alt[:, None] * 10, 1, (life, 21))
        sensors[:, 0] = 5.0
        out.append(np.column_stack([np.full(life, e), np.arange(1, life + 1), alt,
                                    np.zeros((life, 2)), sensors]))  # fmt: skip
    return np.vstack(out)


def test_regimes_from_altitude():
    rows = np.zeros((3, 26))
    rows[:, 2] = [0.002, 24.998, 42.004]
    assert F.regimes(rows).tolist() == [0, 3, 5]


def test_scaler_removes_the_operating_condition_and_constant_sensors():
    rows = fake_rows((400, 500))
    z = F.RegimeScaler().fit(rows).transform(rows)
    assert z.shape[1] == 20
    for r in range(6):
        assert np.allclose(z[F.regimes(rows) == r].mean(0), 0, atol=1e-9)


def test_features_are_causal():
    rows = fake_rows()
    scaler = F.RegimeScaler().fit(rows)
    full = F.build(rows, scaler)
    changed = rows.copy()
    changed[30:40, 5:] += 50  # the end of engine 1
    after = F.build(changed, scaler)
    assert np.array_equal(full[:30], after[:30])
    assert not np.allclose(full[30:40], after[30:40])
    assert np.array_equal(full[40:], after[40:])


def test_trailing_mean():
    x = np.arange(6, dtype=float)[:, None]
    assert F._trailing_mean(x, 3).ravel().tolist() == [0, 0.5, 1, 2, 3, 4]


def test_remaining_life():
    rows = fake_rows((3, 2))
    assert F.remaining_life(rows).tolist() == [2, 1, 0, 1, 0]
