import numpy as np
import pytest

from rulpolicy import policies as P


def line(life, bias=0.0):
    """A trajectory that predicts the true remaining life plus a constant bias."""
    return np.arange(life - 1, -1, -1, dtype=float) + bias


def test_perfect_predictions_use_all_the_life():
    out = P.by_threshold([line(100), line(250)], threshold=10, lead=10)
    assert out.failures == 0
    assert out.life_used == 1.0


def test_alert_one_cycle_late_is_a_failure():
    assert P.by_threshold([line(100, bias=1)], 10, 10).failures == 1
    assert P.by_threshold([line(100, bias=-1)], 10, 10).failures == 0


def test_no_alert_means_failure_and_full_life():
    out = P.by_threshold([np.full(50, 99.0)], 10, 10)
    assert (out.missed, out.flown) == (1.0, 50.0)


def test_first_alert_counts_even_if_prediction_recovers():
    pred = line(100)
    pred[20] = 0
    assert P.by_threshold([pred], 10, 10).flown == 21 + 10


def test_cost_rate_by_hand():
    out = P.by_age(np.array([100, 200]), 150)
    assert out.failures == 1
    assert out.cost_rate(20) == pytest.approx(1000 * (1 + 20) / 250)


def test_critical_threshold_is_the_tipping_point():
    pred = line(80, bias=3.5)
    c = P.critical_thresholds([pred], 10)[0]
    assert P.by_threshold([pred], c, 10).failures == 0
    assert P.by_threshold([pred], c - 0.01, 10).failures == 1


def test_life_shorter_than_lead_cannot_be_saved():
    assert P.critical_thresholds([line(8)], 10)[0] == np.inf


def test_engine_conformal_rank():
    cal = [line(100, bias=b) for b in range(19)]
    # n = 19, alpha = 5%: k = 19, the largest critical threshold (bias 18 + lead 10)
    assert P.engine_conformal(cal, 10, 0.05) == 28
    assert P.engine_conformal(cal[:18], 10, 0.05) == np.inf
    assert P.engine_conformal(cal, 10, 0.5) == 19


def test_engine_conformal_guarantee_on_simulated_fleets():
    rng = np.random.default_rng(0)
    missed = []
    for _ in range(400):
        fleet = [line(rng.integers(60, 120), rng.gumbel(0, 8)) for _ in range(50)]
        t = P.engine_conformal(fleet[:30], 10, 0.1)
        missed.append(P.by_threshold(fleet[30:], t, 10).missed)
    assert 0.06 < np.mean(missed) <= 0.105


def test_row_conformal_covers_rows():
    fleet = [line(100, b) for b in np.linspace(-5, 5, 20)]
    threshold, margin = P.row_conformal(fleet, 10, 0.1, cap=1000)
    assert threshold == 10 + margin
    assert 3 < margin < 5


def test_tuned_threshold_matches_a_dense_grid():
    rng = np.random.default_rng(1)
    fleet = [line(rng.integers(80, 160), rng.normal(0, 10)) for _ in range(60)]
    grid = np.arange(-30, 60, 0.05)
    for ratio in (1.1, 5, 100):
        best = min(P.by_threshold(fleet, t, 10).cost_rate(ratio) for t in grid)
        tuned = P.by_threshold(fleet, P.tune_threshold(fleet, 10, ratio), 10).cost_rate(ratio)
        assert tuned <= best + 1e-9


def test_costly_failures_never_delay_the_removal():
    rng = np.random.default_rng(1)
    fleet = [line(rng.integers(80, 160), rng.normal(0, 10)) for _ in range(60)]
    assert P.tune_threshold(fleet, 10, 1.1) < P.tune_threshold(fleet, 10, 100)
    lives = np.array([len(t) for t in fleet])
    assert P.tune_age(lives, 100) <= P.tune_age(lives, 2)
