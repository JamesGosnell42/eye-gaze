"""Unit tests for the gaze math (no MediaPipe or camera needed)."""

import numpy as np
import pytest

from landmarks.gaze import (Smoother, fit_error, fit_mapping, iris_ratios, load_calibration,
                            predict, save_calibration)
from landmarks.tests.test_landmarks import LEVEL, rotate


def shift_irises(points, dx, dy):
    return dict(points, right_iris=(points["right_iris"][0] + dx, points["right_iris"][1] + dy),
                left_iris=(points["left_iris"][0] + dx, points["left_iris"][1] + dy))


def test_centered_irises():
    assert iris_ratios(LEVEL) == pytest.approx((0.5, 0.0))


def test_iris_moves_change_ratios_in_image_directions():
    h, v = iris_ratios(shift_irises(LEVEL, 10, 0))      # eye width 40 -> +0.25
    assert (h, v) == pytest.approx((0.75, 0.0))
    h, v = iris_ratios(shift_irises(LEVEL, 0, 8))       # 8 px lower -> +0.2
    assert (h, v) == pytest.approx((0.5, 0.2))


def test_ratios_ignore_roll_and_scale():
    moved = shift_irises(LEVEL, 6, -4)
    expected = iris_ratios(moved)
    assert iris_ratios(rotate(moved, 25)) == pytest.approx(expected)
    scaled = {n: (2 * x, 2 * y) for n, (x, y) in moved.items()}
    assert iris_ratios(scaled) == pytest.approx(expected)


def test_missing_points():
    assert iris_ratios(None) is None
    assert iris_ratios(dict(LEVEL, left_iris=None)) is None


def test_fit_recovers_quadratic_mapping():
    rng = np.random.default_rng(0)
    true = rng.normal(size=(6, 2)) * 1000
    hv = np.array([(h, v) for v in (-0.1, 0.0, 0.1) for h in (0.4, 0.5, 0.6)])
    targets = predict(true, hv[:, 0], hv[:, 1])
    coeffs = fit_mapping(hv, targets, order=2)
    assert fit_error(coeffs, hv, targets).max() < 1e-6
    assert predict(coeffs, 0.45, 0.05) == pytest.approx(predict(true, 0.45, 0.05))


def test_linear_fit_is_default_and_robust():
    true = np.array([[-3000.0, 900.0], [8000.0, 0.0], [0.0, 6000.0]])    # x ~ h, y ~ v
    hv = np.array([(h, v) for v in (-0.1, 0.0, 0.1) for h in (0.4, 0.5, 0.6)])
    targets = predict(true, hv[:, 0], hv[:, 1])
    coeffs = fit_mapping(hv, targets)
    assert coeffs.shape == (3, 2)
    assert fit_error(coeffs, hv, targets).max() < 1e-6
    # with noisy calibration samples the linear map extrapolates sanely at the edges,
    # while the 6-term quadratic fits the noise
    rng = np.random.default_rng(3)
    noisy = hv + rng.normal(0, 0.01, hv.shape)
    edge = (0.65, 0.15)
    lin = predict(fit_mapping(noisy, targets, 1), *edge)
    quad = predict(fit_mapping(noisy, targets, 2), *edge)
    truth = predict(true, *edge)
    assert np.hypot(*(lin - truth)) < np.hypot(*(quad - truth))


def test_fit_needs_enough_points():
    with pytest.raises(ValueError):
        fit_mapping([(0.5, 0.0)] * 5, [(0, 0)] * 5, order=2)
    with pytest.raises(ValueError):
        fit_mapping([(0.5, 0.0)] * 2, [(0, 0)] * 2, order=1)


def test_smoother():
    s = Smoother(alpha=0.5)
    assert s.update((10, 0)) == pytest.approx((10, 0))
    assert s.update((20, 0)) == pytest.approx((15, 0))
    s.reset()
    assert s.update((0, 4)) == pytest.approx((0, 4))
    m = Smoother(alpha=1.0, median_n=3)                    # median only
    m.update((0, 0)); m.update((1, 0))
    assert m.update((500, 0)) == pytest.approx((1, 0))     # single spike removed


def test_calibration_roundtrip(tmp_path):
    coeffs = np.arange(12.0).reshape(6, 2)
    path = tmp_path / "c.json"
    save_calibration(path, coeffs, (1920, 1080), [(0.5, 0.0)], [(960, 540)])
    loaded, size = load_calibration(path)
    assert np.array_equal(loaded, coeffs) and size == (1920, 1080)


def test_point_metrics():
    from landmarks.gaze import point_metrics
    samples = [(110, 200), (90, 200), (110, 200), (90, 200)]
    m = point_metrics(samples, (100, 210))
    assert m["accuracy_px"] == pytest.approx(10.0)          # median (100, 200)
    assert m["precision_sd_px"] == pytest.approx(10.0)
    assert m["precision_rms_px"] == pytest.approx(20.0)


def test_px_to_deg():
    from landmarks.gaze import px_to_deg
    # 1.047 cm at 60 cm is 1 degree; at 40 px/cm that is ~41.9 px
    assert px_to_deg(40 * 60 * np.tan(np.radians(1)), 40, 60) == pytest.approx(1.0)


def test_report_summarize():
    from landmarks.gaze_report import summarize
    row = lambda label, t, acc, vf: {"label": label, "time": t, "accuracy_px": acc,
                                     "accuracy_deg": "nan", "accuracy_pct_diag": "1",
                                     "precision_rms_px": "5", "precision_rms_deg": "nan",
                                     "precision_sd_px": "4", "valid_frac": vf}
    s = {x["label"]: x for x in summarize([row("a", "t1", "10", "1.0"), row("a", "t2", "30", "0.8"),
                                           row("b", "t1", "50", "0.5")])}
    assert s["a"]["runs"] == 2 and s["a"]["accuracy_px_mean"] == 20.0
    assert s["a"]["data_loss_pct"] == 10.0 and s["a"]["accuracy_deg_mean"] == ""
    assert s["b"]["accuracy_px_worst"] == 50.0
