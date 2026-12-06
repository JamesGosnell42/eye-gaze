"""Psychometrics on synthetic gaze traces with known answers.
Run from the repo root: python -m pytest analysis/tests -q"""

import math

import numpy as np
import pytest

from analysis import psychometrics as pm

FPS = 30.0
DIST = 60.0          # cm; 1 deg ~ 1.05 cm on the screen


def trace(segments, noise_cm=0.0, seed=0):
    """segments: list of (x_cm, y_cm, seconds). Returns t, x, y, valid, dist."""
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    for x, y, secs in segments:
        n = int(round(secs * FPS))
        xs += [x] * n
        ys += [y] * n
    t = np.arange(len(xs)) / FPS
    x = np.array(xs, float) + rng.normal(0, noise_cm, len(xs))
    y = np.array(ys, float) + rng.normal(0, noise_cm, len(ys))
    return t, x, y, np.ones(len(t), bool), np.full(len(t), DIST)


def test_fixation_durations_recovered():
    t, x, y, v, d = trace([(5, 5, 0.5), (25, 5, 1.0), (25, 15, 0.3)], noise_cm=0.15)
    fix = pm.detect_fixations(t, x, y, v, d)
    assert [round(f["duration"], 2) for f in fix] == pytest.approx([0.5, 1.0, 0.3], abs=0.04)
    assert fix[1]["x"] == pytest.approx(25, abs=0.2)


def test_short_glance_is_not_a_fixation():
    t, x, y, v, d = trace([(5, 5, 0.5), (25, 5, 0.06), (5, 5, 0.5)])
    fix = pm.detect_fixations(t, x, y, v, d)
    assert len(fix) == 2


def test_blink_gap_is_bridged():
    t, x, y, v, d = trace([(10, 10, 1.0)])
    v[12:14] = False                                   # 67 ms blink
    gx, gy, gv = pm.fill_gaps(t, x, y, v)
    assert gv.all()
    assert len(pm.detect_fixations(t, gx, gy, gv, d)) == 1
    v[5:15] = False                                    # 333 ms: not bridged
    assert not pm.fill_gaps(t, x, y, v)[2].all()


def test_dwell_times_per_aoi():
    aois = pm.grid_aois(30, 18)
    t, x, y, v, d = trace([(5, 3, 0.5), (15, 9, 1.0), (5, 3, 0.4), (25, 15, 0.3)])
    dw = pm.dwell_times(pm.detect_fixations(t, x, y, v, d), aois)
    assert dw["top-left"]["dwell"] == pytest.approx(0.9, abs=0.05)
    assert dw["top-left"]["visits"] == 2
    assert dw["center"]["dwell"] == pytest.approx(1.0, abs=0.05)
    assert dw["center"]["first"] == pytest.approx(0.5, abs=0.04)
    assert dw["bottom-right"]["dwell"] == pytest.approx(0.3, abs=0.05)
    assert math.isnan(dw["top"]["first"])
    samples = pm.dwell_from_samples(t, x, y, v, aois)
    assert samples["center"] == pytest.approx(1.0, abs=0.05)


def test_shift_latency():
    # target jumps at t = 1.0 s; gaze follows 200 ms later
    t, x, y, v, d = trace([(5, 9, 1.2), (25, 9, 1.0)])
    lat = pm.shift_latencies(t, x, y, v, d, onsets=[1.0])
    assert lat[0] == pytest.approx(0.2, abs=1 / FPS + 1e-9)
    assert math.isnan(pm.shift_latencies(t, x, y, v, d, onsets=[2.0])[0])   # no shift


def test_time_shift_finds_lag():
    rng = np.random.default_rng(1)
    t = np.arange(300) / FPS
    ref_x = np.repeat(rng.uniform(0, 30, 10), 30)
    ref_y = np.repeat(rng.uniform(0, 18, 10), 30)
    lag = 6                                           # 200 ms
    x = np.concatenate([np.full(lag, ref_x[0]), ref_x[:-lag]])
    y = np.concatenate([np.full(lag, ref_y[0]), ref_y[:-lag]])
    shift, r = pm.time_shift(t, x, y, ref_x, ref_y, np.ones(300, bool))
    assert shift == pytest.approx(0.2, abs=1e-6)
    assert r > 0.9


def test_affine_calibration_and_accuracy():
    tx, ty = np.meshgrid([3, 15, 27], [2, 9, 16])
    tx, ty = tx.ravel().astype(float), ty.ravel().astype(float)
    ex, ey = 0.8 * tx + 4, 1.3 * ty - 20               # biased, scaled estimates
    m = pm.fit_affine(ex, ey, tx, ty)
    cx, cy = pm.apply_affine(m, ex, ey)
    assert cx == pytest.approx(tx) and cy == pytest.approx(ty)
    acc = pm.accuracy_precision(cx + 1.05, cy, tx, ty, np.full(9, DIST), np.ones(9, bool))
    assert acc["accuracy_mean_deg"] == pytest.approx(1.0, abs=0.01)


def test_filters_reduce_jitter_and_snap():
    t, x, y, v, d = trace([(15, 9, 2.0)], noise_cm=1.0)
    for fx, fy in ((pm.median_filter(x), pm.median_filter(y)),
                   (pm.ema_filter(x), pm.ema_filter(y)),
                   pm.dead_zone_filter(x, y)):
        assert np.nanstd(fx) < np.std(x)
    aois = pm.grid_aois(30, 18)
    sx, sy = pm.snap_to_aoi(np.array([12.0]), np.array([7.0]), aois)
    assert (sx[0], sy[0]) == (15.0, 9.0)


def test_fixation_stats_empty_and_full():
    assert pm.fixation_stats([])["count"] == 0
    t, x, y, v, d = trace([(5, 5, 0.5), (25, 5, 0.5)])
    s = pm.fixation_stats(pm.detect_fixations(t, x, y, v, d))
    assert s["count"] == 2 and s["mean_ms"] == pytest.approx(500, abs=40)


def test_preferential_looking():
    # target box on the right, distractor on the left; word at t = 1.0
    tbox, dbox = (20, 4, 30, 14), (0, 4, 10, 14)
    t, x, y, v, d = trace([(5, 9, 1.4), (25, 9, 2.1)])    # looks at target 400 ms later
    res = pm.preferential_looking(t, x, y, v, [{"onset": 1.0, "target": tbox,
                                                "distractor": dbox}])
    tr = res["trials"][0]
    assert tr["start"] == "D"
    assert tr["rt"] == pytest.approx(0.4, abs=1 / FPS + 1e-9)
    # window 0.3-2.0 s after the word: 0.1 s on the distractor, 1.6 s on the target
    assert tr["prop_target"] == pytest.approx(1.6 / 1.7, abs=0.03)
    assert res["curve_p"][0] == 0.0 and res["curve_p"][10] == 1.0
    on_target = pm.preferential_looking(t, x, y, v, [{"onset": 2.0, "target": tbox,
                                                      "distractor": dbox}])
    assert on_target["trials"][0]["start"] == "T"
    assert math.isnan(on_target["trials"][0]["rt"])


def test_look_aways():
    t, x, y, v, d = trace([(15, 9, 1.0), (-8, 9, 0.5), (15, 9, 1.0), (15, 9, 0.1), (15, 9, 1.0)])
    face = np.ones(len(t), bool)
    face[int(2.5 * FPS):int(2.6 * FPS)] = False          # 100 ms face loss: too short
    res = pm.look_aways(t, x, y, v, face, 30, 18)
    assert res["count"] == 1
    assert res["total_s"] == pytest.approx(0.5, abs=0.04)
    face[int(2.5 * FPS):int(2.6 * FPS)] = True
    face[int(3.0 * FPS):int(3.5 * FPS)] = False          # 500 ms face loss: counts
    assert pm.look_aways(t, x, y, v, face, 30, 18)["count"] == 2


def test_blinks():
    t = np.arange(int(60 * FPS)) / FPS                   # one minute
    closed = np.zeros(len(t), bool)
    for s in range(2, 58, 4):                             # 14 blinks of 4 frames
        closed[int(s * FPS):int(s * FPS) + 4] = True
    closed[int(59 * FPS):int(59 * FPS) + 25] = True       # 0.83 s: a long closure
    res = pm.blinks(t, closed)
    assert res["count"] == 14 and res["long_closures"] == 1
    assert res["rate_per_min"] == pytest.approx(14, abs=0.1)
    assert res["mean_ms"] == pytest.approx(4000 / FPS, abs=1)
