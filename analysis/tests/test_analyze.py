"""End-to-end check of analyze() on a simulated target-task session with known answers:
gaze follows the targets 200 ms late, with noise and a distortion the calibration must undo."""

import math

import numpy as np
import pytest

from analysis import analyze_video as av
from analysis import target_task as tt
from pog import zone_maps

FPS = 30.0
SCREEN_CM = (35.5, 19.5)
SCREEN_PX = (1920, 1080)
LAG_S = 0.2


@pytest.fixture(scope="module")
def simulated():
    page, labels, zones = zone_maps.load_zone_map("pog/pages/doc2.png", "pog/pages/doc2zoning.png")
    layout = tt.page_layout(page.shape, SCREEN_PX)
    sched = tt.build_schedule(len(zones), seed=3)
    session = {"screen_cm": list(SCREEN_CM), "screen_px": list(SCREEN_PX),
               "page_layout_px": list(layout)}
    n = int(sched[-1]["end"] * FPS)
    t = np.arange(n) / FPS
    stim, tx, ty, prev = [], np.full(n, np.nan), np.full(n, np.nan), None
    for i in range(n):
        k = next(j for j, s in enumerate(sched) if s["start"] <= t[i] < s["end"])
        s = sched[k]
        target = s["target"]
        if s["phase"] == "reading":
            target = tt.zone_center_frac(zones[s["zone"] - 1], layout, SCREEN_PX, labels)
        if target is not None:
            tx[i], ty[i] = target[0] * SCREEN_CM[0], target[1] * SCREEN_CM[1]
        dis = s.get("distractor")
        stim.append({"t": str(t[i]), "phase": s["phase"],
                     "target_x_cm": "" if target is None else str(tx[i]),
                     "target_y_cm": "" if target is None else str(ty[i]),
                     "zone": str(s["zone"] or ""), "onset": "1" if k != prev else "0",
                     "distractor_x_cm": "" if dis is None else str(dis[0] * SCREEN_CM[0]),
                     "distractor_y_cm": "" if dis is None else str(dis[1] * SCREEN_CM[1]),
                     "cue": s.get("cue", "")})
        prev = k
    rng = np.random.default_rng(0)
    lag = int(LAG_S * FPS)
    gx = np.concatenate([np.full(lag, SCREEN_CM[0] / 2), tx[:-lag]])
    gy = np.concatenate([np.full(lag, SCREEN_CM[1] / 2), ty[:-lag]])
    gx = np.where(np.isfinite(gx), gx, SCREEN_CM[0] / 2)          # intro: looking at center
    gy = np.where(np.isfinite(gy), gy, SCREEN_CM[1] / 2)
    rows = []
    closed = np.zeros(n, bool)
    for s in np.arange(5.0, t[-1] - 1, 6.0):          # a 100 ms blink every 6 s
        closed[int(s * FPS):int(s * FPS) + 3] = True
    for i in range(n):
        nx, ny = gx[i] + rng.normal(0, 0.4), gy[i] + rng.normal(0, 0.4)
        rows.append({"t": t[i], "face": True, "valid": not closed[i],
                     "reason": "blink" if closed[i] else "ok", "eyes_closed": bool(closed[i]),
                     "source": "detect",
                     "dist_nose_cm": 60.0, "dist_iris_cm": 58.0, "dist_pupil_cm": 61.0,
                     "a_x": 0.7 * nx + 5, "a_y": 1.4 * ny - 25,       # distorted tracker A
                     "b_x": nx + 3, "b_y": 0.5 * ny,                  # distorted tracker B
                     "c_h": 0.45 + 0.004 * nx, "c_v": 0.003 * ny - 0.05,   # iris ratios
                     "marks": None})
    session["choice_box_cm"] = [tt.CHOICE_BOX[0] * SCREEN_CM[0], tt.CHOICE_BOX[1] * SCREEN_CM[1]]
    config = {"screen length": str(SCREEN_CM[0]), "screen height": str(SCREEN_CM[1]),
              "focal length": "1000"}
    return av.analyze(rows, config, session, stim, av.page_aois(session, labels, zones))


def test_calibration_recovers_accuracy(simulated):
    for k in ("A", "B", "C"):
        acc = simulated["trackers"][k]["filters"]["median"]["accuracy"]
        assert acc["accuracy_median_deg"] < 0.8
        assert simulated["trackers"][k]["calibration"].startswith("9-point")


def test_preferential_looking_recovered(simulated):
    pref = simulated["trackers"]["A"]["filters"]["raw"]["pref"]
    assert pref["n_trials"] == tt.CHOICE_TRIALS
    assert pref["mean_prop_target"] > 0.95
    assert pref["rt_ms_median"] == pytest.approx(LAG_S * 1000, abs=1000 / FPS + 1)


def test_blinks_and_look_aways(simulated):
    assert simulated["blinks"]["count"] >= 10
    assert simulated["blinks"]["mean_ms"] == pytest.approx(100, abs=1)
    assert simulated["trackers"]["A"]["filters"]["median"]["look_aways"]["count"] == 0


def test_lag_and_latency_recovered(simulated):
    fm = simulated["trackers"]["A"]["filters"]["raw"]
    assert fm["lag_s"] == pytest.approx(LAG_S, abs=1 / FPS + 1e-9)
    assert fm["latency_median_ms"] == pytest.approx(LAG_S * 1000, abs=1000 / FPS + 1)
    assert fm["latency_detected"] >= 9


def test_fixation_durations_and_dwell_recovered(simulated):
    fm = simulated["trackers"]["A"]["filters"]["median"]
    assert fm["fixation_duration_error_ms"] < 80
    assert fm["dwell_mae_s"] < 0.25
    assert set(fm["page_dwell"]) == set(simulated["true_dwell"])


def test_smoothing_adds_lag(simulated):
    f = simulated["trackers"]["A"]["filters"]
    assert f["dead_zone"]["lag_s"] > f["raw"]["lag_s"]


def test_report_and_json(simulated, tmp_path):
    from analysis import report
    report.write_report(str(tmp_path / "r.html"), dict(simulated, participant="SIM",
                        source="sessions/SIM/video.mp4", video_fps=FPS, frame_size=[1280, 720],
                        generated="test"), None, None)
    text = (tmp_path / "r.html").read_text(encoding="utf-8")
    assert "Gaze-shift latency" in text and "Benchmark" in text
    js = av.to_json(simulated)
    assert "_arrays" not in js and math.isfinite(js["trackers"]["A"]["filters"]["median"]["lag_s"])
