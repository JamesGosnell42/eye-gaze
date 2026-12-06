"""Live mode: streaming metrics match the offline ones, calibration recovers a known
mapping, and a short run on a video saves a session analyze_video can read."""

import math
import os

import numpy as np
import pytest

from analysis import live
from analysis import psychometrics as pm

FPS = 30.0
VIDEO = "testvideos/directiontest.mp4"


def stream(stats, segments, closed=None, face=None, noise=0.15, seed=0):
    rng = np.random.default_rng(seed)
    t, xs, ys = [], [], []
    for x, y, secs in segments:
        for _ in range(int(round(secs * FPS))):
            t.append(len(t) / FPS)
            xs.append(x + rng.normal(0, noise))
            ys.append(y + rng.normal(0, noise))
    for i in range(len(t)):
        c = bool(closed[i]) if closed is not None else False
        f = bool(face[i]) if face is not None else True
        stats.update(t[i], f, c, None if c else (xs[i], ys[i]), 60.0)
    return np.array(t), np.array(xs), np.array(ys)


def test_live_fixations_match_offline():
    stats = live.LiveStats(30, 18)
    t, x, y = stream(stats, [(5, 5, 0.5), (25, 5, 1.0), (25, 15, 0.3), (5, 15, 0.6)])
    stats._close_window()
    offline = pm.detect_fixations(t, x, y, np.ones(len(t), bool), np.full(len(t), 60.0))
    assert len(stats.fixations) == len(offline)
    assert [round(f[1], 2) for f in stats.fixations] == \
        pytest.approx([f["duration"] for f in offline], abs=0.04)


def test_live_blinks_and_look_aways():
    n = int(4 * FPS)
    closed = np.zeros(n, bool)
    closed[30:34] = True                      # 133 ms blink
    closed[80:84] = True
    face = np.ones(n, bool)
    face[100:112] = False                     # 400 ms without a face
    stats = live.LiveStats(30, 18)
    stream(stats, [(15, 9, 4.0)], closed=closed, face=face)
    s = stats.summary()
    assert s["blinks"] == 2 and s["look_aways"] == 1
    off = live.LiveStats(30, 18)
    stream(off, [(15, 9, 1.0), (-8, 9, 0.5), (15, 9, 1.0)])   # gaze off the left edge
    assert off.summary()["look_aways"] == 1


def test_calibration_recovers_mapping():
    cal = live.Calibration()
    rng = np.random.default_rng(0)
    for fy in (2.0, 9.0, 16.0):
        for fx in (3.0, 15.0, 27.0):
            for _ in range(10):
                nx, ny = fx + rng.normal(0, 0.1), fy + rng.normal(0, 0.1)
                cal.add({"valid": True, "a_x": 0.7 * nx + 5, "a_y": 1.4 * ny - 25,
                         "b_x": nx + 3, "b_y": 0.5 * ny,
                         "c_h": 0.45 + 0.004 * nx, "c_v": 0.003 * ny - 0.05}, fx, fy)
    assert set(cal.fit()) == {"A", "B", "C"}
    g = cal.apply({"valid": True, "a_x": 0.7 * 20 + 5, "a_y": 1.4 * 6 - 25, "b_x": 23,
                   "b_y": 3.0, "c_h": 0.45 + 0.08, "c_v": 0.018 - 0.05})
    for k in "ABC":
        assert math.hypot(g[k][0] - 20, g[k][1] - 6) < 0.3
    assert cal.apply({"valid": False, "a_x": 1, "a_y": 1, "b_x": 1, "b_y": 1,
                      "c_h": 1, "c_v": 1}) == {}


@pytest.mark.skipif(not os.path.exists(VIDEO), reason="test video not present")
def test_short_run_saves_a_session(tmp_path):
    from analysis import analyze_video as av
    folder, summary, acc = live.run(VIDEO, "T", 5.0, screen_px=(1920, 1080),
                                    out_root=str(tmp_path), show=False, max_live_s=2.0,
                                    intro_s=0.5, cal_s=0.9, check_s=0.7)
    assert set(acc) == {"A", "B", "C"}
    session, stim = av.load_session(folder)
    assert session["mode"] == "live"
    phases = {s["phase"] for s in stim}
    assert {"calibration", "fixation", "free"} <= phases
    assert os.path.getsize(os.path.join(folder, "video.mp4")) > 0


def test_both_views_render_at_any_screen_size():
    size, screen_cm = (1536, 864), (35.5, 19.5)
    pages = [live.Page(p, size, screen_cm) for p in live.DEFAULT_PAGES]
    view = live.View(size, screen_cm, pages)
    frame = np.full((720, 1280, 3), 128, np.uint8)
    row = {"marks": [(600.0, 300.0)] * 7, "valid": True, "reason": "ok", "dist_nose_cm": 50.0}
    for page_i in range(len(pages)):
        for zones in (False, True):
            s = {"page": page_i, "lead": "B", "stats": live.LiveStats(*screen_cm),
                 "show_all": True, "gaze": {"A": (10.0, 8.0), "B": (12.0, 9.0)},
                 "zone": pages[page_i].zones[0]["zone"], "zones": zones, "frame": frame.copy(),
                 "row": row, "fps": 30.0, "panel": True, "participant": "T", "t": 1.0,
                 "detection": "test", "recording": True, "accuracy": {"B": 2.0}}
            assert view.page_frame(s).shape == (864, 1536, 3)
            assert view.camera_frame(s).shape == (864, 1536, 3)
