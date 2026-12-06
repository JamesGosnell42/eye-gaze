"""LK tracking mode on a real clip: most frames are tracked, landmarks stay close to
full MediaPipe detection."""

import os

import numpy as np
import pytest

import eyeposition as ep
from analysis import analyze_video as av

VIDEO = "testvideos/directiontest.mp4"


@pytest.mark.skipif(not os.path.exists(VIDEO), reason="test video not present")
def test_lk_mode_tracks_and_stays_close():
    cfg = ep.config_read("config.txt")
    det, _, _ = av.track_video(VIDEO, cfg, 5.0, None, progress=False, detect_every=1)
    lk, _, _ = av.track_video(VIDEO, cfg, 5.0, None, progress=False, detect_every=10)
    sources = [r["source"] for r in lk]
    assert sources.count("track") > 0.8 * len(lk)
    assert all(r["source"] == "detect" for r in det)
    d = [np.hypot(a["marks"][4][0] - b["marks"][4][0], a["marks"][4][1] - b["marks"][4][1])
         for a, b in zip(det, lk) if a["marks"] and b["marks"]]
    assert np.median(d) < 2.0              # iris center, px
