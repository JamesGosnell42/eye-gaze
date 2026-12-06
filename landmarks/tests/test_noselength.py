"""Tests for noselength.py (run from the repo root: python -m pytest landmarks/tests -q)."""

import math
import os

import numpy as np
import pytest

import noselength as nl

# Nose-bridge top (168) and nose tip (1) from MediaPipe's canonical face model (cm,
# origin near the head center, +y up, +z toward the camera), scaled to pixels.
SCALE = 20.0
BRIDGE = np.array([0.0, 3.271027, 5.236015]) * SCALE
TIP = np.array([0.0, -1.126865, 7.475604]) * SCALE


def face(bridge=BRIDGE, tip=TIP):
    pts = np.zeros((478, 3))
    pts[nl.NOSE_BRIDGE_TOP] = bridge
    pts[nl.NOSE_TIP] = tip
    return pts


def rot_yaw(deg):
    a = math.radians(deg)
    return np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])


def rot_pitch(deg):
    a = math.radians(deg)
    return np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])


def rot_roll(deg):
    a = math.radians(deg)
    return np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])


def length_2d(pts):
    return math.dist(pts[nl.NOSE_BRIDGE_TOP][:2], pts[nl.NOSE_TIP][:2])


# (a) known length
def test_known_nose_length():
    pts = face(bridge=np.array([100.0, 50.0, -10.0]), tip=np.array([103.0, 54.0, -22.0]))
    assert nl.nose_length_3d(pts) == pytest.approx(13.0)   # sqrt(3^2 + 4^2 + 12^2)


# (b) head turn / tilt: 3D length changes much less than the flat 2D length
@pytest.mark.parametrize("rot", [rot_yaw(25), rot_yaw(-30), rot_pitch(20), rot_pitch(-25),
                                 rot_yaw(25) @ rot_pitch(20), rot_roll(30) @ rot_yaw(25)])
def test_rotation_changes_3d_much_less_than_2d(rot):
    pts = face()
    turned = face(bridge=rot @ BRIDGE, tip=rot @ TIP)
    change_3d = abs(nl.nose_length_3d(turned) - nl.nose_length_3d(pts))
    change_2d = abs(length_2d(turned) - length_2d(pts))
    # The 2D length really does change (pure yaw only ~2 %: the nose line is near vertical;
    # pitch changes it far more).
    assert change_2d > 0.015 * length_2d(pts)
    assert change_3d < 0.1 * change_2d


# (c) no face -> NaN (the agreed invalid value)
def test_no_face_returns_nan():
    assert math.isnan(nl.nose_length_3d(None))
    assert math.isnan(nl.iris_width(None))


def test_zero_length_is_invalid():
    assert math.isnan(nl.nose_length_3d(face(bridge=TIP, tip=TIP)))


def test_iris_width():
    pts = np.zeros((478, 3))
    for (a, b, c, d), cx in ((nl.RIGHT_IRIS_RING, 100.0), (nl.LEFT_IRIS_RING, 160.0)):
        pts[a], pts[c] = (cx + 6, 50, 0), (cx - 6, 50, 0)   # 12 px across
        pts[b], pts[d] = (cx, 44, 0), (cx, 56, 0)           # 12 px top to bottom
    assert nl.iris_width(pts) == pytest.approx(12.0)


def test_nan_does_not_crash_main_math():
    """main.py passes the value to eyeposition.calculate_look_position; NaN must give a
    NaN look position (no circle drawn) instead of an exception."""
    ep = pytest.importorskip("eyeposition")
    config = ep.config_read("config.txt")
    x, y = ep.calculate_look_position(config, 5.0, float("nan"), (0.0, 0.0), (320, 240),
                                      (640, 480))
    assert math.isnan(x) and math.isnan(y)


@pytest.mark.skipif(not os.path.exists(nl.make_detector.__defaults__[0]),
                    reason="models/face_landmarker.task not downloaded")
def test_blank_frame_returns_nan():
    frame = np.zeros((480, 640, 3), np.uint8)
    assert math.isnan(nl.get_nose_length(frame))
    m = nl.measure_face(frame)
    assert math.isnan(m["nose_length_px"]) and math.isnan(m["iris_width_px"])
