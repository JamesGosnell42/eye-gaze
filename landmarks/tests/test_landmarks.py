"""Unit tests with synthetic points (no MediaPipe needed)."""

import math

import numpy as np
import pytest

from landmarks.landmarks import (EYE_WIDTH_RATIO_MIN, JUMP_THRESHOLD_FRAC, KEYPOINT_INDICES,
                                 NOSE_OFFSET_MAX_FRAC, check_validity, draw_points,
                                 eye_width_ratio, key_points, nose_offset, select_face,
                                 tilt_angle)

IMAGE_SIZE = (640, 480)

# A level face, subject facing the camera (subject's right eye on the image left).
LEVEL = {
    "right_eye_outer": (260.0, 200.0),
    "right_iris": (280.0, 200.0),
    "right_eye_inner": (300.0, 200.0),
    "left_eye_inner": (340.0, 200.0),
    "left_iris": (360.0, 200.0),
    "left_eye_outer": (380.0, 200.0),
    "nose_tip": (320.0, 250.0),
}


def rotate(points, deg, center=(320.0, 220.0)):
    """Rotate points by +deg in image coordinates (clockwise on screen, since y is down)."""
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    out = {}
    for name, (x, y) in points.items():
        dx, dy = x - center[0], y - center[1]
        out[name] = (center[0] + c * dx - s * dy, center[1] + s * dx + c * dy)
    return out


def test_tilt_level_is_zero():
    assert tilt_angle(LEVEL) == pytest.approx(0.0, abs=1e-9)


def test_tilt_rotated_20():
    assert tilt_angle(rotate(LEVEL, 20)) == pytest.approx(20.0, abs=1e-9)


def test_tilt_rotated_minus_20():
    assert tilt_angle(rotate(LEVEL, -20)) == pytest.approx(-20.0, abs=1e-9)


def test_valid_level_face():
    assert check_validity(LEVEL, None, IMAGE_SIZE) == (True, "ok")
    assert check_validity(rotate(LEVEL, 20), LEVEL | {}, IMAGE_SIZE)[0] is False  # big move
    assert check_validity(rotate(LEVEL, 20), None, IMAGE_SIZE) == (True, "ok")


def test_no_face():
    assert check_validity(None, None, IMAGE_SIZE) == (False, "no_face")


@pytest.mark.parametrize("bad", [None, (float("nan"), 200.0), (None, 200.0)])
def test_missing_point(bad):
    pts = dict(LEVEL, nose_tip=bad)
    assert check_validity(pts, None, IMAGE_SIZE) == (False, "missing:nose_tip")


def test_missing_key():
    pts = dict(LEVEL)
    del pts["left_iris"]
    assert check_validity(pts, None, IMAGE_SIZE) == (False, "missing:left_iris")


@pytest.mark.parametrize("pt", [(-1.0, 200.0), (640.0, 200.0), (320.0, 480.5), (320.0, -0.1)])
def test_out_of_image(pt):
    pts = dict(LEVEL, nose_tip=pt)
    assert check_validity(pts, None, IMAGE_SIZE) == (False, "out_of_image:nose_tip")


def test_iris_outside_corners():
    pts = dict(LEVEL, left_iris=(390.0, 200.0))      # beyond the outer corner
    assert check_validity(pts, None, IMAGE_SIZE) == (False, "iris_outside_corners:left")
    pts = dict(LEVEL, right_iris=(280.0, 225.0))     # far below the corner line
    assert check_validity(pts, None, IMAGE_SIZE) == (False, "iris_outside_corners:right")


def test_large_jump_flagged_small_jump_ok():
    eye_dist = math.dist(LEVEL["right_iris"], LEVEL["left_iris"])   # 80 px
    small = {n: (x + 0.9 * JUMP_THRESHOLD_FRAC * eye_dist, y) for n, (x, y) in LEVEL.items()}
    big = dict(LEVEL, nose_tip=(LEVEL["nose_tip"][0],
                                LEVEL["nose_tip"][1] + 1.1 * JUMP_THRESHOLD_FRAC * eye_dist))
    assert check_validity(small, LEVEL, IMAGE_SIZE) == (True, "ok")
    assert check_validity(big, LEVEL, IMAGE_SIZE) == (False, "jump:nose_tip")


def test_frontal_face_metrics():
    assert eye_width_ratio(LEVEL) == pytest.approx(1.0)
    assert nose_offset(LEVEL) == pytest.approx(0.0)
    # rotating the whole face in the image plane (roll) must not look like a head turn
    assert eye_width_ratio(rotate(LEVEL, 30)) == pytest.approx(1.0)
    assert nose_offset(rotate(LEVEL, 30)) == pytest.approx(0.0, abs=1e-9)


def _narrow_left_eye(width):
    """LEVEL with the subject's left eye squeezed to `width` px (iris kept centered)."""
    x0 = LEVEL["left_eye_inner"][0]
    return dict(LEVEL, left_eye_outer=(x0 + width, 200.0), left_iris=(x0 + width / 2, 200.0))


def test_head_turned_eye_width():
    ok = _narrow_left_eye(40 * (EYE_WIDTH_RATIO_MIN + 0.05))
    bad = _narrow_left_eye(40 * (EYE_WIDTH_RATIO_MIN - 0.05))
    assert check_validity(ok, None, IMAGE_SIZE) == (True, "ok")
    assert check_validity(bad, None, IMAGE_SIZE) == (False, "head_turned:eye_width")


def test_head_turned_nose():
    eye_center_dist = 80.0                                   # (280,200) -> (360,200)
    shift = lambda frac: dict(LEVEL, nose_tip=(320.0 + frac * eye_center_dist, 250.0))
    assert nose_offset(shift(0.2)) == pytest.approx(0.2)     # toward the subject's left eye
    assert nose_offset(shift(-0.2)) == pytest.approx(-0.2)
    assert check_validity(shift(NOSE_OFFSET_MAX_FRAC - 0.05), None, IMAGE_SIZE) == (True, "ok")
    for frac in (NOSE_OFFSET_MAX_FRAC + 0.05, -(NOSE_OFFSET_MAX_FRAC + 0.05)):
        assert check_validity(shift(frac), None, IMAGE_SIZE) == (False, "head_turned:nose")


def _fake_face(offset_x):
    lm = np.zeros((478, 2))
    lm[:, 0] = np.linspace(0, 100, 478) + offset_x
    lm[:, 1] = np.linspace(0, 100, 478) + 190
    return lm


def test_select_face_center_and_overlap():
    left, middle = _fake_face(20), _fake_face(270)
    assert select_face([left, middle], None, IMAGE_SIZE) is middle
    assert select_face([left, middle], _fake_face(30), IMAGE_SIZE) is left
    assert select_face([left, middle], (600, 0, 630, 10), IMAGE_SIZE) is middle  # no overlap
    assert select_face([], None, IMAGE_SIZE) is None


def test_key_points_indices_and_draw():
    lm = _fake_face(0)
    kp = key_points(lm)
    for name, i in KEYPOINT_INDICES.items():
        assert kp[name] == tuple(lm[i])
    img = np.zeros((480, 640, 3), np.uint8)
    out = draw_points(img, LEVEL | {"face_box": (250, 180, 390, 270)}, True)
    assert out.shape == img.shape and out.any() and not img.any()


def _eye_image(cover=None):
    """Gray 640x480 image: skin (150), bright sclera bands at both eyes (220) and a dark
    iris disk (40) at each LEVEL iris. cover="left" paints that eye uniform skin."""
    import cv2
    img = np.full((480, 640), 150, np.uint8)
    for side, (x0, x1) in (("right", (260, 300)), ("left", (340, 380))):
        cv2.ellipse(img, ((x0 + x1) // 2, 200), (20, 8), 0, 0, 360, 220, -1)
        cv2.circle(img, (int(LEVEL[f"{side}_iris"][0]), 200), 7, 40, -1)
        if cover == side:
            img[180:221, x0 - 5:x1 + 5] = 150
    return img


def test_eye_contrast_open_vs_covered():
    from landmarks.landmarks import EYE_CONTRAST_MAX, eye_contrast
    open_c = eye_contrast(_eye_image(), LEVEL["left_iris"], LEVEL["left_eye_inner"],
                          LEVEL["left_eye_outer"])
    covered = eye_contrast(_eye_image("left"), LEVEL["left_iris"], LEVEL["left_eye_inner"],
                           LEVEL["left_eye_outer"])
    assert open_c < 0.5 < EYE_CONTRAST_MAX < covered
    tiny = eye_contrast(_eye_image(), (100, 100), (95, 100), (105, 100))   # 10 px eye
    assert tiny is None


def test_eye_covered_reason_only_with_image():
    assert check_validity(LEVEL, None, IMAGE_SIZE, _eye_image()) == (True, "ok")
    assert check_validity(LEVEL, None, IMAGE_SIZE, _eye_image("left")) == \
        (False, "eye_covered:left")
    assert check_validity(LEVEL, None, IMAGE_SIZE, _eye_image("right")) == \
        (False, "eye_covered:right")
    assert check_validity(LEVEL, None, IMAGE_SIZE) == (True, "ok")       # no image: skipped
