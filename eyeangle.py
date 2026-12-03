"""Eye (gaze) angle estimation for main.py.

    gaze = eyeangle.estimate_gaze(pts)      # pts = noselength.landmarks_3d(frame)
    gaze.angle_x, gaze.angle_y              # degrees, see "Angles" below
    gaze.eye_center                         # (u, v) image pixels, midpoint between the eyes

The original frame-based calls also work, and share one face-model run per frame:
    eyeangle.get_eye_angles(frame) -> (angle_x, angle_y)
    eyeangle.get_eye_center(frame) -> (u, v)
As in noselength.py, values are NaN when there is no face, and the angles are NaN while
both eyes are closed, so a bad frame never crashes main.py.

Angles are relative to the camera: (0, 0) means looking straight into the lens.
    angle_x > 0: looking to the user's right of the lens
    angle_y > 0: looking below the lens
eyeposition.calculate_look_position turns them into a point on the screen.

Method: the iris center is treated as a point on a sphere that turns about the eyeball's
center. That center can't be seen, so it is placed a little behind the middle of the eye
corners, along the head's backward direction (taken from the face mesh). The iris offset
from it, divided by the eye's radius in pixels, gives the sideways and up/down parts of
the gaze direction. The corner-to-corner eye width sets the pixels-per-mm scale. Both
eyes are averaged, and a closed eye (blink) is skipped.

MediaPipe under-reports how far the eyes move, mostly up and down, so EYE_GAIN scales up
the eyes' share of the angle (the gaze minus the head direction). Head movement is left
as measured. The constants are adult averages. calibrate() removes each person's remaining fixed
error (in main.py: press "c" while looking into the camera lens).
"""

import math
from typing import NamedTuple

import cv2
import numpy as np

EYE_WIDTH_MM = 30.0         # corner-to-corner width of the eye opening (adults: about 28-32)
EYE_RADIUS_MM = 10.5        # eyeball's center of rotation to the iris center (about 10-12)
EYE_CENTER_DEPTH_MM = 3.0   # how far that center sits behind the middle of the eye corners
BLINK_RATIO = 0.12          # lid gap / eye width below this counts as a closed eye
MAX_SIN = 0.95              # clamp so landmark noise can't give impossible angles
EYE_GAIN = (1.0, 3.0)       # (sideways, up/down) multiplier on eye movement; tune up/down
                            # until looking at the screen's bottom edge reaches the bottom

# (outer corner, inner corner, upper lid, lower lid, first of 5 iris points: center + ring).
# "Right" is the subject's right eye, on the LEFT of an unmirrored webcam image
# (same naming as noselength.py).
RIGHT_EYE = (33, 133, 159, 145, 468)
LEFT_EYE = (263, 362, 386, 374, 473)
BROW_MIDDLE = 9             # face midline, between the eyebrows
NOSE_BASE = 2               # face midline, where the nose meets the upper lip


class Gaze(NamedTuple):
    angle_x: float          # degrees, calibrated (convention above)
    angle_y: float
    eye_center: tuple       # (u, v) image pixels, midpoint between the two eyes
    raw_angle_x: float      # degrees, before the calibration offset
    raw_angle_y: float
    head_x: float           # where the face points, same convention (for display)
    head_y: float
    eyes_used: int          # 2, 1 (other eye closed) or 0 (no face / both eyes closed)
    direction: tuple        # raw gaze unit vector in landmark space (x right, y down, z away)


NAN = math.nan
NO_FACE = Gaze(NAN, NAN, (NAN, NAN), NAN, NAN, NAN, NAN, 0, (NAN, NAN, NAN))

_offset = [0.0, 0.0]        # calibration: degrees added to the raw angles


def estimate_gaze(pts):
    """Gaze for one face. pts: (478, 3) array from noselength.landmarks_3d, or None."""
    if pts is None or len(pts) < 478:
        return NO_FACE
    pts = np.asarray(pts, dtype=np.float64)
    backward = head_axes(pts)[2]
    corners = pts[[RIGHT_EYE[0], RIGHT_EYE[1], LEFT_EYE[0], LEFT_EYE[1]], :2]
    eye_center = tuple(float(c) for c in corners.mean(axis=0))
    head_x, head_y = _to_angles(-backward)

    eyes = [d for d in (_eye_direction(pts, RIGHT_EYE, backward),
                        _eye_direction(pts, LEFT_EYE, backward)) if d is not None]
    direction = _unit(np.mean(eyes, axis=0)) if eyes else np.full(3, NAN)
    if not np.all(np.isfinite(direction)):
        return Gaze(NAN, NAN, eye_center, NAN, NAN, head_x, head_y, 0, (NAN, NAN, NAN))
    raw_x, raw_y = _to_angles(direction)
    raw_x = head_x + EYE_GAIN[0] * (raw_x - head_x)     # stretch the eyes' part only
    raw_y = head_y + EYE_GAIN[1] * (raw_y - head_y)
    return Gaze(raw_x + _offset[0], raw_y + _offset[1], eye_center, raw_x, raw_y,
                head_x, head_y, len(eyes), tuple(float(c) for c in direction))


def head_axes(pts):
    """Head directions as unit vectors in landmark space (x right, y down, z away from the
    camera): x from the subject's right eye to their left eye, y down the face, and
    z = x cross y, which points into the head (the face looks along -z)."""
    right = (pts[RIGHT_EYE[0]] + pts[RIGHT_EYE[1]]) / 2
    left = (pts[LEFT_EYE[0]] + pts[LEFT_EYE[1]]) / 2
    x = _unit(left - right)
    down = pts[NOSE_BASE] - pts[BROW_MIDDLE]
    y = _unit(down - np.dot(down, x) * x)
    return x, y, np.cross(x, y)


def _eye_direction(pts, eye, backward):
    """Unit gaze vector of one eye in landmark space, or None if the eye is closed."""
    outer, inner, upper, lower = (pts[i] for i in eye[:4])
    iris = pts[eye[4]:eye[4] + 5].mean(axis=0)      # iris center + its 4 ring points
    width = np.linalg.norm(outer - inner)           # 3D, so it doesn't shrink when the head turns
    if not width > 0 or np.linalg.norm(upper - lower) < BLINK_RATIO * width:
        return None
    px_per_mm = width / EYE_WIDTH_MM
    center = (outer + inner) / 2 + EYE_CENTER_DEPTH_MM * px_per_mm * backward
    xy = (iris[:2] - center[:2]) / (EYE_RADIUS_MM * px_per_mm)
    length = math.hypot(xy[0], xy[1])
    if length > MAX_SIN:
        xy *= MAX_SIN / length
    return np.array([xy[0], xy[1], -math.sqrt(1.0 - xy @ xy)])


def _to_angles(v):
    """Direction in landmark space -> (angle_x, angle_y) in degrees. Image x grows toward
    the user's LEFT, hence the minus sign on x."""
    toward_camera = -v[2]
    return (math.degrees(math.atan2(-v[0], toward_camera)),
            math.degrees(math.atan2(v[1], toward_camera)))


def _unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 0 else np.full(3, NAN)


# ---------- calibration ----------

def calibrate(raw_samples):
    """Set the offset so that raw angles recorded while the user looked straight into the
    camera lens become (0, 0). Uses the median, so a few bad frames don't matter."""
    a = np.asarray(raw_samples, dtype=np.float64).reshape(-1, 2)
    a = a[np.all(np.isfinite(a), axis=1)]
    if not len(a):
        raise ValueError("no valid samples to calibrate from")
    set_calibration(*(-np.median(a, axis=0)))


def set_calibration(offset_x, offset_y):
    _offset[:] = [float(offset_x), float(offset_y)]


def get_calibration():
    return tuple(_offset)


# ---------- frame-based calls (original contract) ----------

_last_frame = None
_last_gaze = NO_FACE


def _gaze_for_frame(frame):
    """estimate_gaze for a whole frame, reused when called again with the same frame."""
    global _last_frame, _last_gaze
    if frame is not _last_frame:
        from noselength import landmarks_3d     # share noselength's face model
        _last_frame, _last_gaze = frame, estimate_gaze(landmarks_3d(frame))
    return _last_gaze


def get_eye_angles(frame):
    gaze = _gaze_for_frame(frame)
    return gaze.angle_x, gaze.angle_y


def get_eye_center(frame):
    return _gaze_for_frame(frame).eye_center


# ---------- debugging ----------

def draw_debug(frame, pts, gaze, length=120):
    """Mark the eye corners and irises and draw the raw gaze direction on an unmirrored frame."""
    if pts is None or len(pts) < 478:
        return
    for eye in (RIGHT_EYE, LEFT_EYE):
        for i in eye[:2]:
            cv2.circle(frame, _pixel(pts[i]), 2, (0, 200, 255), -1)
        cv2.circle(frame, _pixel(pts[eye[4]]), 3, (0, 255, 0), -1)
    if gaze.eyes_used:
        start = np.array(gaze.eye_center)
        end = start + length * np.array(gaze.direction[:2])
        cv2.arrowedLine(frame, _pixel(start), _pixel(end), (0, 255, 0), 2, tipLength=0.2)


def _pixel(p):
    return int(round(p[0])), int(round(p[1]))