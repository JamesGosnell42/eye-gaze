"""Nose length in pixels for the distance estimate in main.py (Yoga's part).

Contract used by main.py:
    nose_length_pixels = noselength.get_nose_length(frame)
    frame  : BGR uint8 image straight from cv2.VideoCapture (not mirrored)
    return : float, nose length in pixels; float('nan') when there is no face or the
             measurement is invalid. NaN keeps main.py from crashing: the look position
             becomes NaN, its on-screen check is False and no circle is drawn.

Nose length = 3D distance between MediaPipe landmark 168 (top of the nose bridge,
between the eyes) and landmark 1 (nose tip). MediaPipe gives x, y normalized by image
width / height and z "scaled like x", so in pixels a point is (x*W, y*H, z*W). Using
z as well makes the length change much less when the head turns or tilts than the flat
2D distance does.

Extra: measure_face(frame) also returns the iris diameter in pixels (a second
distance cue; the human iris is ~1.17 cm wide). get_nose_length stays a single float.
"""

import atexit
import math

import cv2
import numpy as np

from landmarks.landmarks import make_detector, select_face

NOSE_BRIDGE_TOP = 168
NOSE_TIP = 1
RIGHT_IRIS_RING = (469, 470, 471, 472)  # subject's right eye; pairs (469,471), (470,472)
LEFT_IRIS_RING = (474, 475, 476, 477)   # subject's left eye;  pairs (474,476), (475,477)

_detector = None


@atexit.register
def close_detector():
    """Close the face model before Python shuts down (otherwise MediaPipe prints an
    error at exit). Safe to call more than once."""
    global _detector
    if _detector is not None:
        try:
            _detector.close()
        except Exception:
            pass
        _detector = None


def landmarks_3d(frame, previous=None):
    """Return a (478, 3) array (x*W, y*H, z*W) for one face, or None if no face is found.

    Which face: the one overlapping `previous` (the face returned for the last frame)
    the most, so the same person is followed when several are in view (e.g. a parent
    next to a child); otherwise the face closest to the image center."""
    import mediapipe as mp

    global _detector
    if _detector is None:
        _detector = make_detector()
    h, w = frame.shape[:2]
    rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    result = _detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    faces = [np.array([[p.x * w, p.y * h, p.z * w] for p in face], dtype=np.float64)
             for face in result.face_landmarks]
    prev_box = None
    if previous is not None:
        prev_box = tuple(float(v) for v in (previous[:, 0].min(), previous[:, 1].min(),
                                            previous[:, 0].max(), previous[:, 1].max()))
    return select_face(faces, prev_box, (w, h))


def nose_length_3d(pts):
    """3D distance from the nose-bridge top (168) to the nose tip (1), in pixels.
    Returns NaN if pts is None or the value is not a positive finite number."""
    if pts is None:
        return float("nan")
    length = math.dist(pts[NOSE_BRIDGE_TOP], pts[NOSE_TIP])
    return length if math.isfinite(length) and length > 0 else float("nan")


def iris_width(pts):
    """Mean iris diameter of both eyes in image pixels (2D), or NaN."""
    if pts is None or len(pts) < 478:
        return float("nan")
    diameters = []
    for a, b, c, d in (RIGHT_IRIS_RING, LEFT_IRIS_RING):
        diameters.append(math.dist(pts[a][:2], pts[c][:2]))
        diameters.append(math.dist(pts[b][:2], pts[d][:2]))
    width = sum(diameters) / len(diameters)
    return width if math.isfinite(width) and width > 0 else float("nan")


def measure_face(frame):
    """Return {"nose_length_px": float, "iris_width_px": float}; NaN when invalid."""
    pts = landmarks_3d(frame)
    return {"nose_length_px": nose_length_3d(pts), "iris_width_px": iris_width(pts)}


def get_nose_length(frame):
    """Nose length in pixels for main.py; NaN if there is no face."""
    return nose_length_3d(landmarks_3d(frame))
