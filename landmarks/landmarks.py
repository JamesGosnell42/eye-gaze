"""Face key-point detection for the Point-of-Gaze pipeline.

Conventions (used everywhere in this package):
- "left" / "right" are from the SUBJECT's point of view. In an un-mirrored camera
  frame the subject's right eye appears on the LEFT side of the image.
  Do not flip webcam frames before calling these functions.
- Coordinates are pixels, origin at the top-left, x to the right, y down.
- A point is a tuple (x, y) of floats; a missing point is None.
- A box is a tuple (x0, y0, x1, y1).

MediaPipe indices (FaceLandmarker, 478 points; checked against
mediapipe.tasks.python.vision.FaceLandmarksConnections, where LEFT = subject's left):
    nose tip            1
    right iris center   468   (ring 469-472)
    left iris center    473   (ring 474-477)
    right eye corners   33 (outer), 133 (inner)
    left eye corners    362 (inner), 263 (outer)
"""

import math
import os

import cv2
import numpy as np

# ---------------------------------------------------------------- constants

MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                          "models", "face_landmarker.task")
MAX_FACES = 4  # detect several faces so select_face has a real choice

KEYPOINT_INDICES = {
    "right_iris": 468,
    "left_iris": 473,
    "nose_tip": 1,
    "right_eye_outer": 33,
    "right_eye_inner": 133,
    "left_eye_inner": 362,
    "left_eye_outer": 263,
}
KEYPOINT_NAMES = list(KEYPOINT_INDICES)

# check_validity: a point may move at most this fraction of the inter-iris distance
# between consecutive frames.
JUMP_THRESHOLD_FRAC = 0.25
# check_validity: the iris must lie between its two eye corners. Along the corner-to-
# corner axis it may overshoot each corner by this fraction of the eye width ...
IRIS_AXIS_MARGIN_FRAC = 0.0
# ... and it may sit at most this fraction of the eye width above/below that axis.
IRIS_PERP_MAX_FRAC = 0.5
# check_validity, head turned away (yaw) or one eye covered:
# the narrower eye (corner-to-corner) must be at least this fraction of the wider one.
# On the MPIIFaceGaze annotations (near-frontal) 99.9 % of images are >= 0.71, so 0.6
# rejects almost nothing there; geometrically it trips at roughly 20-25 deg of yaw.
EYE_WIDTH_RATIO_MIN = 0.6
# ... and the nose tip, projected onto the eye line, may be at most this fraction of the
# eye-center distance away from the midpoint of the inner corners. The nose sticks out,
# so it shifts sideways quickly when the head turns (~0.3 at about 30 deg of yaw).
# Not calibrated on data (MPIIFaceGaze has no nose annotation); tune from live tests.
NOSE_OFFSET_MAX_FRAC = 0.3
# check_validity with a gray image, eye covered / closed: see eye_contrast().
IRIS_DISK_FRAC = 0.15          # iris disk radius / eye width (iris diameter ~ 40 % of it)
EYE_BAND_HALF_FRAC = 0.3       # eye band half-height / eye width
EYE_CONTRAST_MIN_WIDTH = 12    # px; smaller eyes are not checked (too few pixels)
# An eye is flagged when eye_contrast > this. Measured on 3000 MPIIFaceGaze eyes (iris
# assumed at the corner midpoint, so pessimistic): 3.0 % of open eyes exceed 0.9, while
# 96.5 % of eyes covered with a cheek patch (simulated hand) do.
EYE_CONTRAST_MAX = 0.9

COLOR_VALID = (0, 200, 0)      # BGR green
COLOR_INVALID = (0, 0, 255)    # BGR red

# ---------------------------------------------------------------- detection

_detector = None


def make_detector(model_path=MODEL_PATH, max_faces=MAX_FACES):
    """Create a MediaPipe FaceLandmarker (IMAGE mode)."""
    from mediapipe.tasks.python import vision
    from mediapipe.tasks.python.core.base_options import BaseOptions

    options = vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=vision.RunningMode.IMAGE,
        num_faces=max_faces,
    )
    return vision.FaceLandmarker.create_from_options(options)


def detect_landmarks(image_bgr, detector=None):
    """Return a list with one (478, 2) float array of pixel coordinates per face found.

    An empty list means no face. Pass your own `detector` (from make_detector) to
    control its lifetime; otherwise a module-level one is created on first use.
    """
    import mediapipe as mp

    global _detector
    if detector is None:
        if _detector is None:
            _detector = make_detector()
        detector = _detector

    h, w = image_bgr.shape[:2]
    rgb = np.ascontiguousarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
    result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    faces = []
    for face in result.face_landmarks:
        faces.append(np.array([[p.x * w, p.y * h] for p in face], dtype=np.float64))
    return faces


# ---------------------------------------------------------------- face selection

def face_box(landmarks):
    """Bounding box (x0, y0, x1, y1) of a landmark array."""
    pts = np.asarray(landmarks, dtype=np.float64)
    return (float(pts[:, 0].min()), float(pts[:, 1].min()),
            float(pts[:, 0].max()), float(pts[:, 1].max()))


def box_iou(a, b):
    """Intersection over union of two boxes."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def select_face(faces, previous_face, image_size):
    """Pick the face to follow.

    Rule:
    1. If a face was tracked in the previous frame (`previous_face` is its box or its
       landmark array), return the face whose box has the highest IoU with it,
       provided that IoU is > 0.
    2. Otherwise (no previous face, or no face overlaps it), return the face whose box
       center is closest to the image center.
    `image_size` is (width, height). Returns None when `faces` is empty.
    """
    if not faces:
        return None
    boxes = [face_box(f) for f in faces]

    if previous_face is not None:
        prev_box = previous_face
        if not (isinstance(previous_face, tuple) and len(previous_face) == 4):
            prev_box = face_box(previous_face)
        ious = [box_iou(b, prev_box) for b in boxes]
        best = int(np.argmax(ious))
        if ious[best] > 0:
            return faces[best]

    cx, cy = image_size[0] / 2.0, image_size[1] / 2.0
    dists = [math.hypot((b[0] + b[2]) / 2 - cx, (b[1] + b[3]) / 2 - cy) for b in boxes]
    return faces[int(np.argmin(dists))]


# ---------------------------------------------------------------- key points

def key_points(landmarks):
    """Return a dict of key points (see KEYPOINT_INDICES) plus "face_box"."""
    pts = np.asarray(landmarks, dtype=np.float64)
    out = {name: (float(pts[i, 0]), float(pts[i, 1]))
           for name, i in KEYPOINT_INDICES.items()}
    out["face_box"] = face_box(pts)
    return out


def tilt_angle(points):
    """Head tilt (roll) in degrees from the right-iris -> left-iris line.

    Sign convention (image coordinates, y down): 0 = eyes level; POSITIVE when the
    subject's left eye is LOWER in the image than the right eye, i.e. the face appears
    rotated clockwise on screen. Range (-180, 180]. Returns None if an iris is missing.
    """
    r, l = points.get("right_iris"), points.get("left_iris")
    if r is None or l is None:
        return None
    return math.degrees(math.atan2(l[1] - r[1], l[0] - r[0]))


def _missing(p):
    return p is None or any(v is None or not math.isfinite(v) for v in p)


def _iris_between_corners(iris, outer, inner):
    axis = np.subtract(inner, outer)
    width = float(np.hypot(*axis))
    if width == 0:
        return False
    rel = np.subtract(iris, outer)
    t = float(np.dot(rel, axis)) / width ** 2          # 0 at outer, 1 at inner
    perp = abs(float(axis[0] * rel[1] - axis[1] * rel[0])) / width
    m = IRIS_AXIS_MARGIN_FRAC
    return -m <= t <= 1 + m and perp <= IRIS_PERP_MAX_FRAC * width


def eye_width_ratio(points):
    """Narrower eye width / wider eye width (corner to corner). 1 = both eyes equally
    wide (frontal face); it drops when the head turns or one eye is covered."""
    wr = math.dist(points["right_eye_outer"], points["right_eye_inner"])
    wl = math.dist(points["left_eye_inner"], points["left_eye_outer"])
    return min(wr, wl) / max(wr, wl) if max(wr, wl) > 0 else 0.0


def nose_offset(points):
    """Signed sideways position of the nose tip, in eye-center distances.

    The nose tip is projected onto the line from the right-eye center to the left-eye
    center (eye center = midpoint of its two corners) and measured from the midpoint of
    the two inner corners. 0 = frontal; positive = toward the subject's left eye.
    """
    rc = np.add(points["right_eye_outer"], points["right_eye_inner"]) / 2
    lc = np.add(points["left_eye_inner"], points["left_eye_outer"]) / 2
    axis = lc - rc
    dist = float(np.hypot(*axis))
    if dist == 0:
        return float("inf")
    mid = np.add(points["right_eye_inner"], points["left_eye_inner"]) / 2
    return float(np.dot(np.subtract(points["nose_tip"], mid), axis)) / dist ** 2


def eye_contrast(gray, iris, corner_a, corner_b):
    """Mean brightness of the iris disk / mean brightness of the rest of the eye band.

    An open, visible eye has a dark iris inside brighter sclera and eyelid skin, so the
    value is well below 1. A hand (or a closed eyelid) over the eye is roughly uniform
    skin, so it is close to 1. The band runs corner to corner, +-EYE_BAND_HALF_FRAC x eye
    width across; the disk has radius IRIS_DISK_FRAC x eye width. Returns None when the
    eye is too small (< EYE_CONTRAST_MIN_WIDTH px) or the regions fall outside the image.
    """
    a = np.asarray(corner_a, dtype=np.float64)
    axis = np.asarray(corner_b, dtype=np.float64) - a
    width = float(np.hypot(*axis))
    if width < EYE_CONTRAST_MIN_WIDTH:
        return None
    half = EYE_BAND_HALF_FRAC * width
    r = IRIS_DISK_FRAC * width
    pts = np.array([a, a + axis, iris])
    x0 = int(max(0, np.floor(pts[:, 0].min() - half)))
    x1 = int(min(gray.shape[1], np.ceil(pts[:, 0].max() + half) + 1))
    y0 = int(max(0, np.floor(pts[:, 1].min() - half)))
    y1 = int(min(gray.shape[0], np.ceil(pts[:, 1].max() + half) + 1))
    if x1 <= x0 or y1 <= y0:
        return None
    ys, xs = np.mgrid[y0:y1, x0:x1]
    rx, ry = xs - a[0], ys - a[1]
    t = (rx * axis[0] + ry * axis[1]) / width ** 2
    perp = np.abs(rx * axis[1] - ry * axis[0]) / width
    d_iris = np.hypot(xs - iris[0], ys - iris[1])
    disk = d_iris <= r
    band = (t >= 0) & (t <= 1) & (perp <= half) & (d_iris > 1.3 * r)
    if disk.sum() < 4 or band.sum() < 8:
        return None
    patch = gray[y0:y1, x0:x1].astype(np.float64)
    ring = patch[band].mean()
    return float(patch[disk].mean() / ring) if ring > 0 else None


def check_validity(points, previous_points, image_size=None, gray=None):
    """Return (valid, reason). reason is "ok" when valid.

    Checks, in order (the first failure is reported):
      no_face                  `points` is None
      missing:<name>           a key point is None or NaN
      out_of_image:<name>      a key point is outside [0, w) x [0, h)  (needs image_size)
      iris_outside_corners:<side>
      head_turned:eye_width    eye_width_ratio < EYE_WIDTH_RATIO_MIN
      head_turned:nose         |nose_offset| > NOSE_OFFSET_MAX_FRAC
      eye_covered:<side>       eye_contrast > EYE_CONTRAST_MAX (hand over the eye, or
                               eye closed); only when the grayscale frame `gray` is given
      jump:<name>            a key point moved more than
                               JUMP_THRESHOLD_FRAC * inter-iris distance since
                               `previous_points` (skipped if previous_points is None)
    `image_size` is (width, height).
    """
    if points is None:
        return False, "no_face"
    for name in KEYPOINT_NAMES:
        if _missing(points.get(name)):
            return False, f"missing:{name}"
    if image_size is not None:
        w, h = image_size
        for name in KEYPOINT_NAMES:
            x, y = points[name]
            if not (0 <= x < w and 0 <= y < h):
                return False, f"out_of_image:{name}"
    for side in ("right", "left"):
        if not _iris_between_corners(points[f"{side}_iris"], points[f"{side}_eye_outer"],
                                     points[f"{side}_eye_inner"]):
            return False, f"iris_outside_corners:{side}"
    if eye_width_ratio(points) < EYE_WIDTH_RATIO_MIN:
        return False, "head_turned:eye_width"
    if abs(nose_offset(points)) > NOSE_OFFSET_MAX_FRAC:
        return False, "head_turned:nose"
    if gray is not None:
        for side, a, b in (("right", "right_eye_outer", "right_eye_inner"),
                           ("left", "left_eye_inner", "left_eye_outer")):
            c = eye_contrast(gray, points[f"{side}_iris"], points[a], points[b])
            if c is not None and c > EYE_CONTRAST_MAX:
                return False, f"eye_covered:{side}"
    if previous_points is not None and not any(
            _missing(previous_points.get(n)) for n in KEYPOINT_NAMES):
        eye_dist = math.dist(points["right_iris"], points["left_iris"])
        limit = JUMP_THRESHOLD_FRAC * eye_dist
        for name in KEYPOINT_NAMES:
            if math.dist(points[name], previous_points[name]) > limit:
                return False, f"jump:{name}"
    return True, "ok"


# ---------------------------------------------------------------- drawing

def draw_points(image_bgr, points, valid, reason=None):
    """Return a copy of the image with key points, the eye-eye-nose triangle and the
    face box drawn; green for valid frames, red for invalid ones."""
    out = image_bgr.copy()
    color = COLOR_VALID if valid else COLOR_INVALID
    label = "valid" if valid else f"invalid: {reason or ''}"
    if points is not None and not any(_missing(points.get(n)) for n in KEYPOINT_NAMES):
        eye_dist = max(math.dist(points["right_iris"], points["left_iris"]), 1.0)
        r = max(1, int(round(eye_dist / 40)))
        th = max(1, int(round(eye_dist / 80)))
        p = {n: (int(round(points[n][0])), int(round(points[n][1]))) for n in KEYPOINT_NAMES}
        tri = np.array([p["right_iris"], p["left_iris"], p["nose_tip"]], np.int32)
        cv2.polylines(out, [tri], True, color, th, cv2.LINE_AA)
        for n in ("right_eye_outer", "right_eye_inner", "left_eye_inner", "left_eye_outer"):
            cv2.circle(out, p[n], r, (255, 200, 0), -1, cv2.LINE_AA)   # corners: cyan-blue
        for n in ("right_iris", "left_iris", "nose_tip"):
            cv2.circle(out, p[n], r + 1, color, -1, cv2.LINE_AA)
        if points.get("face_box") is not None:
            x0, y0, x1, y1 = (int(round(v)) for v in points["face_box"])
            cv2.rectangle(out, (x0, y0), (x1, y1), color, th)
    scale = max(0.4, out.shape[1] / 1600)
    cv2.putText(out, label, (10, int(30 * scale)), cv2.FONT_HERSHEY_SIMPLEX, scale, color,
                max(1, int(2 * scale)), cv2.LINE_AA)
    return out
