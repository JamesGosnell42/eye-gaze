"""One face detection per frame, every team member's code on top of it.

    state = new_state(detect_every=1)
    row = track_frame(frame, t, config, nose_cm, state)

row (one dict per frame):
    t                      seconds
    face, valid, reason    face found / usable frame / why not ("ok" when valid)
    source                 "detect" (MediaPipe) or "track" (LK optical flow)
    eyes_closed            both eyes closed (eyeangle's lid check), for blink metrics
    nose_px, iris_px, pupil_px              sizes in image pixels
    dist_nose_cm, dist_iris_cm, dist_pupil_cm   camera distance from each cue
    a_x, a_y               tracker A (James: eyeangle + eyeposition), cm from the
                           screen's top-left corner
    b_x, b_y               tracker B (Sebastian: PoG2 chain), same units
    c_h, c_v               tracker C (Yoga: landmarks/gaze.py iris ratios), unitless;
                           mapped to cm by a 9-point calibration in analyze_video
    marks                  a few image points for drawing (eye corners, irises, nose)

Gaze is RAW (no smoothing); smoothing is one of the filters compared in psychometrics.
Values are NaN when there is no face.

Faces: the face overlapping the previous frame's face is followed (same person when
several are in view). Detection: MediaPipe on every frame by default; with
detect_every=N > 1, MediaPipe runs every N frames and the whole mesh is moved by
pyramidal Lucas-Kanade optical flow in between (Yoga's process_video.py settings and
forward-backward drift check), re-detecting early on lost points, drift or an invalid
frame. Depth (z) is kept from the last detection while tracking.
"""

import math

import cv2
import numpy as np

import eyeangle as ea
import eyeposition as ep
import noselength as nl
from landmarks.gaze import iris_ratios
from landmarks.landmarks import check_validity, key_points
from landmarks.process_video import LK_CRITERIA, LK_MAX_FB_ERROR_FRAC, LK_MAX_LEVEL, LK_WIN_SIZE

LK_MIN_GOOD_SHARE = 0.9   # share of mesh points LK must follow, else re-detect
IRIS_CM = 1.17            # adult iris diameter
PUPIL_SPACING_CM = 6.3    # adult interpupillary distance (Sebastian's ruler)
MARK_INDICES = (33, 133, 263, 362, 468, 473, 1)

# Sebastian's PoG2 constants (pog/PoG2.py), unchanged
POG2_IRIS_MM = 11.7
POG2_EYEBALL_MM = 11.0
POG2_NOSE_DEPTH_RATIO = 2.5
POG2_VERT_GAIN = 1.0
POG2_LEVEL_TC = 45.0
POG2_WARMUP_S = 10.0
POG2_WARMUP_TC = 3.0
POG2_INNER_NUDGE = 0.12

NAN = math.nan


def new_state(detect_every=1):
    """Per-session memory: previous face / key points, LK state, PoG2's 'level' tilt."""
    return {"prev_points": None, "prev_face": None, "prev_gray": None, "since_detect": 0,
            "force_detect": True, "detect_every": max(1, int(detect_every)),
            "neutral_pitch": None, "t0": None, "last_t": None, "last_b": None}


def lk_track_mesh(prev_gray, gray, prev_pts):
    """Move all landmarks with pyramidal LK. A point tracks well when LK finds it both ways
    and its forward-backward error is under LK_MAX_FB_ERROR_FRAC x the inter-iris distance;
    None (re-detect) when fewer than LK_MIN_GOOD_SHARE of the points do."""
    p0 = prev_pts[:, :2].astype(np.float32).reshape(-1, 1, 2)
    lk = dict(winSize=LK_WIN_SIZE, maxLevel=LK_MAX_LEVEL, criteria=LK_CRITERIA)
    p1, st1, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, p0, None, **lk)
    if p1 is None:
        return None
    p0b, st2, _ = cv2.calcOpticalFlowPyrLK(gray, prev_gray, p1, None, **lk)
    if p0b is None:
        return None
    fb = np.linalg.norm((p0 - p0b).reshape(-1, 2), axis=1)
    eye_dist = math.dist(prev_pts[468, :2], prev_pts[473, :2])
    good = st1.ravel().astype(bool) & st2.ravel().astype(bool) & \
        (fb <= LK_MAX_FB_ERROR_FRAC * max(eye_dist, 1.0))
    if good.mean() < LK_MIN_GOOD_SHARE:
        return None
    # a few mesh points (face edge, lids) always fail: move them with the face as a whole
    m, _ = cv2.estimateAffinePartial2D(p0[good], p1[good])
    if m is None:
        return None
    a, b = p0.reshape(-1, 2), p1.reshape(-1, 2)
    moved = a @ m[:, :2].T + m[:, 2]
    out = prev_pts.copy()
    out[:, :2] = np.where(good[:, None], b, moved)
    out[:, 2] *= math.hypot(m[0, 0], m[1, 0])        # z is scaled like x
    return out


def find_face(frame, gray, state):
    """Landmarks for this frame (detect or LK track) and which one was used."""
    lk_due = (state["detect_every"] > 1 and not state["force_detect"]
              and state["prev_face"] is not None and state["prev_gray"] is not None
              and state["since_detect"] < state["detect_every"] - 1)
    pts, source = None, "detect"
    if lk_due:
        pts = lk_track_mesh(state["prev_gray"], gray, state["prev_face"])
        source = "track"
    if pts is None:
        pts, source = nl.landmarks_3d(frame, state["prev_face"]), "detect"
        state["since_detect"] = 0
    else:
        state["since_detect"] += 1
    state["prev_gray"], state["prev_face"] = gray, pts
    return pts, source


def track_frame(frame, t, config, nose_cm, state):
    """Find the face once and run every estimate on one BGR frame."""
    h, w = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    pts, source = find_face(frame, gray, state)
    row = {"t": float(t), "face": pts is not None, "valid": False, "reason": "no_face",
           "source": source, "eyes_closed": False,
           "nose_px": NAN, "iris_px": NAN, "pupil_px": NAN,
           "dist_nose_cm": NAN, "dist_iris_cm": NAN, "dist_pupil_cm": NAN,
           "a_x": NAN, "a_y": NAN, "b_x": NAN, "b_y": NAN, "c_h": NAN, "c_v": NAN,
           "marks": None}
    if pts is None:
        state["prev_points"] = None
        state["force_detect"] = True
        return row

    focal = ep.setting(config, "focal length")
    row["marks"] = [(float(pts[i, 0]), float(pts[i, 1])) for i in MARK_INDICES]
    row["nose_px"] = nl.nose_length_3d(pts)
    row["iris_px"] = nl.iris_width(pts)
    row["pupil_px"] = math.dist(pts[468, :2], pts[473, :2])
    row["dist_nose_cm"] = focal * nose_cm / row["nose_px"]
    row["dist_iris_cm"] = focal * IRIS_CM / row["iris_px"]
    row["dist_pupil_cm"] = focal * PUPIL_SPACING_CM / row["pupil_px"]

    # validity: Yoga's landmark checks, then blink (both eyes closed, from eyeangle)
    points = key_points(pts[:, :2])
    valid, reason = check_validity(points, state["prev_points"], (w, h), gray)
    state["prev_points"] = points
    gaze = ea.estimate_gaze(pts)
    row["eyes_closed"] = gaze.eyes_used == 0
    if valid and row["eyes_closed"]:
        valid, reason = False, "blink"
    row["valid"], row["reason"] = valid, reason
    state["force_detect"] = not valid          # re-detect after any bad frame

    # tracker A: James's eye angles + screen projection, before any calibration offset
    if gaze.eyes_used:
        row["a_x"], row["a_y"] = ep.calculate_look_position(
            config, nose_cm, row["nose_px"], (gaze.raw_angle_x, gaze.raw_angle_y),
            gaze.eye_center, (w, h))

    # tracker B: Sebastian's PoG2 chain on the same landmarks
    if gaze.eyes_used:
        row["b_x"], row["b_y"] = pog2_gaze(pts, (w, h), t, config, state)

    # tracker C: Yoga's iris ratios (landmarks/gaze.py), calibrated later
    if gaze.eyes_used:
        ratios = iris_ratios(points)
        if ratios is not None:
            row["c_h"], row["c_v"] = ratios
    return row


def _eye_angle(shift_mm):
    """PoG2: iris shift (mm) -> eye rotation (degrees)."""
    return math.degrees(math.asin(max(-1.0, min(1.0, shift_mm / POG2_EYEBALL_MM))))


def pog2_gaze(pts, frame_size, t, config, state):
    """Sebastian's PoG2 gaze chain (pog/PoG2.py), taking the shared landmarks instead of
    running its own detector. Differences from PoG2: focal length and screen size come
    from config.txt (James's setup) instead of an assumed 60 deg FOV and a MacBook
    screen, and the output is cm from the screen's top-left corner (no smoothing)."""
    w, h = frame_size
    p = pts[:, :2]
    nx, ny = p[:, 0] / w, p[:, 1] / h
    focal = ep.setting(config, "focal length")
    screen_w = ep.setting(config, "screen length")
    lens_x = ep.setting(config, "camera offset x", screen_w / 2)
    lens_above = ep.setting(config, "camera height", 0.0)

    eye_w_a = math.dist(p[33], p[133])
    eye_w_b = math.dist(p[263], p[362])
    dist_mm = focal * PUPIL_SPACING_CM * 10 / math.dist(p[468], p[473])
    iris_a = math.dist(p[469], p[471])
    iris_b = math.dist(p[474], p[476])
    if min(eye_w_a, eye_w_b, iris_a, iris_b) <= 0:
        return NAN, NAN

    rear_x = (nx[33] + nx[263]) / 2
    rear_y = (ny[33] + ny[263]) / 2
    span = abs(nx[33] - nx[263])
    head_rot = (nx[1] - rear_x) / span
    head_pitch_rat = (ny[1] - rear_y) / span

    # X
    shift_a = (p[468, 0] - (p[33, 0] + p[133, 0]) / 2) * POG2_IRIS_MM / iris_a
    shift_b = (p[473, 0] - (p[263, 0] + p[362, 0]) / 2) * POG2_IRIS_MM / iris_b
    yaw = (_eye_angle(shift_a) + _eye_angle(shift_b)) / 2
    yaw += math.degrees(math.atan(head_rot * POG2_NOSE_DEPTH_RATIO))
    gaze_x_mm = -dist_mm * math.tan(math.radians(yaw))

    # Y (inner corners nudged up, as in PoG2)
    cy_a = (p[33, 1] + p[133, 1] - POG2_INNER_NUDGE * eye_w_a) / 2
    cy_b = (p[263, 1] + p[362, 1] - POG2_INNER_NUDGE * eye_w_b) / 2
    pitch = POG2_VERT_GAIN * (_eye_angle((p[468, 1] - cy_a) * POG2_IRIS_MM / iris_a)
                              + _eye_angle((p[473, 1] - cy_b) * POG2_IRIS_MM / iris_b)) / 2

    # slow drift correction of "level" head tilt (fast warm-up, then only near center)
    if state["neutral_pitch"] is None:
        state["neutral_pitch"], state["t0"], state["last_t"] = head_pitch_rat, t, t
    gap = min(max(t - state["last_t"], 0.0), 0.1)
    state["last_t"] = t
    warm = (t - state["t0"]) < POG2_WARMUP_S
    last = state["last_b"]
    screen_h = ep.setting(config, "screen height")
    near_center = (last is not None and abs(last[0] - screen_w / 2) < 0.25 * screen_w
                   and abs(last[1] - screen_h / 2) < 0.25 * screen_h)
    if warm or near_center:
        tc = POG2_WARMUP_TC if warm else POG2_LEVEL_TC
        state["neutral_pitch"] += (1 - math.exp(-gap / tc)) * (head_pitch_rat
                                                                - state["neutral_pitch"])
    pitch += math.degrees(math.atan((head_pitch_rat - state["neutral_pitch"])
                                    * POG2_NOSE_DEPTH_RATIO))
    gaze_y_mm = dist_mm * math.tan(math.radians(pitch))

    x_cm = lens_x + gaze_x_mm / 10
    y_cm = gaze_y_mm / 10 - lens_above
    state["last_b"] = (x_cm, y_cm)
    return x_cm, y_cm
