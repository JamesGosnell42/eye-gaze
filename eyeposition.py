"""Where on the screen the user is looking.

Camera coordinates (cm) used here: origin at the camera lens, x toward the right of the
raw (unmirrored) webcam image, which is the USER'S LEFT, y down, z from the camera toward
the user. The screen is assumed to sit in the camera's z = 0 plane, facing the same way
as the camera.
"""

import math

import numpy as np


def config_read(filename):
    """Read "key: value" lines into a dict. Keys are lower-cased, so "Screen Height" and
    "screen height" are the same. Text after # is a comment; blank lines are skipped."""
    config = {}
    with open(filename, "r", encoding="utf-8") as f:
        for number, line in enumerate(f, 1):
            line = line.split("#", 1)[0].strip()
            if not line:
                continue
            if ":" not in line:
                print(f"{filename} line {number}: no ':' found, line skipped")
                continue
            key, value = line.split(":", 1)
            config[key.strip().lower()] = value.strip()
    return config


def setting(config, key, default=None):
    """A number from the config, with a clear error if it is missing or not a number."""
    value = config.get(key.lower(), default)
    if value is None:
        raise KeyError(f"'{key}' is missing from the config file")
    try:
        return float(value)
    except (TypeError, ValueError):
        raise ValueError(f"config value for '{key}' must be a number, not {value!r}") from None


def eye_position_cm(config, dist_marker_length, dist_marker_pixels, eye_center, frame_size):
    """3D eye position in camera coordinates (cm). NaN when there is no face.
    'focal length' must be in PIXELS, measured at the resolution you capture at."""
    focal = setting(config, "focal length")
    if not dist_marker_pixels > 0:                  # also False for NaN (no face)
        return np.full(3, math.nan)
    cm_per_px = dist_marker_length / dist_marker_pixels     # at the face's distance
    w, h = frame_size
    u, v = eye_center
    # Measured from the image center, where the camera's axis is, not the top-left corner.
    # z = focal * cm_per_px is the same pinhole distance formula as before.
    return cm_per_px * np.array([u - w / 2, v - h / 2, focal])


def gaze_direction(eye_cm, eye_angles):
    """Unit gaze vector in camera coordinates. eye_angles come from eyeangle.py and are
    relative to the line from the eye to the camera, so (0, 0) points at the lens."""
    sight = eye_cm / np.linalg.norm(eye_cm)                 # camera -> eye
    side = np.array([1.0, 0.0, 0.0]) - sight[0] * sight     # image-right, square to the sight line
    side /= np.linalg.norm(side)
    down = np.cross(sight, side)
    ax, ay = np.radians(eye_angles)
    # +angle_x is toward the user's right, which is -side
    g = -math.tan(ax) * side + math.tan(ay) * down - sight
    return g / np.linalg.norm(g)


def calculate_look_position(config, dist_marker_length, dist_marker_pixels, eye_angles,
                            eye_center, frame_size):
    """Point the user is looking at, in cm from the top-left corner of the display area as
    the user sees it. Values outside 0..screen size mean they are looking off the screen.
    Returns (nan, nan) when there is no face, the eyes are closed, or the gaze points away
    from the screen."""
    eye = eye_position_cm(config, dist_marker_length, dist_marker_pixels, eye_center, frame_size)
    if not (np.all(np.isfinite(eye)) and np.all(np.isfinite(eye_angles))):
        return math.nan, math.nan
    gaze = gaze_direction(eye, eye_angles)
    if gaze[2] > -1e-6:                             # not heading toward the screen plane
        return math.nan, math.nan
    hit = eye - (eye[2] / gaze[2]) * gaze           # where the gaze ray reaches z = 0
    return camera_to_screen(config, hit[0], hit[1])


def camera_to_screen(config, x, y):
    """Point in the camera plane (cm, camera coordinates) -> cm from the display's top-left
    corner. 'camera offset x': lens distance from the display's left edge (default: centered).
    'camera height': lens distance above the display's top edge."""
    screen_w = setting(config, "screen length")
    lens_from_left = setting(config, "camera offset x", screen_w / 2)
    lens_above_top = setting(config, "camera height", 0.0)
    return float(lens_from_left - x), float(y - lens_above_top)    # camera x is the user's left