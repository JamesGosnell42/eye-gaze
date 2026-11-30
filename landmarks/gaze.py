"""Point-of-gaze from iris position + a per-user screen calibration.

Method
1. Iris ratios (per frame, from the key points in landmarks.py):
   for each eye, take the corner-to-corner axis in IMAGE order (image-left corner ->
   image-right corner) and measure the iris center on it:
     h = position along the axis, 0 = image-left corner, 1 = image-right corner
     v = signed distance from the axis / eye width, positive = iris lower in the image
   Both eyes are averaged. Dividing by the eye width makes h, v independent of how far
   the face is from the camera.
2. Calibration: the user looks at known screen points (a 3x3 grid); for each point the
   median (h, v) over about a second of valid frames is recorded.
3. Mapping, fitted by least squares on the calibration points:
     linear (default):  X = a0 + a1 h + a2 v                        (same form for Y)
     quadratic:         X = a0 + a1 h + a2 v + a3 h v + a4 h^2 + a5 v^2
   The iris moves only a few pixels across the whole screen, so calibration samples are
   noisy; with 9 points the 6-term quadratic tends to fit that noise and then
   extrapolates wildly near the screen edges. The 3-term linear map is the robust default.
4. Live: predict (X, Y) per valid frame; smooth with a running median (removes single-
   frame spikes) followed by an exponential moving average.

Assumption: the head stays roughly where it was during calibration. The ratios measure
the eye-in-head angle only, so moving or turning the head shifts the gaze estimate
(recalibrate, or add head pose later).
"""

import json

import numpy as np

N_TERMS = {1: 3, 2: 6}                 # polynomial order -> number of terms


def _eye_ratios(iris, corner_a, corner_b):
    """(h, v) of `iris` relative to two eye corners, corner_a being the image-left one."""
    axis = np.subtract(corner_b, corner_a, dtype=np.float64)
    width = float(np.hypot(*axis))
    if width == 0:
        return None
    rel = np.subtract(iris, corner_a, dtype=np.float64)
    h = float(np.dot(rel, axis)) / width ** 2
    normal = np.array([-axis[1], axis[0]]) / width      # axis rotated +90 deg: "down"
    v = float(np.dot(rel, normal)) / width
    return h, v


def iris_ratios(points):
    """Average (h, v) of both eyes (see module docstring), or None if unavailable.

    In an un-mirrored frame the subject's right eye is on the image left, and its outer
    corner is its image-left corner; for the left eye the inner corner is image-left.
    """
    if points is None:
        return None
    try:
        right = _eye_ratios(points["right_iris"], points["right_eye_outer"],
                            points["right_eye_inner"])
        left = _eye_ratios(points["left_iris"], points["left_eye_inner"],
                           points["left_eye_outer"])
    except (KeyError, TypeError):
        return None
    if right is None or left is None:
        return None
    return (right[0] + left[0]) / 2, (right[1] + left[1]) / 2


def poly_features(h, v, order=2):
    """[1, h, v] (order 1) or [1, h, v, h*v, h^2, v^2] (order 2); arrays broadcast."""
    h, v = np.asarray(h, dtype=np.float64), np.asarray(v, dtype=np.float64)
    terms = [np.ones_like(h), h, v]
    if order == 2:
        terms += [h * v, h * h, v * v]
    return np.stack(terms, axis=-1)


def fit_mapping(ratios, targets, order=1):
    """Least-squares fit from (h, v) samples to screen (x, y) targets.

    `ratios` and `targets` are sequences of pairs of equal length, at least as many as
    the model has terms (3 for order 1, 6 for order 2). Returns the (terms, 2)
    coefficient array; predict() infers the order from its number of rows.
    """
    ratios = np.asarray(ratios, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    if len(ratios) != len(targets):
        raise ValueError("ratios and targets differ in length")
    if order not in N_TERMS:
        raise ValueError("order must be 1 or 2")
    if len(ratios) < N_TERMS[order]:
        raise ValueError(f"need at least {N_TERMS[order]} calibration points, "
                         f"got {len(ratios)}")
    A = poly_features(ratios[:, 0], ratios[:, 1], order)
    coeffs, *_ = np.linalg.lstsq(A, targets, rcond=None)
    return coeffs


def predict(coeffs, h, v):
    """Screen point(s) for iris ratio(s) using fitted coefficients."""
    coeffs = np.asarray(coeffs)
    order = {n: o for o, n in N_TERMS.items()}[coeffs.shape[0]]
    return poly_features(h, v, order) @ coeffs


def fit_error(coeffs, ratios, targets):
    """Per-point Euclidean error (screen px) of the mapping on the given samples."""
    ratios = np.asarray(ratios, dtype=np.float64)
    pred = predict(coeffs, ratios[:, 0], ratios[:, 1])
    return np.linalg.norm(pred - np.asarray(targets, dtype=np.float64), axis=1)


def point_metrics(samples, target):
    """Accuracy and precision of raw gaze samples (screen px) recorded while the user
    looked at one `target`:
      accuracy_px   distance from the median sample to the target (systematic error)
      precision_sd  sqrt(var_x + var_y) of the samples (spread around their mean)
      precision_rms root-mean-square distance between successive samples (jitter)
    """
    s = np.asarray(samples, dtype=np.float64)
    med = np.median(s, axis=0)
    acc = float(np.hypot(*(med - np.asarray(target, dtype=np.float64))))
    sd = float(np.sqrt(s[:, 0].var() + s[:, 1].var()))
    d = np.diff(s, axis=0)
    rms = float(np.sqrt((d ** 2).sum(axis=1).mean())) if len(d) else 0.0
    return {"median": med, "accuracy_px": acc, "precision_sd_px": sd,
            "precision_rms_px": rms}


def px_to_deg(px, px_per_cm, distance_cm):
    """Visual angle (degrees) of an on-screen distance `px` seen from `distance_cm`."""
    return float(np.degrees(np.arctan2(px / px_per_cm, distance_cm)))


class Smoother:
    """Running median over the last `median_n` points, then an exponential moving
    average (alpha = weight of the new sample). median_n=1 gives a plain EMA."""

    def __init__(self, alpha=0.3, median_n=1):
        self.alpha = alpha
        self.median_n = median_n
        self.reset()

    def update(self, point):
        self.recent.append(np.asarray(point, dtype=np.float64))
        self.recent = self.recent[-self.median_n:]
        p = np.median(self.recent, axis=0)
        self.value = p if self.value is None else self.alpha * p + (1 - self.alpha) * self.value
        return self.value

    def reset(self):
        self.value = None
        self.recent = []


def save_calibration(path, coeffs, screen_size, ratios, targets):
    with open(path, "w") as fh:
        json.dump({"screen_size": list(screen_size),
                   "coeffs": np.asarray(coeffs).tolist(),
                   "ratios": np.asarray(ratios).tolist(),
                   "targets": np.asarray(targets).tolist()}, fh, indent=1)


def load_calibration(path):
    """Return (coeffs, screen_size) from a file written by save_calibration."""
    with open(path) as fh:
        d = json.load(fh)
    return np.array(d["coeffs"]), tuple(d["screen_size"])
