"""Gaze psychometrics from a timestamped gaze trace (plain numpy, no tracker code).

Inputs are arrays of equal length: t (s), x and y (cm on the screen, from its top-left
corner), valid (bool) and dist (cm, eye to screen). Positions are converted to visual
angle with the per-sample distance where a threshold is in degrees.

Psychometrics (from the project brief):
    detect_fixations   -> fixation durations (dispersion-threshold, I-DT)
    dwell_times        -> dwell time per area of interest (AOI)
    shift_latencies    -> time to initiate a gaze shift after a target onset
    time_shift         -> temporal alignment (lag) between a gaze trace and a reference
Computer-vision metrics, for comparison:
    accuracy_precision -> angular error and sample-to-sample jitter
Filters (brief: "smoothing, snapping, ..."): median_filter, ema_filter, dead_zone_filter,
snap_to_aoi.
"""

import math

import numpy as np

FIX_MAX_DISPERSION_DEG = 2.0   # webcam gaze is noisy; lab trackers use ~1 deg
FIX_MIN_DURATION_S = 0.10
MAX_GAP_S = 0.10               # bridge invalid stretches up to this long (blinks)
LATENCY_MOVE_DEG = 3.0         # a gaze shift has started once gaze is this far from its
                               # pre-onset position (well above the ~1.5-3 deg noise)
LATENCY_MAX_S = 1.0            # no shift within this time -> no response


# ---------------------------------------------------------------- helpers

def cm_to_deg(cm, dist):
    """Visual angle (deg) subtended by `cm` on the screen at eye distance `dist` (cm)."""
    return np.degrees(np.arctan2(np.asarray(cm, float), np.asarray(dist, float)))


def fill_gaps(t, x, y, valid, max_gap=MAX_GAP_S):
    """Linearly interpolate invalid runs no longer than max_gap seconds that have valid
    samples on both sides. Returns (x, y, valid) copies."""
    t, x, y = (np.asarray(a, float) for a in (t, x, y))
    ok = np.asarray(valid, bool) & np.isfinite(x) & np.isfinite(y)
    x, y, out = x.copy(), y.copy(), ok.copy()
    i, n = 0, len(t)
    while i < n:
        if ok[i]:
            i += 1
            continue
        j = i
        while j < n and not ok[j]:
            j += 1
        if i > 0 and j < n and t[j] - t[i - 1] <= max_gap + 1e-9:
            for k in range(i, j):
                a = (t[k] - t[i - 1]) / (t[j] - t[i - 1])
                x[k] = x[i - 1] + a * (x[j] - x[i - 1])
                y[k] = y[i - 1] + a * (y[j] - y[i - 1])
                out[k] = True
        i = j
    return x, y, out


# ---------------------------------------------------------------- filters

def median_filter(v, k=5):
    """Running median over k samples (centered), NaN-aware."""
    v = np.asarray(v, float)
    half = k // 2
    out = np.full_like(v, np.nan)
    for i in range(len(v)):
        w = v[max(0, i - half):i + half + 1]
        w = w[np.isfinite(w)]
        if len(w):
            out[i] = np.median(w)
    return out


def ema_filter(v, alpha=0.3):
    """Exponential moving average (causal, like main.py's SMOOTHING). NaN holds."""
    v = np.asarray(v, float)
    out = np.full_like(v, np.nan)
    s = np.nan
    for i, val in enumerate(v):
        if np.isfinite(val):
            s = val if not np.isfinite(s) else s + alpha * (val - s)
        out[i] = s
    return out


def dead_zone_filter(x, y, zone_cm=0.6, alpha=0.07, k=15):
    """Sebastian's PoG2 jitter chain: median of the last k points, then ignore moves
    smaller than zone_cm, else glide toward the median by alpha (causal)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ox, oy = np.full_like(x, np.nan), np.full_like(y, np.nan)
    sx = sy = np.nan
    for i in range(len(x)):
        wx, wy = x[max(0, i - k + 1):i + 1], y[max(0, i - k + 1):i + 1]
        m = np.isfinite(wx) & np.isfinite(wy)
        if m.any():
            mx, my = np.median(wx[m]), np.median(wy[m])
            if not np.isfinite(sx):
                sx, sy = mx, my
            elif math.hypot(mx - sx, my - sy) > zone_cm:
                sx += alpha * (mx - sx)
                sy += alpha * (my - sy)
        ox[i], oy[i] = sx, sy
    return ox, oy


def snap_to_aoi(x, y, aois):
    """Move each point to the center of the AOI it falls in (unchanged if in none).
    aois: list of {"name", "box": (x0, y0, x1, y1)} in cm."""
    x, y = np.asarray(x, float).copy(), np.asarray(y, float).copy()
    for i in range(len(x)):
        a = aoi_at(aois, x[i], y[i])
        if a is not None:
            x0, y0, x1, y1 = a["box"]
            x[i], y[i] = (x0 + x1) / 2, (y0 + y1) / 2
    return x, y


# ---------------------------------------------------------------- calibration

def fit_affine(est_x, est_y, true_x, true_y):
    """Least-squares affine map est -> true (6 numbers). Returns a 2x3 matrix."""
    e = np.column_stack([est_x, est_y, np.ones(len(est_x))])
    m = np.all(np.isfinite(e), axis=1) & np.isfinite(true_x) & np.isfinite(true_y)
    if m.sum() < 3:
        raise ValueError("need at least 3 valid samples to calibrate")
    coef, *_ = np.linalg.lstsq(e[m], np.column_stack([true_x, true_y])[m], rcond=None)
    return coef.T


def apply_affine(matrix, x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    return (matrix[0, 0] * x + matrix[0, 1] * y + matrix[0, 2],
            matrix[1, 0] * x + matrix[1, 1] * y + matrix[1, 2])


def offset_matrix(dx, dy):
    """Affine matrix that only shifts (used when no calibration targets exist)."""
    return np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]])


# ---------------------------------------------------------------- CV metrics

def accuracy_precision(x, y, true_x, true_y, dist, valid):
    """Angular accuracy (mean / median error, deg) and precision (RMS sample-to-sample,
    deg) over valid samples that have a reference point."""
    x, y, tx, ty, d = (np.asarray(a, float) for a in (x, y, true_x, true_y, dist))
    m = np.asarray(valid, bool) & np.isfinite(x) & np.isfinite(y) & np.isfinite(tx) \
        & np.isfinite(ty) & np.isfinite(d)
    if not m.any():
        return {"accuracy_mean_deg": math.nan, "accuracy_median_deg": math.nan,
                "precision_rms_deg": math.nan, "n": 0}
    err = cm_to_deg(np.hypot(x - tx, y - ty), d)[m]
    step = cm_to_deg(np.hypot(np.diff(x), np.diff(y)), d[1:])
    step = step[m[1:] & m[:-1]]
    return {"accuracy_mean_deg": float(err.mean()), "accuracy_median_deg": float(np.median(err)),
            "precision_rms_deg": float(np.sqrt(np.mean(step ** 2))) if len(step) else math.nan,
            "n": int(m.sum())}


# ---------------------------------------------------------------- fixations

def detect_fixations(t, x, y, valid, dist, max_disp_deg=FIX_MAX_DISPERSION_DEG,
                     min_dur=FIX_MIN_DURATION_S):
    """Dispersion-threshold (I-DT) fixations. A window of consecutive valid samples is a
    fixation while (max x - min x) + (max y - min y), in degrees, stays <= max_disp_deg
    and it lasts >= min_dur. Returns a list of dicts: start, end, duration (s), x, y (cm
    centroid), i0, i1 (sample indices, inclusive)."""
    t, x, y, d = (np.asarray(a, float) for a in (t, x, y, dist))
    ok = np.asarray(valid, bool) & np.isfinite(x) & np.isfinite(y)
    dmed = np.nanmedian(d[ok]) if ok.any() and np.isfinite(d[ok]).any() else 60.0
    d = np.where(np.isfinite(d), d, dmed)
    fixations, i, n = [], 0, len(t)
    dt = float(np.median(np.diff(t))) if n > 1 else 0.0   # one sample's duration

    def dispersion(a, b):
        return (cm_to_deg(x[a:b + 1].max() - x[a:b + 1].min(), d[a:b + 1].mean())
                + cm_to_deg(y[a:b + 1].max() - y[a:b + 1].min(), d[a:b + 1].mean()))

    while i < n:
        # smallest all-valid window [i, j] lasting min_dur (a window covers t[j]-t[i]+dt)
        j = i
        while j < n and ok[j] and t[j] - t[i] + dt < min_dur - 1e-9:
            j += 1
        if j >= n or not ok[j] or not ok[i] or dispersion(i, j) > max_disp_deg:
            i += 1
            continue
        while j + 1 < n and ok[j + 1] and dispersion(i, j + 1) <= max_disp_deg:
            j += 1
        fixations.append({"start": float(t[i]), "end": float(t[j] + dt),
                          "duration": float(t[j] - t[i] + dt),
                          "x": float(x[i:j + 1].mean()), "y": float(y[i:j + 1].mean()),
                          "i0": int(i), "i1": int(j)})
        i = j + 1
    return fixations


# ---------------------------------------------------------------- AOIs

def grid_aois(screen_w, screen_h, cols=3, rows=3):
    """Screen split into a cols x rows grid of AOIs (used when no page is shown)."""
    names = {(0, 0): "top-left", (1, 0): "top", (2, 0): "top-right",
             (0, 1): "left", (1, 1): "center", (2, 1): "right",
             (0, 2): "bottom-left", (1, 2): "bottom", (2, 2): "bottom-right"}
    out = []
    for r in range(rows):
        for c in range(cols):
            out.append({"name": names.get((c, r), f"r{r}c{c}") if (cols, rows) == (3, 3)
                        else f"r{r}c{c}",
                        "box": (c * screen_w / cols, r * screen_h / rows,
                                (c + 1) * screen_w / cols, (r + 1) * screen_h / rows)})
    return out


def aoi_at(aois, x, y):
    """The first AOI whose box contains (x, y), or None."""
    if not (np.isfinite(x) and np.isfinite(y)):
        return None
    for a in aois:
        x0, y0, x1, y1 = a["box"]
        if x0 <= x < x1 and y0 <= y < y1:
            if "contains" in a and not a["contains"](x, y):
                continue
            return a
    return None


def dwell_times(fixations, aois, session_start=0.0):
    """Per AOI: dwell (s, sum of fixation durations inside it), share of total fixation
    time, fixation count, visits (runs of consecutive fixations in it) and time to first
    fixation (s from session_start; NaN if never visited). Returns {name: dict}."""
    out = {a["name"]: {"dwell": 0.0, "fixations": 0, "visits": 0, "first": math.nan}
           for a in aois}
    total, prev = 0.0, None
    for f in fixations:
        a = aoi_at(aois, f["x"], f["y"])
        name = a["name"] if a else None
        total += f["duration"]
        if name is not None:
            o = out[name]
            o["dwell"] += f["duration"]
            o["fixations"] += 1
            if name != prev:
                o["visits"] += 1
            if math.isnan(o["first"]):
                o["first"] = f["start"] - session_start
        prev = name
    for o in out.values():
        o["share"] = o["dwell"] / total if total > 0 else 0.0
    return out


def dwell_from_samples(t, x, y, valid, aois):
    """Dwell per AOI from raw samples (time spent with gaze inside it), no fixation
    detection. Returns {name: seconds}."""
    t = np.asarray(t, float)
    dt = np.diff(t, append=t[-1] + (np.median(np.diff(t)) if len(t) > 1 else 0))
    out = {a["name"]: 0.0 for a in aois}
    for i in range(len(t)):
        if valid[i]:
            a = aoi_at(aois, x[i], y[i])
            if a is not None:
                out[a["name"]] += float(dt[i])
    return out


# ---------------------------------------------------------------- latency

def shift_latencies(t, x, y, valid, dist, onsets, move_deg=LATENCY_MOVE_DEG,
                    max_latency=LATENCY_MAX_S):
    """Time to initiate a gaze shift after each target onset.

    onsets: list of onset times (s). For each one, the pre-onset position is the median
    gaze over the 200 ms before the onset; the shift starts at the first valid sample
    after the onset that is more than move_deg from it. Returns a list of latencies (s),
    NaN when there was no pre-onset gaze or no shift within max_latency."""
    t, x, y, d = (np.asarray(a, float) for a in (t, x, y, dist))
    ok = np.asarray(valid, bool) & np.isfinite(x) & np.isfinite(y)
    out = []
    for onset in onsets:
        pre = ok & (t >= onset - 0.2) & (t < onset)
        if not pre.any():
            out.append(math.nan)
            continue
        px, py = np.median(x[pre]), np.median(y[pre])
        post = np.where(ok & (t >= onset) & (t <= onset + max_latency))[0]
        lat = math.nan
        for k in post:
            if cm_to_deg(math.hypot(x[k] - px, y[k] - py), d[k] if np.isfinite(d[k]) else 60) \
                    > move_deg:
                lat = float(t[k] - onset)
                break
        out.append(lat)
    return out


# ---------------------------------------------------------------- alignment

def time_shift(t, x, y, ref_x, ref_y, valid, max_lag=0.5):
    """Lag (s) that best aligns the gaze trace with a reference trace: the shift with
    the highest correlation of their (mean-removed) x and y. Positive = gaze lags the
    reference. Returns (lag_s, correlation)."""
    t = np.asarray(t, float)
    dt = float(np.median(np.diff(t))) if len(t) > 1 else 1.0
    ok = np.asarray(valid, bool) & np.isfinite(x) & np.isfinite(y) \
        & np.isfinite(ref_x) & np.isfinite(ref_y)
    if ok.sum() < 10:
        return math.nan, math.nan
    sig = np.column_stack([x, y]).astype(float)
    ref = np.column_stack([ref_x, ref_y]).astype(float)
    sig[~ok] = np.nan
    ref[~ok] = np.nan
    sig -= np.nanmean(sig, axis=0)
    ref -= np.nanmean(ref, axis=0)
    best = (math.nan, -np.inf)
    for lag in range(-int(max_lag / dt), int(max_lag / dt) + 1):
        a = sig[lag:] if lag >= 0 else sig[:lag]
        b = ref[:len(ref) - lag] if lag >= 0 else ref[-lag:]
        m = np.all(np.isfinite(a), axis=1) & np.all(np.isfinite(b), axis=1)
        if m.sum() < 10:
            continue
        num = float((a[m] * b[m]).sum())
        den = math.sqrt(float((a[m] ** 2).sum()) * float((b[m] ** 2).sum()))
        r = num / den if den > 0 else -np.inf
        if r > best[1]:
            best = (lag * dt, r)
    return best


# ---------------------------------------------------------------- summary

def fixation_stats(fixations):
    d = np.array([f["duration"] for f in fixations]) * 1000
    if not len(d):
        return {"count": 0, "mean_ms": math.nan, "median_ms": math.nan, "sd_ms": math.nan,
                "rate_per_s": 0.0}
    span = fixations[-1]["end"] - fixations[0]["start"]
    return {"count": int(len(d)), "mean_ms": float(d.mean()), "median_ms": float(np.median(d)),
            "sd_ms": float(d.std()), "rate_per_s": float(len(d) / span) if span > 0 else 0.0}


# ---------------------------------------------------------------- preferential looking

PL_WINDOW_S = (0.3, 2.0)       # analysis window after the word (looking-while-listening)
PL_BIN_S = 0.1


def _in_box(box, x, y):
    x0, y0, x1, y1 = box
    return bool(np.isfinite(x) and np.isfinite(y) and x0 <= x < x1 and y0 <= y < y1)


def preferential_looking(t, x, y, valid, trials, window=PL_WINDOW_S, bin_s=PL_BIN_S,
                         horizon=2.5):
    """Looking-while-listening on two-picture trials.

    trials: list of {"onset": s (word onset), "target": box, "distractor": box} with
    boxes (x0, y0, x1, y1) in cm. Per trial, each valid sample after the onset is
    "T" (in the target box), "D" (distractor) or away.
      prop_target   T / (T + D) inside `window` (NaN if no T or D samples)
      start         where gaze was at the onset: "T", "D" or "away"
      rt            for trials not starting on the target: time from the onset to the
                    first target sample (NaN if never within horizon)
    Returns {"trials": [...], "mean_prop_target", "rt_ms_median", "curve_t", "curve_p",
    "n_trials"}; curve_p[k] = share of T among T + D samples in bin k, over all trials.
    """
    t, x, y = (np.asarray(a, float) for a in (t, x, y))
    valid = np.asarray(valid, bool)
    nb = int(round(horizon / bin_s))
    tcount, dcount = np.zeros(nb), np.zeros(nb)
    out = []
    for tr in trials:
        on = tr["onset"]
        idx = np.where((t >= on) & (t < on + horizon) & valid)[0]
        labels = []
        for k in idx:
            lab = "T" if _in_box(tr["target"], x[k], y[k]) else \
                  "D" if _in_box(tr["distractor"], x[k], y[k]) else ""
            labels.append(lab)
            b = int((t[k] - on) / bin_s)
            if b < nb:
                tcount[b] += lab == "T"
                dcount[b] += lab == "D"
        rel = t[idx] - on
        win = (rel >= window[0]) & (rel < window[1])
        nt = sum(1 for lab, w in zip(labels, win) if w and lab == "T")
        nd = sum(1 for lab, w in zip(labels, win) if w and lab == "D")
        start = labels[0] if labels and rel[0] < 0.1 else ""
        start = {"T": "T", "D": "D"}.get(start, "away")
        rt = math.nan
        if start != "T":
            first = next((r for lab, r in zip(labels, rel) if lab == "T"), None)
            rt = float(first) if first is not None else math.nan
        out.append({"onset": float(on), "prop_target": nt / (nt + nd) if nt + nd else math.nan,
                    "start": start, "rt": rt, "cue": tr.get("cue", "")})
    props = np.array([o["prop_target"] for o in out], float)
    rts = np.array([o["rt"] for o in out], float)
    with np.errstate(invalid="ignore", divide="ignore"):
        curve = tcount / (tcount + dcount)
    return {"trials": out, "n_trials": len(out),
            "mean_prop_target": float(np.nanmean(props)) if np.isfinite(props).any() else math.nan,
            "rt_ms_median": float(np.nanmedian(rts) * 1000) if np.isfinite(rts).any() else math.nan,
            "curve_t": [(k + 0.5) * bin_s for k in range(nb)],
            "curve_p": [float(v) if np.isfinite(v) else math.nan for v in curve]}


# ---------------------------------------------------------------- attention lapses

LOOKAWAY_MIN_S = 0.2
LOOKAWAY_MARGIN_CM = 1.0


def look_aways(t, x, y, valid, face, screen_w, screen_h, margin=LOOKAWAY_MARGIN_CM,
               min_dur=LOOKAWAY_MIN_S):
    """Episodes of looking away: no face in view, or valid gaze more than `margin` cm
    outside the screen, lasting at least min_dur. Frames that are only invalid (blink,
    tracker error) neither start nor end an episode. Returns count, total_s, share of
    the session, mean_s and the episodes [(start, end), ...]."""
    t, x, y = (np.asarray(a, float) for a in (t, x, y))
    valid, face = np.asarray(valid, bool), np.asarray(face, bool)
    n = len(t)
    dt = float(np.median(np.diff(t))) if n > 1 else 0.0
    fin = np.isfinite(x) & np.isfinite(y)
    off = valid & fin & ((x < -margin) | (x > screen_w + margin)
                         | (y < -margin) | (y > screen_h + margin))
    on_screen = face & valid & fin & ~off
    away = ~face | off
    episodes, i = [], 0
    while i < n:
        if not away[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and not on_screen[j + 1]:       # holds through blinks
            j += 1
        while j > i and not away[j]:                    # end on the last away frame
            j -= 1
        if t[j] - t[i] + dt >= min_dur - 1e-9:
            episodes.append((float(t[i]), float(t[j] + dt)))
        i = j + 1
    total = sum(e - s for s, e in episodes)
    span = t[-1] - t[0] + dt if n else 0.0
    return {"count": len(episodes), "total_s": total, "share": total / span if span > 0 else 0.0,
            "mean_s": total / len(episodes) if episodes else math.nan, "episodes": episodes}


# ---------------------------------------------------------------- blinks

BLINK_MAX_S = 0.5              # longer closures are counted as eyes-closed episodes


def blinks(t, closed, max_dur=BLINK_MAX_S):
    """Blinks = runs of eyes-closed frames no longer than max_dur. Returns count,
    rate_per_min, mean_ms, long_closures (runs longer than max_dur) and the blinks
    [(start, duration), ...]."""
    t = np.asarray(t, float)
    closed = np.asarray(closed, bool)
    n = len(t)
    dt = float(np.median(np.diff(t))) if n > 1 else 0.0
    found, longer, i = [], 0, 0
    while i < n:
        if not closed[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and closed[j + 1]:
            j += 1
        dur = t[j] - t[i] + dt
        if dur <= max_dur + 1e-9:
            found.append((float(t[i]), float(dur)))
        else:
            longer += 1
        i = j + 1
    minutes = (t[-1] - t[0] + dt) / 60 if n else 0.0
    return {"count": len(found), "rate_per_min": len(found) / minutes if minutes > 0 else math.nan,
            "mean_ms": float(np.mean([d for _, d in found]) * 1000) if found else math.nan,
            "long_closures": longer, "blinks": found}
