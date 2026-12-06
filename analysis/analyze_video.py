"""Video in -> gaze psychometrics, an annotated demo video and a clinical-style report.

    # a session recorded with analysis.target_task (ground truth available):
    python -m analysis.analyze_video --session sessions/P01_20261205_150000

    # any recorded video (no ground truth; calibration assumes the median gaze is the
    # screen center):
    python -m analysis.analyze_video --video testvideos/directiontest.mp4 --nose-cm 5.0

Writes outputs/report/<name>/
    demo.mp4         camera + landmarks, gaze on the screen, live metrics, summary card
    report.html      the report (open in a browser; self-contained)
    frames.csv       per-frame data for both trackers
    fixations.csv    fixations of the primary tracker (median filter)
    metrics.json     every number in the report
"""

import argparse
import csv
import json
import math
import os
import time

import cv2
import numpy as np

import eyeposition as ep
from analysis import psychometrics as pm
from analysis import trackers as tr

TRACKERS = {"A": "Tracker A (James: eyeangle + eyeposition)",
            "B": "Tracker B (Sebastian: PoG2 chain)",
            "C": "Tracker C (Yoga: iris ratios, landmarks/gaze.py)"}
FILTERS = ("raw", "median", "ema", "dead_zone", "snap")
PRIMARY_FILTER = "median"
VALIDATION_SKIP_S = 0.4      # ignore the first 400 ms after each dot appears
CAL_SKIP_S = 0.6


# ---------------------------------------------------------------- loading

def load_session(folder):
    with open(os.path.join(folder, "session.json")) as f:
        session = json.load(f)
    with open(os.path.join(folder, "stimulus.csv")) as f:
        stim = list(csv.DictReader(f))
    return session, stim


def track_video(path, config, nose_cm, times=None, progress=True, detect_every=1):
    """Pass 1: run every tracker on every frame. Returns (rows, fps, frame_size).
    detect_every > 1: MediaPipe every N frames, LK optical flow in between."""
    vid = cv2.VideoCapture(path)
    if not vid.isOpened():
        raise SystemExit(f"could not open {path}")
    fps = vid.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(vid.get(cv2.CAP_PROP_FRAME_COUNT))
    state, rows, size = tr.new_state(detect_every), [], None
    while True:
        ok, frame = vid.read()
        if not ok or (times is not None and len(rows) >= len(times)):
            break
        size = frame.shape[1], frame.shape[0]
        t = times[len(rows)] if times is not None else len(rows) / fps
        rows.append(tr.track_frame(frame, t, config, nose_cm, state))
        if progress and len(rows) % 100 == 0:
            print(f"  tracked {len(rows)}/{n} frames")
    vid.release()
    return rows, fps, size


def col(rows, key):
    return np.array([r.get(key, math.nan) for r in rows], dtype=float)


# ---------------------------------------------------------------- AOIs

def page_aois(session, label_image, zone_list):
    """Page zones as AOIs in screen cm (bounding box + exact label lookup)."""
    sx = session["screen_cm"][0] / session["screen_px"][0]
    sy = session["screen_cm"][1] / session["screen_px"][1]
    scale, ox, oy = session["page_layout_px"]
    aois = []
    for z in zone_list:
        x, y, w, h = z["bbox"]
        k = z["zone"]

        def contains(xc, yc, k=k):
            return pm_zone(label_image, (xc / sx - ox) / scale, (yc / sy - oy) / scale) == k

        aois.append({"name": f"zone {k}", "zone": k, "contains": contains,
                     "box": ((ox + x * scale) * sx, (oy + y * scale) * sy,
                             (ox + (x + w) * scale) * sx, (oy + (y + h) * scale) * sy)})
    return aois


def pm_zone(label_image, px, py):
    h, w = label_image.shape
    return int(label_image[int(py), int(px)]) if 0 <= px < w and 0 <= py < h else 0


# ---------------------------------------------------------------- analysis

def apply_filter(name, x, y, aois):
    if name == "raw":
        return x, y
    if name == "median":
        return pm.median_filter(x), pm.median_filter(y)
    if name == "ema":
        return pm.ema_filter(x), pm.ema_filter(y)
    if name == "dead_zone":
        return pm.dead_zone_filter(x, y)
    if name == "snap":
        return pm.snap_to_aoi(pm.median_filter(x), pm.median_filter(y), aois)
    raise ValueError(name)


def analyze(rows, config, session=None, stim=None, aois_page=None):
    """Every metric for both trackers and all filters. Returns a dict (JSON-friendly
    except the arrays kept under "_arrays" for drawing)."""
    screen_w, screen_h = ep.setting(config, "screen length"), ep.setting(config, "screen height")
    t = col(rows, "t")
    valid = np.array([r["valid"] for r in rows])
    dist = col(rows, "dist_nose_cm")
    dist = np.where(np.isfinite(dist), dist, np.nanmedian(dist) if np.isfinite(dist).any() else 60)
    n = len(t)
    grid = pm.grid_aois(screen_w, screen_h)

    phase = np.array([s["phase"] for s in stim]) if stim else np.full(n, "free")
    tx = np.array([float(s["target_x_cm"]) if s["target_x_cm"] else np.nan for s in stim]) \
        if stim else np.full(n, np.nan)
    ty = np.array([float(s["target_y_cm"]) if s["target_y_cm"] else np.nan for s in stim]) \
        if stim else np.full(n, np.nan)
    onset = np.array([s["onset"] == "1" for s in stim]) if stim else np.zeros(n, bool)
    zone_true = np.array([int(s["zone"]) if s["zone"] else 0 for s in stim]) if stim \
        else np.zeros(n, int)
    has_truth = stim is not None
    since_onset = np.zeros(n)
    last = 0.0
    for i in range(n):
        if onset[i]:
            last = t[i]
        since_onset[i] = t[i] - last

    cal_mask = (phase == "calibration") & (since_onset >= CAL_SKIP_S)
    val_mask = (phase == "fixation") & (since_onset >= VALIDATION_SKIP_S)
    fix_onsets = [t[i] for i in range(n) if onset[i] and phase[i] == "fixation"][1:]
    fix_segments = []
    for i in range(n):
        if onset[i] and phase[i] == "fixation":
            j = i + 1
            while j < n and not onset[j]:
                j += 1
            fix_segments.append((t[i], t[j] if j < n else t[-1], tx[i], ty[i]))
    reading = phase == "reading"
    # two-picture (preferential looking) trials: word onset, target / distractor boxes
    box_w, box_h = (session or {}).get("choice_box_cm", (0.30 * screen_w, 0.48 * screen_h))
    choice_trials = []
    for i in range(n):
        if onset[i] and phase[i] == "choice" and stim[i].get("distractor_x_cm"):
            dx, dy = float(stim[i]["distractor_x_cm"]), float(stim[i]["distractor_y_cm"])
            choice_trials.append({
                "onset": t[i], "cue": stim[i].get("cue", ""),
                "target": (tx[i] - box_w / 2, ty[i] - box_h / 2, tx[i] + box_w / 2, ty[i] + box_h / 2),
                "distractor": (dx - box_w / 2, dy - box_h / 2, dx + box_w / 2, dy + box_h / 2)})
    # which pictures were on screen in each two-picture segment (for the demo video)
    sched = [s for s in (session or {}).get("schedule", [])
             if s.get("phase") in ("choice_preview", "choice")]
    starts = [i for i in range(n) if onset[i] and phase[i] in ("choice_preview", "choice")]
    choice_segments = []
    for i, s in zip(starts, sched):
        j = i + 1
        while j < n and not onset[j]:
            j += 1
        choice_segments.append({"start": t[i], "end": t[j - 1], "left": s.get("left"),
                                "right": s.get("right"), "cue": s.get("cue", "")
                                if s["phase"] == "choice" else ""})
    true_dwell = {}
    if has_truth and aois_page:
        dt = float(np.median(np.diff(t))) if n > 1 else 0
        for a in aois_page:
            true_dwell[a["name"]] = float(((zone_true == a["zone"]) & reading).sum() * dt)

    out = {"n_frames": n, "duration_s": float(t[-1] - t[0] + (t[1] - t[0] if n > 1 else 0)),
           "has_truth": has_truth, "screen_cm": [screen_w, screen_h],
           "valid_share": float(valid.mean()) if n else 0.0,
           "reasons": {}, "distance": {}, "trackers": {}, "_arrays": {}}
    for r in rows:
        out["reasons"][r["reason"]] = out["reasons"].get(r["reason"], 0) + 1
    for k in ("dist_nose_cm", "dist_iris_cm", "dist_pupil_cm"):
        v = col(rows, k)
        g = v[np.isfinite(v)]
        out["distance"][k] = {"median": float(np.median(g)) if len(g) else math.nan,
                              "sd": float(np.std(g)) if len(g) else math.nan,
                              "jitter_rms": float(np.sqrt(np.nanmean(np.diff(v) ** 2)))
                              if len(g) > 1 else math.nan}
    face = np.array([r["face"] for r in rows])
    closed = np.array([r.get("eyes_closed", False) for r in rows])
    out["blinks"] = pm.blinks(t, closed)
    out["sources"] = {s: sum(1 for r in rows if r.get("source", "detect") == s)
                      for s in ("detect", "track")}
    out["choice_trials"] = [{k: v for k, v in c.items()} for c in choice_trials]
    out["choice_segments"] = choice_segments
    out["skipped"] = {}
    out["_arrays"].update(t=t, valid=valid, dist=dist, phase=phase, tx=tx, ty=ty,
                          zone_true=zone_true, dist_iris=col(rows, "dist_iris_cm"),
                          dist_pupil=col(rows, "dist_pupil_cm"), face=face, closed=closed)

    for key in TRACKERS:
        if key == "C":
            # Yoga's iris-ratio method maps unitless (h, v) to the screen; it can only be
            # calibrated with known targets (landmarks/gaze.py linear 3-term fit)
            from landmarks.gaze import fit_mapping, predict
            rh, rv = col(rows, "c_h"), col(rows, "c_v")
            ok = valid & np.isfinite(rh) & np.isfinite(rv)
            if not (has_truth and (cal_mask & ok).sum() >= 9):
                out["skipped"]["C"] = "needs calibration targets (record a target-task session)"
                continue
            sel = cal_mask & ok
            coeffs = fit_mapping(np.column_stack([rh[sel], rv[sel]]),
                                 np.column_stack([tx[sel], ty[sel]]), order=1)
            pc = predict(coeffs, np.nan_to_num(rh), np.nan_to_num(rv))
            cx = np.where(ok, pc[:, 0], np.nan)
            cy = np.where(ok, pc[:, 1], np.nan)
            m, cal_kind = coeffs.T, "9-point linear iris-ratio map (gaze.py)"
            gx, gy, gv = pm.fill_gaps(t, cx, cy, ok)
            res = {"calibration": cal_kind, "matrix": m.tolist(), "filters": {}}
            analyze_filters(key, res, out, t, gx, gy, gv, dist, grid, aois_page, reading,
                            has_truth, tx, ty, val_mask, fix_onsets, fix_segments, phase,
                            true_dwell, choice_trials, face, screen_w, screen_h)
            out["trackers"][key] = res
            continue
        rx, ry = col(rows, f"{key.lower()}_x"), col(rows, f"{key.lower()}_y")
        ok = valid & np.isfinite(rx) & np.isfinite(ry)
        if has_truth and (cal_mask & ok).sum() >= 9:
            m = pm.fit_affine(rx[cal_mask & ok], ry[cal_mask & ok], tx[cal_mask & ok],
                              ty[cal_mask & ok])
            cal_kind = "9-point affine (calibration phase)"
        elif ok.any():
            m = pm.offset_matrix(screen_w / 2 - np.median(rx[ok]), screen_h / 2 - np.median(ry[ok]))
            cal_kind = "assumed: median gaze = screen center (no targets)"
        else:
            m, cal_kind = pm.offset_matrix(0, 0), "none (no valid gaze)"
        cx, cy = pm.apply_affine(m, rx, ry)
        gx, gy, gv = pm.fill_gaps(t, cx, cy, ok)
        res = {"calibration": cal_kind, "matrix": m.tolist(), "filters": {}}
        analyze_filters(key, res, out, t, gx, gy, gv, dist, grid, aois_page, reading,
                        has_truth, tx, ty, val_mask, fix_onsets, fix_segments, phase,
                        true_dwell, choice_trials, face, screen_w, screen_h)
        out["trackers"][key] = res
    out["true_dwell"] = true_dwell
    out["primary"] = choose_primary(out)
    return out


def analyze_filters(key, res, out, t, gx, gy, gv, dist, grid, aois_page, reading, has_truth,
                    tx, ty, val_mask, fix_onsets, fix_segments, phase, true_dwell,
                    choice_trials, face, screen_w, screen_h):
    """All metrics of one tracker's calibrated gaze, for every filter."""
    for f in FILTERS:
        aois_for_snap = aois_page if (aois_page and reading.any()) else grid
        fx, fy = apply_filter(f, gx, gy, aois_for_snap)
        fix = pm.detect_fixations(t, fx, fy, gv, dist)
        fm = {"fixation": pm.fixation_stats(fix)}
        fm["grid_dwell"] = pm.dwell_times(fix, grid, t[0])
        fm["look_aways"] = pm.look_aways(t, fx, fy, gv, face, screen_w, screen_h)
        if aois_page and reading.any():
            rfix = [q for q in fix if reading[q["i0"]]]
            fm["page_dwell"] = pm.dwell_times(rfix, aois_page, t[reading][0])
        if choice_trials:
            fm["pref"] = pm.preferential_looking(t, fx, fy, gv, choice_trials)
        if has_truth:
            fm["accuracy"] = pm.accuracy_precision(fx, fy, tx, ty, dist, val_mask & gv)
            fm["accuracy_raw_precision"] = pm.accuracy_precision(
                gx, gy, tx, ty, dist, val_mask & gv)["precision_rms_deg"]
            lat = pm.shift_latencies(t, fx, fy, gv, dist, fix_onsets)
            fm["latencies_ms"] = [x * 1000 for x in lat]
            g = np.array(lat)
            fm["latency_median_ms"] = float(np.nanmedian(g) * 1000) if np.isfinite(g).any() \
                else math.nan
            fm["latency_detected"] = int(np.isfinite(g).sum())
            errs = []
            for s, e, gx_t, gy_t in fix_segments:
                # the fixation on this dot: overlapping its time, centroid nearest the dot
                over = [q for q in fix if q["end"] > s and q["start"] < e + 0.3]
                if over:
                    q = min(over, key=lambda q: math.hypot(q["x"] - gx_t, q["y"] - gy_t))
                    # a blink inside the hold splits it in two: join pieces at the same spot
                    same = [r for r in over if math.hypot(r["x"] - q["x"], r["y"] - q["y"]) < 1.5]
                    held = max(r["end"] for r in same) - min(r["start"] for r in same)
                    errs.append((held - (e - s)) * 1000)
            fm["fixation_duration_error_ms"] = float(np.mean(np.abs(errs))) if errs else math.nan
            lag_mask = gv & (phase == "fixation")
            fm["lag_s"], fm["lag_r"] = pm.time_shift(t, fx, fy, tx, ty, lag_mask)
            if true_dwell and "page_dwell" in fm:
                e = [abs(fm["page_dwell"][k]["dwell"] - v) for k, v in true_dwell.items()]
                fm["dwell_mae_s"] = float(np.mean(e))
        res["filters"][f] = fm
        if f == PRIMARY_FILTER:
            out["_arrays"][f"{key}_x"], out["_arrays"][f"{key}_y"] = fx, fy
            out["_arrays"][f"{key}_fix"] = fix


def choose_primary(out):
    """The tracker with the better validation accuracy, else A."""
    if not out["has_truth"]:
        return "A"
    acc = {k: v["filters"][PRIMARY_FILTER]["accuracy"]["accuracy_median_deg"]
           for k, v in out["trackers"].items()}
    good = {k: a for k, a in acc.items() if np.isfinite(a)}
    return min(good, key=good.get) if good else "A"


# ---------------------------------------------------------------- outputs

def write_csvs(folder, rows, res):
    a = res["_arrays"]
    with open(os.path.join(folder, "frames.csv"), "w", newline="") as f:
        w = csv.writer(f)
        keys = ["t", "valid", "reason", "source", "eyes_closed", "dist_nose_cm", "dist_iris_cm",
                "dist_pupil_cm", "a_x", "a_y", "b_x", "b_y", "c_h", "c_v"]
        cal = [f"{k}_{c}" for k in res["trackers"] for c in ("x", "y")]
        w.writerow(keys + [c + "_cal" for c in cal] + ["phase", "target_x_cm", "target_y_cm"])
        for i, r in enumerate(rows):
            w.writerow([r[k] if not isinstance(r[k], float) else round(r[k], 4) for k in keys]
                       + [round(float(a[c][i]), 3) for c in cal]
                       + [a["phase"][i], a["tx"][i], a["ty"][i]])
    with open(os.path.join(folder, "fixations.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["start_s", "end_s", "duration_ms", "x_cm", "y_cm"])
        for q in a[f"{res['primary']}_fix"]:
            w.writerow([round(q["start"], 3), round(q["end"], 3), round(q["duration"] * 1000),
                        round(q["x"], 2), round(q["y"], 2)])


def to_json(obj):
    if isinstance(obj, dict):
        return {k: to_json(v) for k, v in obj.items() if k != "_arrays" and k != "contains"}
    if isinstance(obj, (list, tuple)):
        return [to_json(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return None if not math.isfinite(obj) else round(float(obj), 5)
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


def main():
    from analysis import render, report

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--session", help="folder from analysis.target_task")
    ap.add_argument("--video", help="any video file (no ground truth)")
    ap.add_argument("--nose-cm", type=float, help="nose length; default: from session.json")
    ap.add_argument("--participant", default=None)
    ap.add_argument("--config", default="config.txt")
    ap.add_argument("--out", default=os.path.join("outputs", "report"))
    ap.add_argument("--no-video", action="store_true", help="skip demo.mp4 (faster)")
    ap.add_argument("--detect-every", type=int, default=1,
                    help="MediaPipe every N frames, Lucas-Kanade tracking in between "
                         "(default 1 = detect every frame)")
    ap.add_argument("--name", default=None, help="output folder name (default: from input)")
    a = ap.parse_args()
    if not (a.session or a.video):
        ap.error("give --session or --video")

    config = ep.config_read(a.config)
    session = stim = aois_page = page_info = None
    if a.session:
        session, stim = load_session(a.session)
        video = os.path.join(a.session, "video.mp4")
        nose_cm = a.nose_cm or session["nose_cm"]
        participant = a.participant or session["participant"]
        name = os.path.basename(os.path.normpath(a.session))
        from pog import zone_maps
        page, labels, zones = zone_maps.load_zone_map(session["page"],
                                                      session["page"][:-4] + "zoning.png")
        aois_page = page_aois(session, labels, zones)
        page_info = {"image": page, "layout": session["page_layout_px"],
                     "screen_px": session["screen_px"]}
        times = [float(s["t"]) for s in stim]
    else:
        if a.nose_cm is None:
            ap.error("--nose-cm is required with --video")
        video, nose_cm, times = a.video, a.nose_cm, None
        participant = a.participant or "anonymous"
        name = os.path.splitext(os.path.basename(a.video))[0]

    if a.detect_every > 1 and not a.name:
        name += f"_lk{a.detect_every}"
    folder = os.path.join(a.out, a.name or name)
    os.makedirs(folder, exist_ok=True)
    t0 = time.time()
    print(f"tracking {video} ...")
    rows, fps, size = track_video(video, config, nose_cm, times, detect_every=a.detect_every)
    if stim:
        stim = stim[:len(rows)]
    print(f"analyzing {len(rows)} frames ...")
    res = analyze(rows, config, session, stim, aois_page)
    detection = ("MediaPipe on every frame" if a.detect_every <= 1 else
                 f"MediaPipe every {a.detect_every} frames + Lucas-Kanade tracking")
    res.update(participant=participant, source=video, nose_cm=nose_cm, video_fps=fps,
               frame_size=list(size), generated=time.strftime("%Y-%m-%d %H:%M"),
               tracking_seconds=round(time.time() - t0, 1), detection=detection)
    write_csvs(folder, rows, res)
    with open(os.path.join(folder, "metrics.json"), "w") as f:
        json.dump(to_json(res), f, indent=1)
    report.write_report(os.path.join(folder, "report.html"), res, aois_page, page_info)
    print(f"report -> {os.path.join(folder, 'report.html')}")
    if not a.no_video:
        print("rendering demo video ...")
        render.render_video(video, os.path.join(folder, "demo.mp4"), rows, res, aois_page,
                            page_info, fps)
        print(f"video  -> {os.path.join(folder, 'demo.mp4')}")


if __name__ == "__main__":
    main()
