"""Record a gaze session with known ground truth (run from the repo root).

    python -m analysis.target_task --participant P01 --nose-cm 5.0

Shows, full screen, while recording the webcam:
  1. calibration  9 dots (10/50/90 % grid), 2 s each        -> fits each tracker
  2. fixations    12 dots at random places, held 0.6-2.0 s  -> true fixation durations,
                                                               target onsets (latency),
                                                               accuracy / precision
  3. choice       two pictures; after 1 s a word names one   -> preferential looking:
                  ("Look at the STAR!"), 2.5 s per trial        share of looking at the
                  (looking-while-listening, as in              named picture, reaction time
                  word-learning studies)
  4. reading      a worksheet page (pog/pages/doc2.png); its zones are highlighted one
                  at a time for known durations              -> true dwell time per zone
Sit at your normal distance, keep the head roughly still and follow the dot / the named
picture / the highlighted box with your eyes. ~100 s. q = stop early (data is still saved).

Writes sessions/<participant>_<date_time>/
    video.mp4       the webcam recording (analyze it with analysis.analyze_video)
    stimulus.csv    one row per recorded frame: t, phase, target (cm), zone, onset,
                    distractor (cm), cue word
    session.json    screen size, page layout, nose length, settings
Screen size in cm comes from config.txt (James's setup.py); the resolution is read from
the system, or pass --screen-px 1920x1080.
"""

import argparse
import csv
import json
import os
import random
import time
from datetime import datetime

import cv2
import numpy as np

import eyeposition as ep
from pog import zone_maps

CAL_GRID = (0.1, 0.5, 0.9)
CAL_SECONDS = 2.0
FIX_COUNT = 12
FIX_HOLDS = (0.6, 0.8, 1.0, 1.5, 2.0)
READ_HOLDS = (1.5, 2.0, 2.5, 3.0)
INTRO_SECONDS = 3.0
DOT_RADIUS = 14
CHOICE_TRIALS = 8
CHOICE_PREVIEW_S = 1.0         # both pictures, no word yet
CHOICE_CUE_S = 2.5             # after the word
CHOICE_CENTERS = ((0.25, 0.55), (0.75, 0.55))   # left / right picture centers (fractions)
CHOICE_BOX = (0.30, 0.48)      # picture AOI size (fraction of screen width, height)
PICTURES = {"STAR": (0, 200, 255), "CIRCLE": (230, 120, 40), "TRIANGLE": (60, 180, 75),
            "SQUARE": (180, 60, 200), "HEART": (60, 60, 230), "DIAMOND": (200, 200, 40)}


def build_schedule(n_zones, seed=0):
    """The whole session as a list of segments {phase, start, end, target, zone}.
    target = (x, y) as fractions of the screen, or None; zone = 1-based zone or None."""
    rng = random.Random(seed)
    segs, t = [], 0.0

    def add(phase, secs, target=None, zone=None, **extra):
        nonlocal t
        segs.append({"phase": phase, "start": t, "end": t + secs, "target": target,
                     "zone": zone, **extra})
        t += secs

    add("intro", INTRO_SECONDS, text="Keep your head still and follow the dot with your eyes")
    for fy in CAL_GRID:
        for fx in CAL_GRID:
            add("calibration", CAL_SECONDS, (fx, fy))
    add("intro", 1.5)
    prev = (0.5, 0.5)
    holds = [FIX_HOLDS[i % len(FIX_HOLDS)] for i in range(FIX_COUNT)]
    rng.shuffle(holds)
    for hold in holds:
        while True:                      # next dot at least 25 % of the screen away
            p = (rng.uniform(0.1, 0.9), rng.uniform(0.1, 0.9))
            if np.hypot(p[0] - prev[0], p[1] - prev[1]) > 0.25:
                break
        add("fixation", hold, p)
        prev = p
    add("intro", 2.0, text="Look at the picture that is named")
    sides = [0, 1] * (CHOICE_TRIALS // 2)
    rng.shuffle(sides)
    names = list(PICTURES)
    for side in sides:
        pair = rng.sample(names, 2)                 # pair[0] is the named one
        left, right = (pair[0], pair[1]) if side == 0 else (pair[1], pair[0])
        add("choice_preview", CHOICE_PREVIEW_S, left=left, right=right)
        add("choice", CHOICE_CUE_S, CHOICE_CENTERS[side], left=left, right=right,
            cue=pair[0], distractor=CHOICE_CENTERS[1 - side])
    add("intro", 1.5, text="Look at the highlighted box")
    for k in range(1, n_zones + 1):
        add("reading", READ_HOLDS[(k - 1) % len(READ_HOLDS)], zone=k)
    return segs


def page_layout(page_shape, screen_px, margin_px=40):
    """Fit the page in the screen, centered: (scale, offset_x, offset_y) in screen px."""
    ph, pw = page_shape[:2]
    sw, sh = screen_px
    scale = min((sh - 2 * margin_px) / ph, (sw - 2 * margin_px) / pw)
    return scale, int((sw - pw * scale) / 2), int((sh - ph * scale) / 2)


def screen_resolution():
    try:
        import tkinter
        root = tkinter.Tk()
        size = root.winfo_screenwidth(), root.winfo_screenheight()
        root.destroy()
        return size
    except Exception:
        return 1920, 1080


def draw(seg, screen_px, page, layout, zone_list, label_image):
    """The stimulus image for one segment."""
    sw, sh = screen_px
    if seg["phase"] == "reading":
        canvas = np.full((sh, sw, 3), 255, np.uint8)
        scale, ox, oy = layout
        drawn = cv2.resize(page, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        canvas[oy:oy + drawn.shape[0], ox:ox + drawn.shape[1]] = drawn
        outline = np.array(zone_list[seg["zone"] - 1]["outline"], np.float32) * scale + (ox, oy)
        cv2.polylines(canvas, [outline.astype(np.int32)], True, (0, 170, 255), 6)
        return canvas
    canvas = np.full((sh, sw, 3), 40, np.uint8)
    if seg["phase"] in ("choice_preview", "choice"):
        for name, (fx, fy) in zip((seg["left"], seg["right"]), CHOICE_CENTERS):
            draw_picture(canvas, name, (int(fx * sw), int(fy * sh)), int(0.16 * sh))
        if seg["phase"] == "choice":
            text = f"Look at the {seg['cue']}!"
            (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.6, 3)
            cv2.putText(canvas, text, ((sw - tw) // 2, int(0.14 * sh)),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.6, (255, 255, 255), 3, cv2.LINE_AA)
        return canvas
    if seg["target"] is None:
        text = seg.get("text", "")
        (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.2, 2)
        cv2.putText(canvas, text, ((sw - tw) // 2, sh // 2), cv2.FONT_HERSHEY_SIMPLEX, 1.2,
                    (230, 230, 230), 2, cv2.LINE_AA)
        return canvas
    x, y = int(seg["target"][0] * sw), int(seg["target"][1] * sh)
    cv2.circle(canvas, (x, y), DOT_RADIUS, (255, 255, 255), -1)
    cv2.circle(canvas, (x, y), 3, (0, 0, 0), -1)
    return canvas


def draw_picture(canvas, name, center, radius):
    """A simple colored shape standing for a named picture (no image files needed)."""
    cx, cy = center
    color = PICTURES[name]
    r = radius
    if name == "CIRCLE":
        cv2.circle(canvas, (cx, cy), r, color, -1, cv2.LINE_AA)
        return
    if name == "SQUARE":
        cv2.rectangle(canvas, (cx - r, cy - r), (cx + r, cy + r), color, -1)
        return
    if name == "STAR":
        ang = np.radians(np.arange(10) * 36 - 90)
        rad = np.where(np.arange(10) % 2 == 0, r, r * 0.45)
        pts = np.stack([cx + rad * np.cos(ang), cy + rad * np.sin(ang)], 1)
    elif name == "TRIANGLE":
        pts = np.array([(cx, cy - r), (cx + r, cy + 0.8 * r), (cx - r, cy + 0.8 * r)])
    elif name == "DIAMOND":
        pts = np.array([(cx, cy - r), (cx + 0.75 * r, cy), (cx, cy + r), (cx - 0.75 * r, cy)])
    else:                                            # HEART
        a = np.linspace(0, 2 * np.pi, 60)
        pts = np.stack([cx + r * 0.06 * 16 * np.sin(a) ** 3,
                        cy - r * 0.06 * (13 * np.cos(a) - 5 * np.cos(2 * a)
                                         - 2 * np.cos(3 * a) - np.cos(4 * a))], 1)
    cv2.fillPoly(canvas, [pts.astype(np.int32)], color, cv2.LINE_AA)


def zone_center_frac(zone, layout, screen_px, label_image):
    """The zone's most interior pixel (farthest from its border) as screen fractions.
    Not the bounding-box center: for a box with another box inside it, that center
    lies in the inner zone."""
    mask = (label_image == zone["zone"]).astype(np.uint8)
    dist = cv2.distanceTransform(np.pad(mask, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    y, x = np.unravel_index(int(np.argmax(dist)), dist.shape)
    scale, ox, oy = layout
    return (ox + (x + 0.5) * scale) / screen_px[0], (oy + (y + 0.5) * scale) / screen_px[1]


def run(camera, participant, nose_cm, config_path, page_path, screen_px, out_root,
        show=True, seed=0):
    config = ep.config_read(config_path)
    screen_cm = (ep.setting(config, "screen length"), ep.setting(config, "screen height"))
    page, label_image, zone_list = zone_maps.load_zone_map(
        page_path, page_path[:-4] + "zoning.png")
    layout = page_layout(page.shape, screen_px)
    schedule = build_schedule(len(zone_list), seed)

    cam = cv2.VideoCapture(camera)
    if not cam.isOpened():
        raise SystemExit(f"could not open camera {camera!r}")
    ok, frame = cam.read()
    if not ok:
        raise SystemExit("camera gave no frame")
    folder = os.path.join(out_root, f"{participant}_{datetime.now():%Y%m%d_%H%M%S}")
    os.makedirs(folder, exist_ok=True)
    fps = cam.get(cv2.CAP_PROP_FPS) or 30.0
    writer = cv2.VideoWriter(os.path.join(folder, "video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                             fps if 5 < fps < 121 else 30.0, (frame.shape[1], frame.shape[0]))
    if show:
        cv2.namedWindow("target task", cv2.WINDOW_NORMAL)
        cv2.setWindowProperty("target task", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    rows, seg_index, start = [], -1, time.time()
    is_file = isinstance(camera, str) and not camera.isdigit()
    frame_t = 0.0
    while True:
        elapsed = frame_t if is_file else time.time() - start
        idx = next((i for i, s in enumerate(schedule) if s["start"] <= elapsed < s["end"]), None)
        if idx is None:
            break
        seg = schedule[idx]
        if show:
            cv2.imshow("target task", draw(seg, screen_px, page, layout, zone_list, label_image))
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        ok, frame = cam.read()
        if not ok:
            break
        t = frame_t if is_file else time.time() - start
        frame_t += 1.0 / fps
        writer.write(frame)
        target = seg["target"]
        if seg["phase"] == "reading":
            target = zone_center_frac(zone_list[seg["zone"] - 1], layout, screen_px, label_image)
        dis = seg.get("distractor")
        rows.append([len(rows), round(t, 4), seg["phase"],
                     "" if target is None else round(target[0] * screen_cm[0], 3),
                     "" if target is None else round(target[1] * screen_cm[1], 3),
                     seg["zone"] or "", int(idx != seg_index),
                     "" if dis is None else round(dis[0] * screen_cm[0], 3),
                     "" if dis is None else round(dis[1] * screen_cm[1], 3),
                     seg.get("cue", "")])
        seg_index = idx

    cam.release()
    writer.release()
    cv2.destroyAllWindows()
    with open(os.path.join(folder, "stimulus.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "t", "phase", "target_x_cm", "target_y_cm", "zone", "onset",
                    "distractor_x_cm", "distractor_y_cm", "cue"])
        w.writerows(rows)
    with open(os.path.join(folder, "session.json"), "w") as f:
        json.dump({"participant": participant, "recorded": datetime.now().isoformat(timespec="seconds"),
                   "nose_cm": nose_cm, "screen_px": list(screen_px), "screen_cm": list(screen_cm),
                   "page": page_path, "page_layout_px": list(layout), "seed": seed,
                   "camera_fps": fps, "frames": len(rows),
                   "choice_box_cm": [CHOICE_BOX[0] * screen_cm[0], CHOICE_BOX[1] * screen_cm[1]],
                   "schedule": schedule}, f, indent=1)
    print(f"saved {len(rows)} frames -> {folder}")
    return folder


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--participant", default="P01")
    ap.add_argument("--nose-cm", type=float, required=True, help="your nose length (cm)")
    ap.add_argument("--camera", default="0", help="camera index, or a video file (testing)")
    ap.add_argument("--config", default="config.txt")
    ap.add_argument("--page", default=os.path.join("pog", "pages", "doc2.png"))
    ap.add_argument("--screen-px", default=None, help="e.g. 1920x1080 (default: detected)")
    ap.add_argument("--out", default="sessions")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    screen_px = tuple(int(v) for v in a.screen_px.lower().split("x")) if a.screen_px \
        else screen_resolution()
    camera = int(a.camera) if a.camera.isdigit() else a.camera
    run(camera, a.participant, a.nose_cm, a.config, a.page, screen_px, a.out, seed=a.seed)


if __name__ == "__main__":
    main()
