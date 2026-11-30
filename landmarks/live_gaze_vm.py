"""Live point-of-gaze demo: iris position + 9-point screen calibration (see gaze.py).

    python -m landmarks.live_gaze_vm                         # calibrate, then show the dot
    python -m landmarks.live_gaze_vm --calib outputs/landmarks/gaze_calibration.json
    python -m landmarks.live_gaze_vm --screen 1920x1080      # if full-screen size is wrong
    python -m landmarks.live_gaze_vm --screen-cm 34.5 --distance-cm 60 --label baseline

A full-screen black window is the "screen". Press SPACE and look at each dot (head still)
through 9 points; after that a big red dot shows the estimated gaze point.

Keys: SPACE/c calibrate | v validate (9 new points, reports metrics) | p camera preview
      | q or Esc quit

Outputs in --out-dir:
  gaze_calibration.json   after each calibration
  gaze_validation.csv     one row per validation point (appended; see save_validation)
  gaze_frames.csv         one row per frame, only with --log-frames
Measure the screen width in cm (visible image area) and your eye-to-screen distance to
get errors in degrees of visual angle (--screen-cm, --distance-cm).
"""

import argparse
import csv
import os
import re
import subprocess
import time

import cv2
import numpy as np

from landmarks.gaze import (Smoother, fit_error, fit_mapping, iris_ratios, load_calibration,
                            point_metrics, predict, px_to_deg, save_calibration)
from landmarks.landmarks import draw_points, make_detector
from landmarks.live_landmarks_vm import PointTracker, open_camera

WINDOW = "gaze"
CALIB_GRID = [(x, y) for y in (0.1, 0.5, 0.9) for x in (0.1, 0.5, 0.9)]
# Validation points are not used for fitting: the 4 quadrant centers, 4 edge midpoints
# between calibration points, and one off-center point.
VALID_GRID = [(0.3, 0.3), (0.7, 0.3), (0.3, 0.7), (0.7, 0.7),
              (0.5, 0.2), (0.2, 0.5), (0.8, 0.5), (0.5, 0.8), (0.6, 0.6)]
SETTLE_S = 1.0          # time to move the eyes to a new target before sampling
COLLECT_S = 1.5         # sampling time per target
MIN_SAMPLES = 8         # valid frames needed per target
MAX_COLLECT_S = 5.0     # give up on a target (and retry it) after this long
SMOOTH_ALPHA = 0.25     # EMA weight of the newest (median-filtered) estimate
SMOOTH_MEDIAN_N = 5     # running median length: removes single-frame spikes
PREVIEW_W = 240
DOT_COLORS = {"red": (0, 0, 255), "blue": (255, 80, 0)}     # BGR
FRAME_COLUMNS = ["time_s", "mode", "fps", "source", "valid", "reason", "h", "v",
                 "gaze_x", "gaze_y"]


def desktop_size():
    """Current desktop resolution from `xrandr` (works under X11 and XWayland), or None."""
    try:
        out = subprocess.run(["xrandr", "--current"], capture_output=True, text=True,
                             timeout=3).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    m = re.search(r"current (\d+) x (\d+)", out)
    return (int(m.group(1)), int(m.group(2))) if m else None


def screen_size(override):
    """Full-screen window size (w, h): `override` "WxH", else xrandr, else the window.

    WINDOW_GUI_NORMAL drops the Qt toolbar and its mouse-wheel zoom/pan, so the whole
    canvas is always shown, scaled to the window.
    """
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_GUI_NORMAL)
    cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    if override:
        w, h = (int(v) for v in override.lower().split("x"))
        return w, h
    size = desktop_size()
    if size:
        return size
    cv2.imshow(WINDOW, np.zeros((480, 640, 3), np.uint8))
    size = (0, 0)
    for _ in range(20):                       # the window manager needs a moment
        cv2.waitKey(50)
        _, _, w, h = cv2.getWindowImageRect(WINDOW)
        size = (w, h)
        if w > 640 or h > 480:
            break
    if size[0] < 320 or size[1] < 240:
        print("could not read the screen size; using 1280x720 (use --screen WxH)")
        return 1280, 720
    return size


class Sequence:
    """Walks through targets: settle, then collect samples until enough are in.

    results: one dict per finished target with "target", "samples" and "valid_frac"
    (fraction of frames in its collection window that gave a usable sample).
    """

    def __init__(self, targets_frac, size):
        w, h = size
        self.targets = [(fx * w, fy * h) for fx, fy in targets_frac]
        self.i = 0
        self.results = []
        self.retry = False
        self._restart()

    def _restart(self):
        self.samples, self.frames = [], 0
        self.t_start = time.monotonic()

    @property
    def done(self):
        return self.i >= len(self.targets)

    def target(self):
        return self.targets[self.i]

    def step(self, sample):
        """Feed one sample (or None for an unusable frame). Returns the phase name."""
        t = time.monotonic() - self.t_start
        if t < SETTLE_S:
            return "settle"
        self.frames += 1
        if sample is not None:
            self.samples.append(sample)
        enough = len(self.samples) >= MIN_SAMPLES
        if (t >= SETTLE_S + COLLECT_S and enough) or t >= SETTLE_S + MAX_COLLECT_S:
            if enough:
                self.results.append({"target": self.target(),
                                     "samples": np.array(self.samples),
                                     "valid_frac": len(self.samples) / self.frames})
                self.i += 1
                self.retry = False
            else:
                self.retry = True              # face lost: show a hint and redo this one
            self._restart()
        return "collect"


def draw_target(canvas, target, phase, t_frac, label):
    x, y = int(target[0]), int(target[1])
    if phase == "settle":                       # shrinking ring draws the eye to the dot
        r = int(10 + 30 * (1 - min(t_frac, 1.0)))
        cv2.circle(canvas, (x, y), r, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.circle(canvas, (x, y), 10, (0, 255, 255) if phase == "collect" else (255, 255, 255),
               -1, cv2.LINE_AA)
    cv2.circle(canvas, (x, y), 2, (0, 0, 0), -1)
    cv2.putText(canvas, label, (20, canvas.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (200, 200, 200), 1, cv2.LINE_AA)


def draw_gaze_dot(canvas, center, live, color_name, radius):
    """Big filled dot with a white rim at the gaze estimate; when the current frame is
    not usable, only a grey ring at the last estimate."""
    if live:
        cv2.circle(canvas, center, radius, DOT_COLORS[color_name], -1, cv2.LINE_AA)
        cv2.circle(canvas, center, radius, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.circle(canvas, center, 4, (255, 255, 255), -1, cv2.LINE_AA)
    else:
        cv2.circle(canvas, center, radius, (110, 110, 110), 3, cv2.LINE_AA)


def put_lines(canvas, lines, y0=30, color=(220, 220, 220)):
    for k, line in enumerate(lines):
        cv2.putText(canvas, line, (20, y0 + 28 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 1,
                    cv2.LINE_AA)


def add_preview(canvas, frame, points, valid, reason):
    vis = cv2.flip(draw_points(frame, points, valid, reason), 1)     # mirrored for display
    ph = int(vis.shape[0] * PREVIEW_W / vis.shape[1])
    small = cv2.resize(vis, (PREVIEW_W, ph))
    H, W = canvas.shape[:2]
    if ph < H and PREVIEW_W < W:
        canvas[H - ph:H, W - PREVIEW_W:W] = small


def save_validation(out_dir, results, size, label, px_per_cm=None, distance_cm=None):
    """Append one row per validation point to gaze_validation.csv and return a summary.

    Per point: accuracy (median sample -> target), precision (SD and successive-sample
    RMS), and the share of frames that were usable; in px, % of the screen diagonal and,
    when the screen width in cm and the viewing distance are known, in degrees.
    """
    path = os.path.join(out_dir, "gaze_validation.csv")
    new = not os.path.exists(path)
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    diag = float(np.hypot(*size))
    deg = (lambda px: px_to_deg(px, px_per_cm, distance_cm)) if px_per_cm and distance_cm \
        else (lambda px: float("nan"))
    rows = []
    with open(path, "a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["time", "label", "screen_w", "screen_h", "distance_cm",
                        "target_x", "target_y", "pred_x", "pred_y", "n_samples",
                        "valid_frac", "accuracy_px", "accuracy_pct_diag", "accuracy_deg",
                        "precision_sd_px", "precision_rms_px", "precision_rms_deg"])
        for r in results:
            m = point_metrics(r["samples"], r["target"])
            rows.append((m, r["valid_frac"]))
            w.writerow([stamp, label, size[0], size[1], distance_cm or "",
                        f"{r['target'][0]:.0f}", f"{r['target'][1]:.0f}",
                        f"{m['median'][0]:.0f}", f"{m['median'][1]:.0f}", len(r["samples"]),
                        f"{r['valid_frac']:.3f}", f"{m['accuracy_px']:.1f}",
                        f"{100 * m['accuracy_px'] / diag:.2f}", f"{deg(m['accuracy_px']):.2f}",
                        f"{m['precision_sd_px']:.1f}", f"{m['precision_rms_px']:.1f}",
                        f"{deg(m['precision_rms_px']):.2f}"])
    acc = np.array([m["accuracy_px"] for m, _ in rows])
    rms = np.array([m["precision_rms_px"] for m, _ in rows])
    loss = 1 - np.mean([v for _, v in rows])
    txt = (f"validation [{label}]: accuracy {acc.mean():.0f} px "
           f"({100 * acc.mean() / diag:.1f} % diag")
    if px_per_cm and distance_cm:
        txt += f", {deg(acc.mean()):.1f} deg"
    txt += (f"), worst {acc.max():.0f} px | precision RMS {rms.mean():.1f} px | "
            f"data loss {100 * loss:.0f} %")
    return txt


def run(args):
    if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        raise SystemExit("No display found. Run this from a terminal on the Ubuntu desktop.")
    cap, cam, frame = open_camera(args.camera, args.width, args.height)
    tracker = PointTracker(make_detector(), detect_every=args.detect_every)
    os.makedirs(args.out_dir, exist_ok=True)
    size = screen_size(args.screen)
    W, H = size
    px_per_cm = W / args.screen_cm if args.screen_cm else None
    print(f"camera {cam}: {frame.shape[1]}x{frame.shape[0]}, screen {W}x{H}")

    coeffs = None
    if args.calib:
        coeffs, calib_size = load_calibration(args.calib)
        if tuple(calib_size) != tuple(size):
            print(f"warning: calibration was for {calib_size}, screen is {size}")
    mode = "track" if coeffs is not None else "idle"
    seq, smoother, message = None, Smoother(SMOOTH_ALPHA, SMOOTH_MEDIAN_N), ""
    preview, last_dot = True, None
    fps, t0 = 0.0, time.monotonic()
    last = t0
    n_frames, n_usable = 0, 0

    log_fh = log = None
    if args.log_frames:
        log_fh = open(os.path.join(args.out_dir, "gaze_frames.csv"), "w", newline="")
        log = csv.DictWriter(log_fh, fieldnames=FRAME_COLUMNS)
        log.writeheader()

    try:
        while True:
            if frame is None:
                ok, frame = cap.read()
                if not ok or frame is None:
                    print("camera stopped delivering frames")
                    break
            now = time.monotonic()
            if now > last:
                fps = 1 / (now - last) if fps == 0 else 0.9 * fps + 0.1 / (now - last)
            last = now

            points, source, valid, reason = tracker.update(frame)
            ratios = iris_ratios(points) if valid else None
            gaze = predict(coeffs, *ratios) if (coeffs is not None and ratios) else None
            n_frames += 1
            n_usable += ratios is not None
            canvas = np.zeros((H, W, 3), np.uint8)

            if mode == "idle":
                put_lines(canvas, ["Point-of-gaze calibration",
                                   "Sit as you will during the demo and keep your head still.",
                                   "Press SPACE, then look at each dot until it moves on.",
                                   "q / Esc quits."] + ([message] if message else []))
            elif mode in ("calib", "validate"):
                phase = seq.step(ratios if mode == "calib" else gaze)
                if seq.done:
                    if mode == "calib":
                        r = [np.median(x["samples"], axis=0) for x in seq.results]
                        t = [x["target"] for x in seq.results]
                        coeffs = fit_mapping(r, t, order=args.model_order)
                        err = fit_error(coeffs, r, t)
                        path = os.path.join(args.out_dir, "gaze_calibration.json")
                        save_calibration(path, coeffs, size, r, t)
                        message = (f"calibrated ({'linear' if args.model_order == 1 else 'quadratic'}): "
                                   f"fit error mean {err.mean():.0f} px, max {err.max():.0f} px"
                                   f"  (saved {path})")
                        if err.mean() > 0.08 * np.hypot(W, H):
                            message += "  - high: keep head still and recalibrate (c)"
                    else:
                        message = save_validation(args.out_dir, seq.results, size, args.label,
                                                  px_per_cm, args.distance_cm)
                    print(message)
                    smoother.reset()
                    mode = "track"
                else:
                    t_frac = (time.monotonic() - seq.t_start) / SETTLE_S
                    label = (f"{'calibration' if mode == 'calib' else 'validation'} "
                             f"point {seq.i + 1}/{len(seq.targets)}")
                    if seq.retry or not valid:
                        label += f"   face not usable ({reason}) - keep looking at the dot"
                    draw_target(canvas, seq.target(), phase, t_frac, label)
            if mode == "track":
                for fx, fy in CALIB_GRID:                     # faint reference marks
                    cv2.drawMarker(canvas, (int(fx * W), int(fy * H)), (60, 60, 60),
                                   cv2.MARKER_CROSS, 20, 1)
                if gaze is not None:
                    p = smoother.update(gaze)
                    last_dot = (int(np.clip(p[0], 0, W - 1)), int(np.clip(p[1], 0, H - 1)))
                if last_dot is not None:
                    draw_gaze_dot(canvas, last_dot, gaze is not None, args.dot_color,
                                  args.dot_radius)
                status = (f"{fps:4.1f} fps | {source} | "
                          + ("valid" if valid else f"invalid: {reason}")
                          + (f" | h {ratios[0]:.3f} v {ratios[1]:+.3f}" if ratios else ""))
                put_lines(canvas, [status, message,
                                   "c recalibrate | v validate | p preview | q quit"])

            if log is not None:
                log.writerow({"time_s": f"{now - t0:.3f}", "mode": mode, "fps": f"{fps:.1f}",
                              "source": source, "valid": int(valid), "reason": reason,
                              "h": f"{ratios[0]:.4f}" if ratios else "",
                              "v": f"{ratios[1]:.4f}" if ratios else "",
                              "gaze_x": f"{gaze[0]:.1f}" if gaze is not None else "",
                              "gaze_y": f"{gaze[1]:.1f}" if gaze is not None else ""})
            if preview:
                add_preview(canvas, frame, points, valid, reason)
            cv2.imshow(WINDOW, canvas)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key in (ord(" "), ord("c")) and mode in ("idle", "track"):
                mode, seq, message = "calib", Sequence(CALIB_GRID, size), ""
            elif key == ord("v") and mode == "track" and coeffs is not None:
                mode, seq = "validate", Sequence(VALID_GRID, size)
            elif key == ord("p"):
                preview = not preview
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            frame = None
    finally:
        cap.release()
        if log_fh is not None:
            log_fh.close()
        cv2.destroyAllWindows()
    elapsed = max(time.monotonic() - t0, 1e-9)
    print(f"{n_frames} frames in {elapsed:.0f} s ({n_frames / elapsed:.1f} fps), "
          f"usable {100 * n_usable / max(n_frames, 1):.0f} %")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--camera", type=int, default=None)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--screen", default=None, help="screen size WxH if auto-detection fails")
    ap.add_argument("--screen-cm", type=float, default=None,
                    help="visible width of the screen/window in cm (for degrees)")
    ap.add_argument("--distance-cm", type=float, default=None,
                    help="eye-to-screen distance in cm (for degrees)")
    ap.add_argument("--label", default="default",
                    help="condition name stored with validation rows, e.g. lamp_off")
    ap.add_argument("--calib", default=None, help="load a saved gaze_calibration.json")
    ap.add_argument("--log-frames", action="store_true",
                    help="write gaze_frames.csv with one row per frame")
    ap.add_argument("--out-dir", default="outputs/landmarks")
    ap.add_argument("--model-order", type=int, choices=(1, 2), default=1,
                    help="calibration mapping: 1 linear (default, robust), 2 quadratic")
    ap.add_argument("--detect-every", type=int, default=1,
                    help="run MediaPipe every N frames (1 = every frame, most accurate; "
                         "larger = faster, LK tracking in between)")
    ap.add_argument("--dot-color", choices=sorted(DOT_COLORS), default="red")
    ap.add_argument("--dot-radius", type=int, default=40, help="gaze dot radius in px")
    run(ap.parse_args())


if __name__ == "__main__":
    main()
