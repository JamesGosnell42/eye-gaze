"""Live webcam key points on Linux (e.g. the Ubuntu VMware VM).

    python -m landmarks.live_landmarks_vm                      # first working camera
    python -m landmarks.live_landmarks_vm --camera 2 --width 1280 --height 720
    python -m landmarks.live_landmarks_vm --out-csv outputs/landmarks/live.csv

Uses the same MediaPipe detection + Lucas-Kanade tracking as process_video.py (it
imports its functions), and adds what a VM webcam needs: probing /dev/video* for a
camera that actually delivers frames, an FPS / tilt / source status bar, an optional
mirrored (selfie) view, and a snapshot key.

Processing always runs on the UN-mirrored frame, so "left"/"right" stay the subject's
(see landmarks.py). Only the displayed image is mirrored.

Keys: q or Esc quit | m toggle mirror | d force a fresh detection | s save snapshot
"""

import argparse
import csv
import glob
import os
import time

import cv2

from landmarks.landmarks import check_validity, draw_points, make_detector, tilt_angle
from landmarks.process_video import (CSV_COLUMNS, DETECT_EVERY_N, csv_row, detect_points,
                                     track_points)

WINDOW = "live landmarks  (q quit | m mirror | d detect | s snapshot)"
STATUS_BAR_H = 48
FPS_SMOOTHING = 0.9            # exponential moving average weight for the FPS readout


def camera_candidates(index):
    """Camera indices to try: the requested one, else every /dev/videoN (sorted)."""
    if index is not None:
        return [index]
    found = sorted(int(p[len("/dev/video"):]) for p in glob.glob("/dev/video*")
                   if p[len("/dev/video"):].isdigit())
    return found or [0]


def open_camera(index, width, height):
    """Open the first camera that returns a frame. Returns (cap, index, first_frame)."""
    tried = []
    for i in camera_candidates(index):
        tried.append(i)
        cap = cv2.VideoCapture(i, cv2.CAP_V4L2)
        if not cap.isOpened():
            cap.release()
            continue
        # MJPG lets USB webcams deliver higher resolutions at usable frame rates; a
        # camera that does not support it simply ignores the request.
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)       # keep latency low: newest frame only
        for _ in range(5):                        # some cameras need a few frames to start
            ok, frame = cap.read()
            if ok and frame is not None:
                return cap, i, frame
        cap.release()
    raise SystemExit(
        f"No working camera found (tried {tried}).\n"
        "In VMware: VM > Removable Devices > <your camera> > Connect (Disconnect from host),\n"
        "then check that `ls /dev/video*` lists a device. If the camera is listed but gives\n"
        "no frames, set VM > Settings > USB Controller > USB compatibility to USB 3.1.")


class PointTracker:
    """Per-frame key points with the same detect / track policy as
    process_video.process(): MediaPipe on the first frame and every DETECT_EVERY_N
    frames, Lucas-Kanade tracking in between, re-detection after any failure.
    detect_every=1 runs MediaPipe on every frame (no tracking): slower, but the iris
    position comes from the model each frame, which gaze estimation needs."""

    def __init__(self, detector, detect_every=DETECT_EVERY_N):
        self.detector = detector
        self.detect_every = detect_every
        self.prev_gray = self.prev_points = None
        self.since_detect = 0
        self.force_detect = False

    def update(self, frame):
        """Return (points, source, valid, reason) for one BGR frame (un-mirrored)."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        size = (frame.shape[1], frame.shape[0])
        points, source = None, "none"
        if (self.prev_points is not None and self.since_detect < self.detect_every
                and not self.force_detect):
            points, tracked = track_points(self.prev_gray, gray, self.prev_points)
            if tracked and check_validity(points, self.prev_points, size, gray)[0]:
                source = "track"
                self.since_detect += 1
            else:
                points = None
        if source == "none":
            prev_box = self.prev_points["face_box"] if self.prev_points else None
            points = detect_points(frame, self.detector, prev_box)
            self.since_detect, self.force_detect = 1, False
            if points is not None:
                source = "detect"
        valid, reason = check_validity(points, self.prev_points, size, gray)
        self.prev_points = points if valid else None    # invalid frame -> detect next time
        self.prev_gray = gray
        return points, source, valid, reason


def draw_status(vis, valid, reason, fps, source, points, cam, mirror):
    """Draw a status bar over the top of the displayed frame (after any mirroring, so
    the text reads normally). It also covers draw_points' own label."""
    h, w = vis.shape[:2]
    cv2.rectangle(vis, (0, 0), (w, STATUS_BAR_H), (0, 0, 0), -1)
    color = (0, 200, 0) if valid else (0, 0, 255)
    cv2.putText(vis, "valid" if valid else f"invalid: {reason}", (10, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
    tilt = tilt_angle(points) if points is not None else None
    tilt_txt = "--" if tilt is None else f"{tilt:+.1f} deg"
    info = (f"{fps:4.1f} fps | {source:6s} | tilt {tilt_txt} | cam {cam} {w}x{h} | "
            f"mirror {'on' if mirror else 'off'}")
    cv2.putText(vis, info, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 230), 1,
                cv2.LINE_AA)
    return vis


def run(camera, width, height, mirror, out_csv, out_dir):
    if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        raise SystemExit("No display found. Run this from a terminal on the Ubuntu desktop, "
                         "not over plain SSH.")
    cap, cam, frame = open_camera(camera, width, height)
    print(f"camera {cam}: {frame.shape[1]}x{frame.shape[0]}")
    detector = make_detector()
    os.makedirs(out_dir, exist_ok=True)

    fh = writer = None
    if out_csv:
        os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)
        fh = open(out_csv, "w", newline="")
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        writer.writeheader()

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    tracker = PointTracker(detector)
    counts = {"detect": 0, "track": 0, "none": 0, "valid": 0}
    t0 = last = time.monotonic()
    fps, n = 0.0, 0
    try:
        while True:
            if frame is None:
                ok, frame = cap.read()
                if not ok or frame is None:
                    print("camera stopped delivering frames")
                    break
            now = time.monotonic()
            dt = now - last
            last = now
            if dt > 0:
                fps = 1.0 / dt if fps == 0 else FPS_SMOOTHING * fps + (1 - FPS_SMOOTHING) / dt

            points, source, valid, reason = tracker.update(frame)
            counts[source] += 1
            counts["valid"] += valid
            if writer is not None:
                writer.writerow(csv_row(n, now - t0, points, valid, reason, source))

            vis = draw_points(frame, points, valid, reason)
            if mirror:
                vis = cv2.flip(vis, 1)
            draw_status(vis, valid, reason, fps, source, points, cam, mirror)
            cv2.imshow(WINDOW, vis)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("m"):
                mirror = not mirror
            elif key == ord("d"):
                tracker.force_detect = True
            elif key == ord("s"):
                path = os.path.join(out_dir, time.strftime("live_snapshot_%Y%m%d_%H%M%S.jpg"))
                cv2.imwrite(path, vis)
                print(f"saved {path}")
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:   # window closed
                break

            frame = None
            n += 1
    finally:
        cap.release()
        if fh is not None:
            fh.close()
        cv2.destroyAllWindows()

    elapsed = max(time.monotonic() - t0, 1e-9)
    print(f"{n} frames in {elapsed:.1f} s ({n / elapsed:.1f} fps average): "
          f"detect {counts['detect']}, track {counts['track']}, no face {counts['none']}, "
          f"valid {counts['valid']}" + (f" -> {out_csv}" if out_csv else ""))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--camera", type=int, default=None,
                    help="camera index N for /dev/videoN (default: first one that works)")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--no-mirror", action="store_true",
                    help="show the raw camera image instead of a mirrored (selfie) view")
    ap.add_argument("--out-csv", default=None,
                    help="optional per-frame CSV (same columns as process_video.py)")
    ap.add_argument("--out-dir", default="outputs/landmarks", help="where snapshots go")
    a = ap.parse_args()
    run(a.camera, a.width, a.height, not a.no_mirror, a.out_csv, a.out_dir)


if __name__ == "__main__":
    main()
