"""Run key-point detection + Lucas-Kanade tracking on a video file or webcam.

    python -m landmarks.process_video --input clip.mp4 --out-csv outputs/landmarks/clip.csv
    python -m landmarks.process_video --input 0 --show          # webcam 0

MediaPipe detection runs on the first frame, every DETECT_EVERY_N frames, and whenever
tracking fails (LK status flag), drifts (forward-backward error too large), or yields
an invalid frame. Between detections the 7 key points are tracked with
cv2.calcOpticalFlowPyrLK and the face box is shifted by their median motion.
"""

import argparse
import csv
import math
import os
import time

import cv2
import numpy as np

from landmarks.landmarks import (KEYPOINT_NAMES, check_validity, detect_landmarks,
                                 draw_points, key_points, make_detector, select_face,
                                 tilt_angle)

DETECT_EVERY_N = 10            # force a fresh MediaPipe detection every N frames
LK_WIN_SIZE = (21, 21)
LK_MAX_LEVEL = 3
LK_CRITERIA = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01)
# Drift: re-detect when the forward-backward LK error of any point exceeds this
# fraction of the inter-iris distance.
LK_MAX_FB_ERROR_FRAC = 0.05

CSV_COLUMNS = (["frame", "timestamp_s", "face_found",
                "box_x0", "box_y0", "box_x1", "box_y1"]
               + [f"{n}_{c}" for n in KEYPOINT_NAMES for c in ("x", "y")]
               + ["tilt_deg", "valid", "reason", "source"])


def track_points(prev_gray, gray, prev_points):
    """Track key points with pyramidal LK. Returns (points, ok)."""
    p0 = np.array([prev_points[n] for n in KEYPOINT_NAMES], np.float32).reshape(-1, 1, 2)
    lk = dict(winSize=LK_WIN_SIZE, maxLevel=LK_MAX_LEVEL, criteria=LK_CRITERIA)
    p1, st1, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, p0, None, **lk)
    if p1 is None or not st1.all():
        return None, False
    p0b, st2, _ = cv2.calcOpticalFlowPyrLK(gray, prev_gray, p1, None, **lk)
    if p0b is None or not st2.all():
        return None, False
    fb_err = np.linalg.norm((p0 - p0b).reshape(-1, 2), axis=1)
    eye_dist = math.dist(prev_points["right_iris"], prev_points["left_iris"])
    if fb_err.max() > LK_MAX_FB_ERROR_FRAC * max(eye_dist, 1.0):
        return None, False
    p1 = p1.reshape(-1, 2).astype(np.float64)
    points = {n: (float(x), float(y)) for n, (x, y) in zip(KEYPOINT_NAMES, p1)}
    dx, dy = np.median(p1 - p0.reshape(-1, 2), axis=0)
    x0, y0, x1, y1 = prev_points["face_box"]
    points["face_box"] = (x0 + dx, y0 + dy, x1 + dx, y1 + dy)
    return points, True


def detect_points(frame, detector, previous_box):
    faces = detect_landmarks(frame, detector)
    face = select_face(faces, previous_box, (frame.shape[1], frame.shape[0]))
    return None if face is None else key_points(face)


def csv_row(frame_idx, ts, points, valid, reason, source):
    row = {"frame": frame_idx, "timestamp_s": f"{ts:.4f}", "face_found": int(points is not None),
           "valid": int(valid), "reason": reason, "source": source}
    if points is not None:
        for c, v in zip(("box_x0", "box_y0", "box_x1", "box_y1"), points["face_box"]):
            row[c] = f"{v:.2f}"
        for n in KEYPOINT_NAMES:
            row[f"{n}_x"], row[f"{n}_y"] = (f"{v:.2f}" for v in points[n])
        row["tilt_deg"] = f"{tilt_angle(points):.3f}"
    return row


def process(source, out_csv, out_video=None, show=False, max_frames=None):
    is_webcam = source.isdigit()
    cap = cv2.VideoCapture(int(source) if is_webcam else source)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video source {source!r}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    detector = make_detector()
    writer = None
    os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)

    prev_gray, prev_points, since_detect = None, None, 0
    t0 = time.monotonic()
    counts = {"detect": 0, "track": 0, "none": 0, "valid": 0}
    frame_idx = 0
    with open(out_csv, "w", newline="") as fh:
        out = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        out.writeheader()
        while max_frames is None or frame_idx < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            ts = time.monotonic() - t0 if is_webcam else frame_idx / fps
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            size = (frame.shape[1], frame.shape[0])

            points, source_kind = None, "none"
            if prev_points is not None and since_detect < DETECT_EVERY_N:
                points, tracked = track_points(prev_gray, gray, prev_points)
                if tracked and check_validity(points, prev_points, size)[0]:
                    source_kind = "track"
                    since_detect += 1
                else:
                    points = None
            if source_kind == "none":
                prev_box = prev_points["face_box"] if prev_points else None
                points = detect_points(frame, detector, prev_box)
                since_detect = 1
                if points is not None:
                    source_kind = "detect"

            valid, reason = check_validity(points, prev_points, size)
            out.writerow(csv_row(frame_idx, ts, points, valid, reason, source_kind))
            counts[source_kind] += 1
            counts["valid"] += valid

            if out_video or show:
                vis = draw_points(frame, points, valid, reason)
                if out_video:
                    if writer is None:
                        writer = cv2.VideoWriter(out_video, cv2.VideoWriter_fourcc(*"mp4v"),
                                                 fps, size)
                    writer.write(vis)
                if show:
                    cv2.imshow("landmarks (q to quit)", vis)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

            # An invalid frame forces detection on the next frame.
            prev_points = points if valid else None
            prev_gray = gray
            frame_idx += 1

    cap.release()
    if writer is not None:
        writer.release()
    if show:
        cv2.destroyAllWindows()
    print(f"{frame_idx} frames -> {out_csv}  "
          f"(detect {counts['detect']}, track {counts['track']}, no face {counts['none']}, "
          f"valid {counts['valid']})")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--input", required=True, help="video file path, or webcam index (e.g. 0)")
    ap.add_argument("--out-csv", default="outputs/landmarks/video_points.csv")
    ap.add_argument("--out-video", default=None, help="optional annotated .mp4 output")
    ap.add_argument("--show", action="store_true", help="display frames while processing")
    ap.add_argument("--max-frames", type=int, default=None)
    a = ap.parse_args()
    process(a.input, a.out_csv, a.out_video, a.show, a.max_frames)


if __name__ == "__main__":
    main()
