"""Summarize live gaze validation runs by condition label.

    python -m landmarks.gaze_report                       # reads outputs/landmarks
    python -m landmarks.gaze_report --out-dir path/to/outputs

Reads gaze_validation.csv (written by live_gaze_vm.py, key v), groups the rows by
`label` (one label per test condition, e.g. baseline, lamp_off, glasses, head_moved),
prints a table and writes gaze_summary.csv. If gaze_frames.csv exists, its frame rate
and usable-frame share are printed too. Uses only the standard library + numpy.
"""

import argparse
import csv
import os
from collections import defaultdict

import numpy as np

SUMMARY_COLUMNS = ["label", "runs", "points", "accuracy_px_mean", "accuracy_px_median",
                   "accuracy_px_worst", "accuracy_pct_diag", "accuracy_deg_mean",
                   "precision_rms_px", "precision_rms_deg", "precision_sd_px",
                   "data_loss_pct"]


def _f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def summarize(rows):
    """Group validation rows (dicts from the CSV) by label; return summary dicts."""
    groups = defaultdict(list)
    for r in rows:
        groups[r["label"]].append(r)
    out = []
    for label, rs in groups.items():
        col = lambda k: np.array([_f(r[k]) for r in rs])
        acc, deg = col("accuracy_px"), col("accuracy_deg")
        out.append({
            "label": label,
            "runs": len({r["time"] for r in rs}),
            "points": len(rs),
            "accuracy_px_mean": round(float(acc.mean()), 1),
            "accuracy_px_median": round(float(np.median(acc)), 1),
            "accuracy_px_worst": round(float(acc.max()), 1),
            "accuracy_pct_diag": round(float(col("accuracy_pct_diag").mean()), 2),
            "accuracy_deg_mean": (round(float(np.nanmean(deg)), 2)
                                  if np.isfinite(deg).any() else ""),
            "precision_rms_px": round(float(col("precision_rms_px").mean()), 1),
            "precision_rms_deg": (round(float(np.nanmean(col("precision_rms_deg"))), 2)
                                  if np.isfinite(col("precision_rms_deg")).any() else ""),
            "precision_sd_px": round(float(col("precision_sd_px").mean()), 1),
            "data_loss_pct": round(100 * (1 - float(col("valid_frac").mean())), 1),
        })
    return out


def frame_stats(path):
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    if len(rows) < 2:
        return None
    t = np.array([_f(r["time_s"]) for r in rows])
    reasons = defaultdict(int)
    for r in rows:
        if r["valid"] != "1":
            reasons[r["reason"].split(":")[0]] += 1
    return {"frames": len(rows), "fps": (len(rows) - 1) / max(t[-1] - t[0], 1e-9),
            "usable_pct": 100 * np.mean([r["h"] != "" for r in rows]),
            "invalid_reasons": dict(reasons)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out-dir", default="outputs/landmarks")
    a = ap.parse_args()
    path = os.path.join(a.out_dir, "gaze_validation.csv")
    if not os.path.exists(path):
        raise SystemExit(f"{path} not found: run live_gaze_vm.py and press v first")
    with open(path, newline="") as fh:
        summary = summarize(list(csv.DictReader(fh)))
    out = os.path.join(a.out_dir, "gaze_summary.csv")
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=SUMMARY_COLUMNS)
        w.writeheader()
        w.writerows(summary)
    print(f"{'label':16s} runs pts  acc px (med)  %diag   deg  | prec RMS px  deg | loss %")
    for s in summary:
        print(f"{s['label']:16s} {s['runs']:4d} {s['points']:3d}  "
              f"{s['accuracy_px_mean']:6.1f} ({s['accuracy_px_median']:5.1f}) "
              f"{s['accuracy_pct_diag']:6.2f} {str(s['accuracy_deg_mean']):>5s} | "
              f"{s['precision_rms_px']:8.1f} {str(s['precision_rms_deg']):>5s} | "
              f"{s['data_loss_pct']:5.1f}")
    print(f"-> {out}")
    frames = os.path.join(a.out_dir, "gaze_frames.csv")
    if os.path.exists(frames):
        st = frame_stats(frames)
        if st:
            print(f"last frame log: {st['frames']} frames, {st['fps']:.1f} fps, usable "
                  f"{st['usable_pct']:.0f} %, invalid by reason {st['invalid_reasons']}")


if __name__ == "__main__":
    main()
