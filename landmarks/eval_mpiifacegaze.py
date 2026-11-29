"""Evaluate MediaPipe key points on MPIIFaceGaze.

    python -m landmarks.eval_mpiifacegaze --data-root PATH/TO/MPIIFaceGaze
        [--max-per-participant 200] [--haar-dir ..] [--workers 8]

Steps
1. Order check: the dataset readme says fields 4-15 are "four eye corners and two
   mouth corners" without giving the order. On a fixed random sample we confirm that
   MediaPipe corners 33, 133, 362, 263 are each nearest to annotation slots 0, 1, 2, 3
   (subject's right-outer, right-inner, left-inner, left-outer). If that holds for fewer
   than ORDER_CHECK_MIN_AGREEMENT of the images, the script stops.
2. For every image and every size (native, then eye width ~40/30/20/10 px): detection
   rate, validity, eye-corner pixel error (mean of the 4 corners) and the same error
   divided by the annotated inter-eye distance.
   NOTE: the annotated corners come from MPI's automatic detector, not human labels, so
   "error" here is disagreement between two detectors.
3. Optional Haar face+eye cascade detection rates at the same sizes (--haar-dir).
4. About 20 annotated sample images.

Outputs go to outputs/landmarks/ (see README.md).
"""

import argparse
import csv
import math
import os
import random
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from landmarks import landmarks as L

SEED = 0
TARGET_EYE_WIDTHS = [None, 40, 30, 20, 10]   # None = native resolution
CORNER_NAMES = ["right_eye_outer", "right_eye_inner", "left_eye_inner", "left_eye_outer"]
ORDER_CHECK_SAMPLE = 300
ORDER_CHECK_MIN_AGREEMENT = 0.95
N_SAMPLES = {"native_ok": 8, "failure": 4, "downscaled": 8}

# ---------------------------------------------------------------- data


def load_annotations(data_root, max_per_participant=None):
    """Return a list of dicts: participant, rel_path, corners (4,2), mouth (2,2)."""
    rng = random.Random(SEED)
    items = []
    for pid in sorted(d for d in os.listdir(data_root) if d.startswith("p") and d[1:].isdigit()):
        with open(os.path.join(data_root, pid, f"{pid}.txt")) as fh:
            rows = [ln.split() for ln in fh if ln.strip()]
        bad = [r for r in rows if len(r) != 28]
        if bad:
            raise SystemExit(f"{pid}.txt: {len(bad)} lines without 28 fields; format differs")
        if max_per_participant and len(rows) > max_per_participant:
            rows = sorted(rng.sample(rows, max_per_participant), key=lambda r: r[0])
        for r in rows:
            lm = np.array(r[3:15], float).reshape(6, 2)
            items.append({"participant": pid, "rel_path": r[0],
                          "path": os.path.join(data_root, pid, r[0]),
                          "corners": lm[:4], "mouth": lm[4:]})
    return items


def eye_geometry(corners):
    """(mean eye width, inter-eye distance) from annotated corners."""
    width = (np.linalg.norm(corners[0] - corners[1]) + np.linalg.norm(corners[2] - corners[3])) / 2
    inter = np.linalg.norm(corners[:2].mean(0) - corners[2:].mean(0))
    return float(width), float(inter)


def resize_for(image, corners, target):
    """Downscale so the annotated eye width is ~target px. Never upscales."""
    if target is None:
        return image, 1.0, False
    width, _ = eye_geometry(corners)
    scale = target / width
    capped = scale >= 1.0
    if capped:
        return image, 1.0, True
    h, w = image.shape[:2]
    small = cv2.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))),
                       interpolation=cv2.INTER_AREA)
    sx = small.shape[1] / w   # actual scale after rounding
    return small, sx, False


# ---------------------------------------------------------------- workers

_W = {}


def _init_worker(haar_dir):
    cv2.setNumThreads(1)
    _W["det"] = L.make_detector()
    if haar_dir:
        _W["face"] = cv2.CascadeClassifier(os.path.join(haar_dir, "haarcascade_frontalface_default.xml"))
        _W["eye"] = cv2.CascadeClassifier(os.path.join(haar_dir, "haarcascade_eye.xml"))


def run_mediapipe(image, detector):
    faces = L.detect_landmarks(image, detector)
    face = L.select_face(faces, None, (image.shape[1], image.shape[0]))
    return None if face is None else L.key_points(face)


def run_haar(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = _W["face"].detectMultiScale(gray, 1.1, 5)
    if len(faces) == 0:
        return False, False
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    eyes = _W["eye"].detectMultiScale(gray[y:y + h // 2 + h // 8, x:x + w], 1.1, 5)
    return True, len(eyes) >= 2


def evaluate_item(item):
    image = cv2.imread(item["path"])
    if image is None:
        raise RuntimeError(f"cannot read {item['path']}")
    width, inter = eye_geometry(item["corners"])
    rows = []
    for target in TARGET_EYE_WIDTHS:
        img, scale, capped = resize_for(image, item["corners"], target)
        pts = run_mediapipe(img, _W["det"])
        size = (img.shape[1], img.shape[0])
        valid, reason = L.check_validity(pts, None, size)
        detected = pts is not None and not any(
            reason.startswith(p) for p in ("missing", "out_of_image"))
        row = {"participant": item["participant"], "image": item["rel_path"],
               "target_eye_width": "native" if target is None else target,
               "scale": scale, "scale_capped": capped, "eye_width_px": width * scale,
               "face_found": pts is not None, "detected": detected,
               "valid": valid, "reason": reason}
        if detected:
            mp_c = np.array([pts[n] for n in CORNER_NAMES]) / scale   # back to original px
            errs = np.linalg.norm(mp_c - item["corners"], axis=1)
            for n, e in zip(CORNER_NAMES, errs):
                row[f"err_{n}_px"] = e
            row["err_mean_px"] = errs.mean()                 # original-resolution px
            row["err_mean_scaled_px"] = errs.mean() * scale  # px in the image MediaPipe saw
            row["err_norm"] = errs.mean() / inter            # fraction of inter-eye distance
        if "face" in _W:
            row["haar_face"], row["haar_face_2eyes"] = run_haar(img)
        rows.append(row)
    return rows


def order_check_item(item):
    image = cv2.imread(item["path"])
    pts = run_mediapipe(image, _W["det"])
    if pts is None:
        return None
    mp_c = np.array([pts[n] for n in CORNER_NAMES])
    d = np.linalg.norm(mp_c[:, None] - item["corners"][None], axis=2)
    return d.argmin(axis=1).tolist()


# ---------------------------------------------------------------- reports


SIZE_ORDER = ["native", 40, 30, 20, 10]


def _write_csv(path, rows, columns):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})


def _stats(rows, key, fn):
    vals = [r[key] for r in rows if key in r]
    return float(fn(vals)) if vals else float("nan")


def _group(rows, *keys):
    groups = {}
    for r in rows:
        groups.setdefault(tuple(r[k] for k in keys), []).append(r)
    return groups


def summarize(rows, out_dir):
    """Write summary_by_size, per_participant, invalid_reasons and haar_comparison CSVs."""
    by_size = _group(rows, "target_eye_width")
    summary = []
    for size in SIZE_ORDER:
        g = by_size.get((size,), [])
        if not g:
            continue
        s = {"target_eye_width": size, "n_images": len(g),
             "n_scale_capped": sum(r["scale_capped"] for r in g),
             "mean_eye_width_px": _stats(g, "eye_width_px", np.mean),
             "face_found_rate": _stats(g, "face_found", np.mean),
             "detection_rate": _stats(g, "detected", np.mean),
             "valid_rate": _stats(g, "valid", np.mean)}
        for k in ("err_mean_px", "err_mean_scaled_px", "err_norm"):
            s[f"{k}_mean"] = _stats(g, k, np.mean)
            s[f"{k}_median"] = _stats(g, k, np.median)
        for n in CORNER_NAMES:
            s[f"err_{n}_median_px"] = _stats(g, f"err_{n}_px", np.median)
        if "haar_face" in g[0]:
            s["haar_face_rate"] = _stats(g, "haar_face", np.mean)
            s["haar_face_and_2eyes_rate"] = _stats(g, "haar_face_2eyes", np.mean)
        summary.append(s)
    cols = list(summary[0])
    _write_csv(os.path.join(out_dir, "summary_by_size.csv"), summary, cols)

    per_p = []
    for (pid, size), g in sorted(_group(rows, "participant", "target_eye_width").items(),
                                 key=lambda kv: (kv[0][0], SIZE_ORDER.index(kv[0][1]))):
        per_p.append({"participant": pid, "target_eye_width": size, "n_images": len(g),
                      "detection_rate": _stats(g, "detected", np.mean),
                      "valid_rate": _stats(g, "valid", np.mean),
                      "err_median_px": _stats(g, "err_mean_px", np.median),
                      "err_norm_median": _stats(g, "err_norm", np.median)})
    _write_csv(os.path.join(out_dir, "per_participant.csv"), per_p, list(per_p[0]))

    reasons = [{"target_eye_width": size, "reason": reason, "count": len(g)}
               for (size, reason), g in sorted(_group(rows, "target_eye_width", "reason").items(),
                                               key=lambda kv: (SIZE_ORDER.index(kv[0][0]), kv[0][1]))]
    _write_csv(os.path.join(out_dir, "invalid_reasons.csv"), reasons,
               ["target_eye_width", "reason", "count"])

    if "haar_face" in rows[0]:
        haar = [{k: s[k] for k in ("target_eye_width", "haar_face_rate",
                                   "haar_face_and_2eyes_rate", "detection_rate")}
                for s in summary]
        _write_csv(os.path.join(out_dir, "haar_comparison.csv"), haar, list(haar[0]))
    return summary


def crop_view(image, corners, mouth, scale_up):
    """Crop around the annotated face region (in original coordinates)."""
    pts = np.vstack([corners, mouth])
    c = pts.mean(0)
    half = max(np.ptp(pts, axis=0)) * 1.6
    h, w = image.shape[:2]
    x0, y0 = int(max(0, c[0] - half)), int(max(0, c[1] - half))
    x1, y1 = int(min(w, c[0] + half)), int(min(h, c[1] + half))
    return x0, y0, x1, y1


def save_samples(rows, items_by_key, out_dir):
    rng = random.Random(SEED)
    sdir = os.path.join(out_dir, "samples")
    os.makedirs(sdir, exist_ok=True)
    for f in os.listdir(sdir):
        if f.endswith(".jpg"):
            os.remove(os.path.join(sdir, f))
    idx = range(len(rows))
    picks = []
    ok = [i for i in idx if rows[i]["target_eye_width"] == "native" and rows[i]["valid"]]
    picks += [("native_ok", i) for i in rng.sample(ok, min(N_SAMPLES["native_ok"], len(ok)))]
    nat_fail = [i for i in idx if rows[i]["target_eye_width"] == "native" and not rows[i]["valid"]]
    rest = [i for i in idx if rows[i]["target_eye_width"] != "native" and not rows[i]["valid"]]
    rng.shuffle(nat_fail)
    rng.shuffle(rest)
    picks += [("failure", i) for i in (nat_fail + rest)[:N_SAMPLES["failure"]]]
    for t in (40, 30, 20, 10):
        cand = [i for i in idx if rows[i]["target_eye_width"] == t and not rows[i]["scale_capped"]]
        picks += [("downscaled", i) for i in rng.sample(cand, min(2, len(cand)))]

    det = L.make_detector()
    for k, (kind, i) in enumerate(picks):
        r = rows[i]
        item = items_by_key[(r["participant"], r["image"])]
        image = cv2.imread(item["path"])
        target = None if r["target_eye_width"] == "native" else int(r["target_eye_width"])
        img, scale, _ = resize_for(image, item["corners"], target)
        pts = run_mediapipe(img, det)
        valid, reason = L.check_validity(pts, None, (img.shape[1], img.shape[0]))
        # Upscale what MediaPipe saw back to original size (nearest) so it is viewable.
        view = cv2.resize(img, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
        if pts is not None:
            pts = {n: tuple(np.array(v) / scale) for n, v in pts.items() if n != "face_box"} | {
                "face_box": tuple(np.array(pts["face_box"]) / scale)}
        view = L.draw_points(view, pts, valid, reason)
        for x, y in item["corners"]:   # annotated corners: yellow crosses
            cv2.drawMarker(view, (int(round(x)), int(round(y))), (0, 255, 255),
                           cv2.MARKER_CROSS, 10, 1)
        x0, y0, x1, y1 = crop_view(view, item["corners"], item["mouth"], 1)
        crop = view[y0:y1, x0:x1]
        crop = cv2.resize(crop, (512, int(512 * crop.shape[0] / crop.shape[1])))
        label = f"{r['participant']}/{r['image']} eye_w={r['eye_width_px']:.0f}px {reason}"
        cv2.putText(crop, label, (5, crop.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (255, 255, 255), 1, cv2.LINE_AA)
        tag = "native" if target is None else f"eye{target}"
        name = f"{k:02d}_{kind}_{tag}_{r['participant']}_{r['image'].replace('/', '_')}"
        cv2.imwrite(os.path.join(sdir, name), crop)
    print(f"saved {len(picks)} sample images to {sdir}")


# ---------------------------------------------------------------- main


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-root", required=True, help="folder containing p00 ... p14")
    ap.add_argument("--out-dir", default="outputs/landmarks")
    ap.add_argument("--max-per-participant", type=int, default=None,
                    help="random subset per participant (seed 0); default: all images")
    ap.add_argument("--haar-dir", default=None,
                    help="folder with haarcascade_frontalface_default.xml and haarcascade_eye.xml")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    items = load_annotations(a.data_root, a.max_per_participant)
    print(f"{len(items)} images from {len({i['participant'] for i in items})} participants")

    with ProcessPoolExecutor(a.workers, initializer=_init_worker, initargs=(a.haar_dir,)) as ex:
        # 1. annotation order check
        sample = random.Random(SEED).sample(items, min(ORDER_CHECK_SAMPLE, len(items)))
        assigned = [r for r in ex.map(order_check_item, sample, chunksize=8) if r is not None]
        agree = np.array(assigned) == np.arange(4)
        rates = agree.mean(0) if len(assigned) else np.zeros(4)
        oc = [{"corner": n, "mediapipe_index": L.KEYPOINT_INDICES[n], "expected_slot": k,
               "agreement": float(rates[k]), "n_images": len(assigned)}
              for k, n in enumerate(CORNER_NAMES)]
        _write_csv(os.path.join(a.out_dir, "order_check.csv"), oc, list(oc[0]))
        for r in oc:
            print(f"  order check {r['corner']:16s} -> slot {r['expected_slot']}: "
                  f"{r['agreement']:.1%} of {r['n_images']} images")
        if len(assigned) == 0 or rates.min() < ORDER_CHECK_MIN_AGREEMENT:
            raise SystemExit("Annotation corner order does not match the assumed order; stopping.")

        # 2-3. main evaluation
        rows = []
        for k, r in enumerate(ex.map(evaluate_item, items, chunksize=16)):
            rows += r
            if (k + 1) % 2000 == 0:
                print(f"  {k + 1}/{len(items)}")

    cols = list(dict.fromkeys(k for r in rows for k in r))
    _write_csv(os.path.join(a.out_dir, "per_image.csv"), rows, cols)
    summary = summarize(rows, a.out_dir)
    for s in summary:
        print(f"  eye width {str(s['target_eye_width']):>6}: detection {s['detection_rate']:.1%}, "
              f"valid {s['valid_rate']:.1%}, median corner error {s['err_mean_px_median']:.2f} px "
              f"(orig) / {s['err_norm_median']:.3f} of inter-eye distance")

    # 4. samples
    save_samples(rows, {(i["participant"], i["rel_path"]): i for i in items}, a.out_dir)


if __name__ == "__main__":
    main()
