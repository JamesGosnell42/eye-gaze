"""Live gaze demo: calibrate, then see where you look on the screen in real time, with
live psychometrics. Run from the repo root:

    python -m analysis.live --nose-cm 5.0

  1. calibration  9 dots, 2 s each (follow the dot)            -> fits trackers A, B, C
  2. check        5 dots, 1.5 s each                            -> accuracy of each tracker;
                                                                   the best one leads
  3. live         two full-screen views, switched with v:
                  PAGE    the page the participant reads (Sebastian's pages: the animal
                          word test doc1, then doc2), with the gaze ripple and the zone
                          being looked at outlined; z shows his tinted zone map
                  CAMERA  the live camera feed with landmarks and every live metric:
                          fixations, current / mean fixation, blinks, look-aways,
                          distance, tracker accuracy, a map of where the gaze lands on
                          the page, and dwell time per zone

Keys: v page / camera view · n next page · z zone map · 1 2 3 lead tracker A B C
      t other trackers on/off · h hide the status bar · c recalibrate · q / Esc quit

The session is saved like a target-task session (sessions/<participant>_<date_time>/),
so the full report and demo video can be made afterwards:

    python -m analysis.analyze_video --session sessions/<folder>

--camera also takes a video file (for testing; then time follows the video's frames).
"""

import argparse
import csv
import json
import math
import os
import time
from datetime import datetime

import cv2
import numpy as np
from PIL import Image, ImageDraw

import eyeposition as ep
from analysis import psychometrics as pm
from analysis import render
from analysis import target_task as tt
from analysis import trackers as tr
from analysis.analyze_video import CAL_SKIP_S, VALIDATION_SKIP_S, page_aois
from pog import zone_maps

CHECK_POINTS = ((0.3, 0.3), (0.7, 0.3), (0.5, 0.5), (0.3, 0.7), (0.7, 0.7))
CHECK_SECONDS = 1.5
EMA_ALPHA = 0.3              # live smoothing of the gaze dots (same as the report's EMA)
LOOK_AWAY_MARGIN_CM = 1.0
LOOK_AWAY_MIN_S = 0.2
BLINK_MAX_S = 0.5
WINDOW = "live gaze"
DEFAULT_PAGES = (os.path.join("pog", "pages", "doc1.png"),
                 os.path.join("pog", "pages", "doc2.png"))
TRACKER_COL = render.TRACKER_COL
WHITE, MUTED, INK = (255, 255, 255), (143, 124, 107), (58, 43, 27)


# ---------------------------------------------------------------- schedule

def build_schedule(intro_s=3.0, cal_s=tt.CAL_SECONDS, check_s=CHECK_SECONDS):
    """Calibration + accuracy check; the live phase follows the last segment."""
    segs, t = [], 0.0

    def add(phase, secs, target=None, text=""):
        nonlocal t
        segs.append({"phase": phase, "start": t, "end": t + secs, "target": target,
                     "zone": None, "text": text})
        t += secs

    add("intro", intro_s, text="Keep your head still and follow the dot with your eyes")
    for fy in tt.CAL_GRID:
        for fx in tt.CAL_GRID:
            add("calibration", cal_s, (fx, fy))
    add("intro", 1.0, text="Now look at each dot (checking accuracy)")
    for p in CHECK_POINTS:
        add("fixation", check_s, p)          # same phase name as the target task's dots
    return segs


# ---------------------------------------------------------------- calibration

class Calibration:
    """Collects (tracker output, target) pairs, fits A/B (affine) and C (gaze.py map)."""

    def __init__(self):
        self.samples = []                    # (row, tx_cm, ty_cm)
        self.maps = {}

    def add(self, row, tx, ty):
        if row["valid"]:
            self.samples.append((row, tx, ty))

    def fit(self):
        from landmarks.gaze import fit_mapping
        self.maps = {}
        for key, (kx, ky) in (("A", ("a_x", "a_y")), ("B", ("b_x", "b_y")),
                              ("C", ("c_h", "c_v"))):
            pts = [(r[kx], r[ky], tx, ty) for r, tx, ty in self.samples
                   if math.isfinite(r[kx]) and math.isfinite(r[ky])]
            if len(pts) < 9 or len({(p[2], p[3]) for p in pts}) < 3:
                continue
            ex, ey, tx, ty = (np.array(v, float) for v in zip(*pts))
            if key == "C":
                self.maps[key] = ("map", fit_mapping(np.column_stack([ex, ey]),
                                                     np.column_stack([tx, ty]), order=1))
            else:
                self.maps[key] = ("affine", pm.fit_affine(ex, ey, tx, ty))
        return self.maps

    def apply(self, row):
        """{key: (x_cm, y_cm)} for each fitted tracker with a finite output this frame."""
        from landmarks.gaze import predict
        out = {}
        for key, (kind, m) in self.maps.items():
            kx, ky = {"A": ("a_x", "a_y"), "B": ("b_x", "b_y"), "C": ("c_h", "c_v")}[key]
            x, y = row[kx], row[ky]
            if not (row["valid"] and math.isfinite(x) and math.isfinite(y)):
                continue
            if kind == "affine":
                cx, cy = pm.apply_affine(m, np.array([x]), np.array([y]))
                out[key] = (float(cx[0]), float(cy[0]))
            else:
                p = predict(m, np.array([x]), np.array([y]))[0]
                out[key] = (float(p[0]), float(p[1]))
        return out


# ---------------------------------------------------------------- live metrics

class LiveStats:
    """Streaming versions of the report's measures, for one gaze signal.

    Fixations use the same I-DT rule as pm.detect_fixations (dispersion <= 2 deg,
    >= 100 ms), applied as samples arrive: a fixation ends when the next sample would
    break the dispersion limit or the signal is lost."""

    def __init__(self, screen_w, screen_h):
        self.sw, self.sh = screen_w, screen_h
        self.window = []                     # (t, x, y, dist) of the open fixation
        self.fixations = []                  # (start, duration, x, y)
        self.t0 = self.t_last = None
        self.blinks, self.closed_since = 0, None
        self.look_aways, self.away_since, self.away_counted = 0, None, False
        self.dwell = {}

    def _close_window(self):
        if len(self.window) > 1:
            dur = self.window[-1][0] - self.window[0][0] + self._dt()
            if dur >= pm.FIX_MIN_DURATION_S - 1e-9:
                xs = [w[1] for w in self.window]
                ys = [w[2] for w in self.window]
                self.fixations.append((self.window[0][0], dur, float(np.mean(xs)),
                                       float(np.mean(ys))))
        self.window = []

    def _dt(self):
        return 1 / 30 if len(self.window) < 2 else \
            (self.window[-1][0] - self.window[0][0]) / (len(self.window) - 1)

    def _dispersion(self, pts):
        xs, ys = [p[1] for p in pts], [p[2] for p in pts]
        d = float(np.mean([p[3] for p in pts]))
        return float(pm.cm_to_deg(max(xs) - min(xs), d) + pm.cm_to_deg(max(ys) - min(ys), d))

    def update(self, t, face, closed, gaze, dist, aois=None):
        """gaze: (x_cm, y_cm) of the lead tracker, or None if not valid this frame."""
        dt = 0.0 if self.t_last is None else t - self.t_last
        if self.t0 is None:
            self.t0 = t
        self.t_last = t
        # blinks: runs of closed eyes no longer than BLINK_MAX_S
        if closed and self.closed_since is None:
            self.closed_since = t
        elif not closed and self.closed_since is not None:
            if t - self.closed_since <= BLINK_MAX_S:
                self.blinks += 1
            self.closed_since = None
        # look-aways: no face, or gaze off the screen, for >= LOOK_AWAY_MIN_S
        m = LOOK_AWAY_MARGIN_CM
        off = (not face) or (gaze is not None and not (
            -m <= gaze[0] <= self.sw + m and -m <= gaze[1] <= self.sh + m))
        if off:
            if self.away_since is None:
                self.away_since, self.away_counted = t, False
            if not self.away_counted and t - self.away_since >= LOOK_AWAY_MIN_S:
                self.look_aways += 1
                self.away_counted = True
        else:
            self.away_since = None
        # fixations
        if gaze is None or off:
            self._close_window()
            return
        p = (t, gaze[0], gaze[1], dist if math.isfinite(dist) else 60.0)
        if self.window and self._dispersion(self.window + [p]) > pm.FIX_MAX_DISPERSION_DEG:
            self._close_window()
        self.window.append(p)
        # dwell: time the gaze sample spends in each area; aois is one list of areas or
        # several (e.g. the 3x3 screen grid and the page zones, counted side by side)
        if aois and isinstance(aois[0], dict):
            aois = [aois]
        for group in aois or ():
            hit = pm.aoi_at(group, gaze[0], gaze[1])
            if hit is not None:
                self.dwell[hit["name"]] = self.dwell.get(hit["name"], 0.0) + dt

    def current(self):
        """(x, y, duration) of the fixation in progress, or None."""
        if len(self.window) < 2:
            return None
        dur = self.window[-1][0] - self.window[0][0] + self._dt()
        if dur < pm.FIX_MIN_DURATION_S - 1e-9:
            return None
        return (float(np.mean([w[1] for w in self.window])),
                float(np.mean([w[2] for w in self.window])), dur)

    def summary(self):
        durs = [f[1] for f in self.fixations]
        minutes = (self.t_last - self.t0) / 60 if self.t0 is not None else 0
        return {"fixations": len(durs) + (1 if self.current() else 0),
                "mean_ms": 1000 * float(np.mean(durs)) if durs else math.nan,
                "blinks": self.blinks,
                "blink_rate": self.blinks / minutes if minutes > 0.05 else math.nan,
                "look_aways": self.look_aways}


# ---------------------------------------------------------------- drawing

def _centered(canvas, text, y, scale=1.2, color=(230, 230, 230)):
    (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    cv2.putText(canvas, text, ((canvas.shape[1] - tw) // 2, y), cv2.FONT_HERSHEY_SIMPLEX,
                scale, color, 2, cv2.LINE_AA)


def _fmt(v, nd=0):
    return "—" if v is None or not math.isfinite(v) else f"{v:.{nd}f}"


def _texts(canvas, texts):
    """PIL text (nicer than OpenCV's), drawn into small crops around each string so a
    1080p frame is never converted as a whole (that alone costs ~20 ms)."""
    h, w = canvas.shape[:2]
    for (x, y), text, size, bold, color in texts:
        text = str(text)
        if not text:
            continue
        f = render.font(size, bold)
        l, t, r, b = f.getbbox(text)
        x0, y0 = max(int(x + l) - 2, 0), max(int(y + t) - 2, 0)
        x1, y1 = min(int(x + r) + 2, w), min(int(y + b) + 2, h)
        if x1 <= x0 or y1 <= y0:
            continue
        crop = Image.fromarray(canvas[y0:y1, x0:x1, ::-1])
        ImageDraw.Draw(crop).text((x - x0, y - y0), text, font=f, fill=color)
        canvas[y0:y1, x0:x1] = np.asarray(crop)[:, :, ::-1]
    return canvas


class Page:
    """One stimulus page (Sebastian's page + red-line zoning map), laid out full screen."""

    def __init__(self, path, screen_px, screen_cm):
        self.path = path
        self.name = os.path.splitext(os.path.basename(path))[0]
        self.image, self.labels, self.zones = zone_maps.load_zone_map(
            path, path[:-4] + "zoning.png")
        self.layout = tt.page_layout(self.image.shape, screen_px)
        self.aois = page_aois({"screen_cm": screen_cm, "screen_px": screen_px,
                               "page_layout_px": self.layout}, self.labels, self.zones)
        for a in self.aois:                       # dwell is kept per page
            a["name"] = f"{self.name} · zone {a['zone']}"
        self.bg = self._place(self.image, screen_px)
        self.bg_zones = self._place(zone_maps.draw_preview(self.image, self.labels, self.zones),
                                    screen_px)
        scale, ox, oy = self.layout
        self.outlines = {z["zone"]: (np.array(z["outline"], np.float32) * scale + (ox, oy))
                         .astype(np.int32) for z in self.zones}

    def _place(self, img, screen_px):
        w, h = screen_px
        scale, ox, oy = self.layout
        drawn = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        canvas = np.full((h, w, 3), 255, np.uint8)
        ph, pw = min(drawn.shape[0], h - oy), min(drawn.shape[1], w - ox)
        canvas[oy:oy + ph, ox:ox + pw] = drawn[:ph, :pw]
        return canvas


def ripple(canvas, center, t, color=(255, 60, 0), scale=2.5):
    """Animated gaze rings, after Sebastian's rippleGaze (PoG2/PoG3)."""
    gap, life = 0.3, 0.5
    phase = t % (gap * 3)
    for n in range(3):
        age = phase - n * gap
        age += gap * 3 if age < 0 else 0
        if age < life:
            p = age / life
            rad = int((4 + n * 4 + p * 3) * scale)
            x0, y0 = max(center[0] - rad - 4, 0), max(center[1] - rad - 4, 0)
            x1 = min(center[0] + rad + 5, canvas.shape[1])
            y1 = min(center[1] + rad + 5, canvas.shape[0])
            if x1 <= x0 or y1 <= y0:
                continue
            roi = canvas[y0:y1, x0:x1]                 # blend only around the ring
            layer = roi.copy()
            cv2.circle(layer, (center[0] - x0, center[1] - y0), rad, color, 3, cv2.LINE_AA)
            fade = math.sin(math.pi * p)
            cv2.addWeighted(layer, fade, roi, 1 - fade, 0, roi)


class View:
    """Full-screen drawing: setup dots, the PAGE view (what the participant reads) and
    the CAMERA view (live camera feed + all metrics). Key v switches views."""

    D_W, D_H = 1920, 1080          # the camera dashboard is laid out at 1080p, then scaled

    def __init__(self, screen_px, screen_cm, pages):
        self.W, self.H = screen_px
        self.sw, self.sh = screen_cm
        self.sx, self.sy = self.W / screen_cm[0], self.H / screen_cm[1]
        self.pages = pages
        self.grid = pm.grid_aois(*screen_cm)       # the nine screen areas
        self._dash_bg = None

    def _px(self, x, y):
        return int(x * self.sx), int(y * self.sy)

    def setup_frame(self, seg):
        canvas = np.full((self.H, self.W, 3), 40, np.uint8)
        if seg["target"] is None:
            _centered(canvas, seg["text"], self.H // 2)
            return canvas
        x, y = int(seg["target"][0] * self.W), int(seg["target"][1] * self.H)
        cv2.circle(canvas, (x, y), tt.DOT_RADIUS, WHITE, -1)
        cv2.circle(canvas, (x, y), 3, (0, 0, 0), -1)
        return canvas

    # ------------------------------------------------------------ page view
    def page_frame(self, s):
        page = self.pages[s["page"]]
        canvas = (page.bg_zones if s["zones"] else page.bg).copy()
        g = s["gaze"].get(s["lead"])
        zone = s["zone"]
        if zone:
            cv2.polylines(canvas, [page.outlines[zone]], True, (0, 220, 255), 5, cv2.LINE_AA)
        if s["show_all"]:
            for key, other in s["gaze"].items():
                if key != s["lead"]:
                    cv2.circle(canvas, self._px(*other), 9, TRACKER_COL[key], -1, cv2.LINE_AA)
        if g is not None:
            c = self._px(*g)
            ripple(canvas, c, s["t"])
            cv2.circle(canvas, c, 7, (255, 60, 0), -1, cv2.LINE_AA)
        if s["panel"]:
            cv2.rectangle(canvas, (0, 0), (self.W, 36), render.NAVY, -1)
            where = f"zone {zone}" if zone else ("off page" if g is not None else "no gaze")
            rec = "  ·  REC" if s["recording"] else ""
            cv2.putText(canvas, f"{page.name} ({s['page'] + 1}/{len(self.pages)})  ·  {where}  ·  "
                                f"{s['t']:.1f} s  ·  tracker {s['lead']}{rec}      "
                                f"v camera + metrics   n next page   z zones   h hide   q quit",
                        (14, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 1, cv2.LINE_AA)
        return canvas

    # ------------------------------------------------------------ camera view
    def camera_frame(self, s):
        W, H = self.D_W, self.D_H
        if self._dash_bg is None:                  # filling 1080p with a color is slow:
            bg = np.empty((H, W, 3), np.uint8)     # build the background once
            bg[:] = render.PANEL
            bg[:64] = render.NAVY
            bg[64:68] = render.TEAL
            self._dash_bg = bg
        canvas = self._dash_bg.copy()
        texts = []
        lab, ink = (107, 124, 143), render.rgb(render.INK)
        texts += [((24, 14), "LIVE GAZE", 26, True, WHITE),
                  ((210, 22), f"{s['participant']}  ·  t = {s['t']:5.1f} s  ·  lead tracker "
                              f"{s['lead']}  ·  {s['detection']}", 17, False, (200, 225, 235)),
                  ((1380, 22), "v page   1 2 3 tracker   c recalibrate   q quit", 15, False,
                   (159, 195, 214))]
        if s["recording"]:
            cv2.circle(canvas, (1300, 33), 8, (40, 40, 220), -1, cv2.LINE_AA)
            texts.append(((1314, 22), "REC", 15, True, WHITE))

        # camera feed with landmarks (mirrored)
        frame, row = s["frame"], s["row"]
        if row["marks"]:
            for (x, y) in row["marks"][:4]:
                cv2.circle(frame, (int(x), int(y)), 3, (0, 220, 255), -1, cv2.LINE_AA)
            for (x, y) in row["marks"][4:6]:
                cv2.circle(frame, (int(x), int(y)), 6, (0, 255, 120), 2, cv2.LINE_AA)
            nx, ny = row["marks"][6]
            cv2.circle(frame, (int(nx), int(ny)), 5, (255, 140, 30), -1, cv2.LINE_AA)
        cx, cy, cw = 24, 84, 1140
        ch = int(cw * frame.shape[0] / frame.shape[1])
        ch = min(ch, 641)
        canvas[cy:cy + ch, cx:cx + cw] = cv2.resize(cv2.flip(frame, 1), (cw, ch),
                                                    interpolation=cv2.INTER_AREA)
        status = "VALID" if row["valid"] else row["reason"].upper()
        col = render.TEAL if row["valid"] else (40, 80, 214)
        cv2.rectangle(canvas, (cx, cy), (cx + 230, cy + 32), col, -1)
        texts.append(((cx + 12, cy + 6), f"{status}  ·  {s['fps']:.0f} fps", 16, True, WHITE))

        # tiles
        st = s["stats"].summary()
        cur = s["stats"].current()
        tiles = [("FIXATIONS", _fmt(st["fixations"]), ""),
                 ("CURRENT FIXATION", _fmt(cur[2] * 1000) if cur else "—", "ms"),
                 ("MEAN FIXATION", _fmt(st["mean_ms"]), "ms"),
                 ("BLINKS", _fmt(st["blinks"]), f"{_fmt(st['blink_rate'])}/min"),
                 ("LOOK-AWAYS", _fmt(st["look_aways"]), ""),
                 ("DISTANCE (NOSE)", _fmt(row["dist_nose_cm"]), "cm")]
        x0 = 1188
        for k, (label, value, unit) in enumerate(tiles):
            tx, ty = x0 + (k % 2) * 358, 84 + (k // 2) * 118
            cv2.rectangle(canvas, (tx, ty), (tx + 340, ty + 104), WHITE, -1)
            cv2.rectangle(canvas, (tx, ty), (tx + 5, ty + 104), render.TEAL, -1)
            texts += [((tx + 18, ty + 12), label, 13, True, lab),
                      ((tx + 18, ty + 34), value, 40, True, render.rgb(render.NAVY)),
                      ((tx + 26 + int(render.font(40, True).getlength(value)), ty + 60), unit, 16,
                       False, lab)]
        acc = "    ".join(f"{k} {_fmt(v, 1)}°" for k, v in s["accuracy"].items())
        texts.append(((x0, 446), f"ACCURACY (check dots)    {acc}", 15, True, ink))

        # screen map: the screen as a 3x3 grid, the area being looked at lit up
        mw = 698
        mh = int(mw * self.H / self.W)
        my = 480
        k = mw / self.W
        g_lead = s["gaze"].get(s["lead"])
        hit = pm.aoi_at(self.grid, *g_lead) if g_lead is not None else None
        mini = np.empty((mh, mw, 3), np.uint8)
        mini[:] = render.SLATE
        for i, a in enumerate(self.grid):
            bx0, by0 = int(a["box"][0] * self.sx * k), int(a["box"][1] * self.sy * k)
            bx1, by1 = int(a["box"][2] * self.sx * k), int(a["box"][3] * self.sy * k)
            if hit is a:
                over = mini.copy()
                cv2.rectangle(over, (bx0, by0), (bx1, by1), render._palette(i), -1)
                cv2.addWeighted(over, 0.45, mini, 0.55, 0, mini)
            cv2.rectangle(mini, (bx0, by0), (bx1 - 1, by1 - 1), (95, 85, 75), 1)
        for key, g in s["gaze"].items():
            if key == s["lead"] or s["show_all"]:
                p = self._px(*g)
                q = (int(p[0] * k), int(p[1] * k))
                r = 9 if key == s["lead"] else 6
                cv2.circle(mini, q, r, TRACKER_COL[key], -1, cv2.LINE_AA)
                cv2.circle(mini, q, r, WHITE, 1, cv2.LINE_AA)
        canvas[my:my + mh, x0:x0 + mw] = mini
        for i, a in enumerate(self.grid):         # cell names, drawn with the other text
            texts.append(((x0 + int(a["box"][0] * self.sx * k) + 8,
                           my + int(a["box"][1] * self.sy * k) + 6), a["name"], 12,
                          hit is a, (230, 230, 230) if hit is not a else WHITE))
        texts.append(((x0, my + mh + 8),
                      f"SCREEN MAP · looking at: {hit['name'] if hit else '—'}", 13, True, lab))

        # dwell per screen area (all nine, in grid order; counted in both views)
        dwell = s["stats"].dwell
        names = [a["name"] for a in self.grid]
        vmax = max([dwell.get(n, 0.0) for n in names] + [1.0])
        by = cy + ch + 18
        texts.append(((cx, by), "DWELL TIME PER SCREEN AREA (3 × 3 grid, live)", 13, True, lab))
        for i, name in enumerate(names):
            y = by + 22 + i * 28
            v = dwell.get(name, 0.0)
            texts.append(((cx, y + 2), name, 14, hit is not None and hit["name"] == name, ink))
            cv2.rectangle(canvas, (cx + 130, y + 4), (cx + 1000, y + 22), (236, 232, 228), -1)
            cv2.rectangle(canvas, (cx + 130, y + 4), (cx + 130 + int(870 * v / vmax), y + 22),
                          render._palette(i), -1)
            texts.append(((cx + 1012, y + 2), f"{v:.1f} s", 14, True, ink))
        canvas = _texts(canvas, texts)
        if (W, H) != (self.W, self.H):
            canvas = cv2.resize(canvas, (self.W, self.H), interpolation=cv2.INTER_AREA)
        return canvas


# ---------------------------------------------------------------- session file

def _save(folder, participant, nose_cm, screen_px, screen_cm, pages, fps, stim_rows,
          schedule, detect_every):
    with open(os.path.join(folder, "stimulus.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "t", "phase", "target_x_cm", "target_y_cm", "zone", "onset",
                    "distractor_x_cm", "distractor_y_cm", "cue"])
        w.writerows(stim_rows)
    with open(os.path.join(folder, "session.json"), "w") as f:
        json.dump({"participant": participant, "mode": "live",
                   "recorded": datetime.now().isoformat(timespec="seconds"),
                   "nose_cm": nose_cm, "screen_px": list(screen_px),
                   "screen_cm": list(screen_cm), "page": pages[0].path,
                   "pages": [pg.path for pg in pages],
                   "page_layout_px": list(pages[0].layout), "camera_fps": fps,
                   "frames": len(stim_rows), "detect_every": detect_every,
                   "schedule": schedule}, f, indent=1)


# ---------------------------------------------------------------- main loop

def run(camera, participant, nose_cm, config_path="config.txt",
        page_paths=DEFAULT_PAGES, screen_px=None,
        out_root="sessions", detect_every=1, record=True, show=True, max_live_s=None,
        intro_s=3.0, cal_s=tt.CAL_SECONDS, check_s=CHECK_SECONDS):
    """Returns (session folder or None, final stats summary, accuracy per tracker)."""
    config = ep.config_read(config_path)
    screen_cm = (ep.setting(config, "screen length"), ep.setting(config, "screen height"))
    screen_px = screen_px or tt.screen_resolution()
    if isinstance(page_paths, str):
        page_paths = [page_paths]
    pages = [Page(p, screen_px, screen_cm) for p in page_paths]
    view = View(screen_px, screen_cm, pages)
    schedule = build_schedule(intro_s, cal_s, check_s)
    n_cal = max(i for i, s in enumerate(schedule) if s["phase"] == "calibration")
    detection = ("MediaPipe every frame" if detect_every <= 1 else
                 f"MediaPipe 1/{detect_every} + LK")

    cam = cv2.VideoCapture(camera)
    if not cam.isOpened():
        raise SystemExit(f"could not open camera {camera!r}")
    cam.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    ok, frame = cam.read()
    if not ok:
        raise SystemExit("camera gave no frame")
    is_file = isinstance(camera, str) and not camera.isdigit()
    fps = cam.get(cv2.CAP_PROP_FPS) or 30.0
    fps = fps if 5 < fps < 121 else 30.0
    folder = writer = None
    if record:
        folder = os.path.join(out_root, f"{participant}_{datetime.now():%Y%m%d_%H%M%S}")
        os.makedirs(folder, exist_ok=True)
        writer = cv2.VideoWriter(os.path.join(folder, "video.mp4"),
                                 cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                 (frame.shape[1], frame.shape[0]))
    if show:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    state = tr.new_state(detect_every)
    calib, fitted = Calibration(), False
    check = {}                                    # key -> list of errors (deg)
    accuracy, lead = {}, None
    stats = LiveStats(*screen_cm)
    smooth = {}
    mode, page_i, zones_on, show_all, panel_on = "page", 0, False, True, True
    stim_rows, seg_prev, sched_t0 = [], None, 0.0
    start, frame_t, fps_est, last_wall = time.time(), 0.0, fps, time.time()
    pending = frame                               # first frame already read

    while True:
        if pending is not None:
            frame, pending = pending, None
        else:
            ok, frame = cam.read()
            if not ok:
                break
        t = frame_t if is_file else time.time() - start
        frame_t += 1.0 / fps
        if writer is not None:
            writer.write(frame)
        el = t - sched_t0
        idx = next((i for i, s in enumerate(schedule) if s["start"] <= el < s["end"]), None)
        seg = schedule[idx] if idx is not None else None
        if seg is None and lead is None:          # setup just ended: score the check dots
            for k, errs in check.items():
                accuracy[k] = float(np.median(errs)) if errs else math.nan
            ranked = [k for k in sorted(accuracy, key=lambda k: accuracy[k])
                      if math.isfinite(accuracy[k])]
            lead = ranked[0] if ranked else (next(iter(calib.maps), None) or "A")
        if seg is None and max_live_s is not None and el - schedule[-1]["end"] > max_live_s:
            break

        row = tr.track_frame(frame, t, config, nose_cm, state)
        phase = seg["phase"] if seg else "free"
        target = seg["target"] if seg else None
        tx = target[0] * screen_cm[0] if target else math.nan
        ty = target[1] * screen_cm[1] if target else math.nan
        since = el - seg["start"] if seg else 0.0
        if phase == "calibration" and since >= CAL_SKIP_S:
            calib.add(row, tx, ty)
        if (idx is None or idx > n_cal) and not fitted:
            calib.fit()
            fitted = True
        gaze = calib.apply(row) if calib.maps else {}
        if phase == "fixation" and since >= VALIDATION_SKIP_S:
            dist = row["dist_nose_cm"] if math.isfinite(row["dist_nose_cm"]) else 60.0
            for k, (gx, gy) in gaze.items():
                check.setdefault(k, []).append(float(pm.cm_to_deg(math.hypot(gx - tx, gy - ty), dist)))
        stim_rows.append([len(stim_rows), round(t, 4), phase,
                          "" if target is None else round(tx, 3),
                          "" if target is None else round(ty, 3),
                          "", int(idx != seg_prev), "", "", ""])
        seg_prev = idx

        # smoothing (EMA; hold through invalid frames)
        for k, g in gaze.items():
            p = smooth.get(k)
            smooth[k] = g if p is None else (p[0] + EMA_ALPHA * (g[0] - p[0]),
                                             p[1] + EMA_ALPHA * (g[1] - p[1]))
        now = time.time()
        fps_est = 0.9 * fps_est + 0.1 / max(now - last_wall, 1e-3)
        last_wall = now

        key = -1
        if seg is not None:
            if show:
                cv2.imshow(WINDOW, view.setup_frame(seg))
                key = cv2.waitKey(1) & 0xFF
        else:
            g_lead = smooth.get(lead) if lead in gaze else None
            page = pages[page_i]
            # dwell counts only while the participant is shown the page
            # the 3x3 screen grid counts in both views; page zones only while the page shows
            stats.update(t, row["face"], row["eyes_closed"], g_lead, row["dist_nose_cm"],
                         [view.grid] + ([page.aois] if mode == "page" else []))
            hit = pm.aoi_at(page.aois, *g_lead) if g_lead is not None else None
            if show:
                s = {"page": page_i, "lead": lead, "stats": stats, "show_all": show_all,
                     "gaze": {k: smooth[k] for k in gaze}, "zone": hit["zone"] if hit else 0,
                     "zones": zones_on, "frame": frame.copy(), "row": row, "fps": fps_est,
                     "panel": panel_on, "participant": participant, "t": t,
                     "detection": detection, "recording": record, "accuracy": accuracy}
                cv2.imshow(WINDOW, view.page_frame(s) if mode == "page" else view.camera_frame(s))
                key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("v"):
            mode = "camera" if mode == "page" else "page"
        elif key == ord("n"):
            page_i = (page_i + 1) % len(pages)
        elif key == ord("z"):
            zones_on = not zones_on
        elif key == ord("t"):
            show_all = not show_all
        elif key == ord("h"):
            panel_on = not panel_on
        elif key in (ord("1"), ord("2"), ord("3")):
            k = "ABC"[key - ord("1")]
            if k in calib.maps:
                lead = k
        elif key == ord("c"):                     # recalibrate: old setup rows are kept
            for r in stim_rows:                   # but no longer count as calibration
                if r[2] in ("calibration", "fixation"):
                    r[2] = "recalibrated"
            sched_t0, seg_prev = t, None
            calib, fitted, check, accuracy, lead = Calibration(), False, {}, {}, None
            smooth = {}
            stats = LiveStats(*screen_cm)

    cam.release()
    if writer is not None:
        writer.release()
        _save(folder, participant, nose_cm, screen_px, screen_cm, pages, fps, stim_rows,
              schedule, detect_every)
    if show:
        cv2.destroyAllWindows()
    summary = stats.summary()
    if folder:
        print(f"saved {len(stim_rows)} frames -> {folder}")
        print(f"full report: python -m analysis.analyze_video --session {folder}")
    return folder, summary, accuracy


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--participant", default="LIVE")
    ap.add_argument("--nose-cm", type=float, required=True, help="your nose length (cm)")
    ap.add_argument("--camera", default="0", help="camera index, or a video file (testing)")
    ap.add_argument("--config", default="config.txt")
    ap.add_argument("--page", action="append", default=None,
                    help="a page to show (repeat for several); default: doc1 then doc2")
    ap.add_argument("--screen-px", default=None, help="e.g. 1920x1080 (default: detected)")
    ap.add_argument("--out", default="sessions")
    ap.add_argument("--detect-every", type=int, default=1,
                    help="MediaPipe every N frames, LK tracking in between (faster)")
    ap.add_argument("--no-record", action="store_true", help="don't save the session")
    a = ap.parse_args()
    screen_px = tuple(int(v) for v in a.screen_px.lower().split("x")) if a.screen_px \
        else None
    camera = int(a.camera) if a.camera.isdigit() else a.camera
    run(camera, a.participant, a.nose_cm, a.config, a.page or DEFAULT_PAGES, screen_px, a.out,
        a.detect_every, record=not a.no_record)


if __name__ == "__main__":
    main()
