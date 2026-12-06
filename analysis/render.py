"""Annotated 1920x1080 demo video: camera + landmarks, gaze on the screen, live
psychometrics, and a summary card at the end."""

import math

import cv2
import numpy as np
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

from analysis import psychometrics as pm
from analysis import target_task as tt

W, H = 1920, 1080
NAVY, TEAL, INK = (69, 37, 11), (141, 139, 15), (58, 43, 27)       # BGR
SLATE, PANEL, LINE = (52, 40, 30), (247, 245, 242), (225, 220, 214)
A_COL, B_COL, TRUTH = (214, 127, 29), (30, 135, 232), (255, 255, 255)
C_COL = (111, 157, 42)
TRACKER_COL = {"A": A_COL, "B": B_COL, "C": C_COL}
BLINK_COL, AWAY_COL = (166, 91, 125), (69, 69, 214)
CAM = (24, 84, 1040, 585)                 # x, y, w, h
SCR_X, SCR_Y, SCR_W = 1088, 84, 808
END_CARD_S = 6.0
FONT_PATH = font_manager.findfont("DejaVu Sans")
FONT_BOLD = font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans", weight="bold"))
_fonts = {}


def font(size, bold=False):
    key = (size, bold)
    if key not in _fonts:
        _fonts[key] = ImageFont.truetype(FONT_BOLD if bold else FONT_PATH, size)
    return _fonts[key]


def rgb(bgr):
    return bgr[2], bgr[1], bgr[0]


def render_video(video_path, out_path, rows, res, aois_page, page_info, fps):
    a = res["_arrays"]
    p = res["primary"]
    fix = a[f"{p}_fix"]
    sw, sh = res["screen_cm"]
    scr_h = int(SCR_W * sh / sw)
    s = SCR_W / sw
    grid = pm.grid_aois(sw, sh)
    page_img = None
    if page_info is not None:
        scale, ox, oy = page_info["layout"]
        k = SCR_W / page_info["screen_px"][0]
        page_img = cv2.resize(page_info["image"], None, fx=scale * k, fy=scale * k,
                              interpolation=cv2.INTER_AREA)
        page_pos = (int(ox * k), int(oy * k))

    fix_at = np.full(len(rows), -1)
    for j, f in enumerate(fix):
        fix_at[f["i0"]:f["i1"] + 1] = j
    lat_list = res["trackers"][p]["filters"]["median"].get("latencies_ms", [])
    onsets = [a["t"][i] for i in range(len(rows))
              if a["phase"][i] == "fixation" and i > 0 and (a["tx"][i] != a["tx"][i - 1])][1:]
    keys = list(res["trackers"])
    fm_p = res["trackers"][p]["filters"]["median"]
    blink_list = res["blinks"]["blinks"]                      # (start, duration)
    away_list = fm_p["look_aways"]["episodes"]                # (start, end)
    pref_trials = (fm_p.get("pref") or {}).get("trials", [])
    choice_trials = res.get("choice_trials", [])
    choice_segs = res.get("choice_segments", [])
    dwell = {}
    done = 0
    page_mode = bool(aois_page) and (a["phase"] == "reading").any()
    timeline_aois = aois_page if page_mode else grid

    vid = cv2.VideoCapture(video_path)
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    for i, r in enumerate(rows):
        ok, frame = vid.read()
        if not ok:
            break
        t = a["t"][i]
        reading = a["phase"][i] == "reading"
        aois = aois_page if (reading and aois_page) else grid
        j = fix_at[i]
        while done < len(fix) and fix[done]["i1"] < i:
            f = fix[done]
            name = _timeline_name(timeline_aois, f, a, page_mode)
            if name:
                dwell[name] = dwell.get(name, 0.0) + f["duration"]
            done += 1
        cur = None
        if j >= 0:
            cur = fix[j]
            cur_dur = t - cur["start"]
        canvas = np.full((H, W, 3), PANEL, np.uint8)
        texts = []

        # header
        canvas[:64] = NAVY
        canvas[64:68] = TEAL
        texts += [((24, 14), "GAZE PSYCHOMETRICS", 26, True, (255, 255, 255)),
                  ((370, 22), f"Participant {res['participant']}   ·   t = {t:5.1f} s   ·   "
                              f"{_phase_label(a['phase'][i])}", 17, False, (200, 225, 235)),
                  ((1650, 22), "RESEARCH USE ONLY", 15, True, (159, 195, 214))]

        # camera panel (landmarks drawn on the raw frame, then mirrored for viewing)
        if r["marks"]:
            for (x, y) in r["marks"][:4]:
                cv2.circle(frame, (int(x), int(y)), 3, (0, 220, 255), -1, cv2.LINE_AA)
            for (x, y) in r["marks"][4:6]:
                cv2.circle(frame, (int(x), int(y)), 6, (0, 255, 120), 2, cv2.LINE_AA)
            nx, ny = r["marks"][6]
            cv2.circle(frame, (int(nx), int(ny)), 5, (255, 140, 30), -1, cv2.LINE_AA)
        cam = cv2.resize(cv2.flip(frame, 1), (CAM[2], CAM[3]), interpolation=cv2.INTER_AREA)
        canvas[CAM[1]:CAM[1] + CAM[3], CAM[0]:CAM[0] + CAM[2]] = cam
        cv2.rectangle(canvas, (CAM[0], CAM[1]), (CAM[0] + 210, CAM[1] + 30), NAVY, -1)
        texts.append(((CAM[0] + 10, CAM[1] + 6), "CAMERA · landmarks", 14, True, (255, 255, 255)))
        status = "VALID" if r["valid"] else r["reason"].upper()
        col = TEAL if r["valid"] else (40, 80, 214)
        cv2.rectangle(canvas, (CAM[0] + CAM[2] - 230, CAM[1]), (CAM[0] + CAM[2], CAM[1] + 30), col, -1)
        texts.append(((CAM[0] + CAM[2] - 220, CAM[1] + 6), status[:22], 14, True, (255, 255, 255)))

        # screen panel
        scr = np.full((scr_h, SCR_W, 3), SLATE, np.uint8)
        if reading and page_img is not None:
            scr[:] = (250, 250, 250)
            x0, y0 = page_pos
            ph, pw = min(page_img.shape[0], scr_h - y0), min(page_img.shape[1], SCR_W - x0)
            scr[y0:y0 + ph, x0:x0 + pw] = page_img[:ph, :pw]
        seg = next((c for c in choice_segs if c["start"] <= t <= c["end"]), None)
        trial = next((c for c in choice_trials if c["onset"] <= t <= c["onset"] + 2.5), None)
        if seg is not None and seg["left"]:
            for name, (fx_, fy_) in zip((seg["left"], seg["right"]), tt.CHOICE_CENTERS):
                tt.draw_picture(scr, name, (int(fx_ * SCR_W), int(fy_ * scr_h)), int(0.16 * scr_h))
        if trial is not None:
            for box, c in ((trial["target"], (0, 170, 255)), (trial["distractor"], (150, 150, 150))):
                bx0, by0, bx1, by1 = (int(v * s) for v in box)
                cv2.rectangle(scr, (bx0, by0), (bx1, by1), c, 2)
        choice = seg is not None
        for aoi in ([] if choice else aois):
            bx0, by0, bx1, by1 = (int(v * s) for v in aoi["box"])
            cv2.rectangle(scr, (bx0, by0), (bx1, by1), (95, 85, 75) if not reading else (190, 190, 190), 1)
        cur_name = None
        if cur is not None and not choice:
            hit = pm.aoi_at(aois, cur["x"], cur["y"])
            if hit is not None:
                cur_name = hit["name"]
                bx0, by0, bx1, by1 = (int(v * s) for v in hit["box"])
                over = scr.copy()
                cv2.rectangle(over, (bx0, by0), (bx1, by1), TEAL, -1)
                scr = cv2.addWeighted(over, 0.28, scr, 0.72, 0)
        if reading and aois_page and a["zone_true"][i] > 0:
            hz = next(z for z in aois_page if z["zone"] == a["zone_true"][i])
            bx0, by0, bx1, by1 = (int(v * s) for v in hz["box"])
            cv2.rectangle(scr, (bx0, by0), (bx1, by1), (0, 170, 255), 3)
        if math.isfinite(a["tx"][i]) and not choice:
            cv2.circle(scr, (int(a["tx"][i] * s), int(a["ty"][i] * s)), 16, TRUTH, 2, cv2.LINE_AA)
        trail = [k for k in range(max(0, i - int(0.8 * fps)), i + 1)
                 if math.isfinite(a[f"{p}_x"][k]) and math.isfinite(a[f"{p}_y"][k])]
        if len(trail) > 1:
            pts = np.array([[a[f"{p}_x"][k] * s, a[f"{p}_y"][k] * s] for k in trail], np.int32)
            cv2.polylines(scr, [pts], False, TEAL, 2, cv2.LINE_AA)
        for key in keys:
            c = TRACKER_COL[key]
            x, y = a[f"{key}_x"][i], a[f"{key}_y"][i]
            if math.isfinite(x) and math.isfinite(y):
                cv2.circle(scr, (int(x * s), int(y * s)), 8, c, -1, cv2.LINE_AA)
                cv2.circle(scr, (int(x * s), int(y * s)), 8, (255, 255, 255), 1, cv2.LINE_AA)
        if cur is not None:
            rad = int(12 + 22 * min(cur_dur, 2.0))
            cv2.circle(scr, (int(cur["x"] * s), int(cur["y"] * s)), rad, TEAL, 3, cv2.LINE_AA)
        canvas[SCR_Y:SCR_Y + scr_h, SCR_X:SCR_X + SCR_W] = scr
        cv2.rectangle(canvas, (SCR_X, SCR_Y), (SCR_X + 250, SCR_Y + 30), NAVY, -1)
        texts.append(((SCR_X + 10, SCR_Y + 6), "SCREEN · point of gaze", 14, True, (255, 255, 255)))
        if trial is not None:
            word = f'"{trial["cue"]}"'
            texts.append(((SCR_X + SCR_W // 2 - int(font(30, True).getlength(word)) // 2,
                           SCR_Y + int(0.06 * scr_h)), word, 30, True, (255, 255, 255)))
        if r.get("eyes_closed"):
            cv2.rectangle(canvas, (SCR_X + SCR_W - 120, SCR_Y), (SCR_X + SCR_W, SCR_Y + 30), BLINK_COL, -1)
            texts.append(((SCR_X + SCR_W - 106, SCR_Y + 6), "BLINK", 14, True, (255, 255, 255)))
        ly = SCR_Y + scr_h + 14
        legend = [(f"tracker {k}", TRACKER_COL[k], True) for k in keys] + \
            [("target (truth)", (120, 120, 120), False), (f"fixation ({p})", TEAL, False)]
        for k, (label, c, filled) in enumerate(legend):
            cx = SCR_X + 10 + k * 160
            cv2.circle(canvas, (cx + 8, ly + 11), 8, c, -1 if filled else 2, cv2.LINE_AA)
            texts.append(((cx + 24, ly + 1), label, 15, False, rgb(INK)))
        if trial is not None:
            k_tr = choice_trials.index(trial)
            in_t = pm.aoi_at([{"name": "target", "box": trial["target"]},
                              {"name": "distractor", "box": trial["distractor"]}],
                             a[f"{p}_x"][i], a[f"{p}_y"][i]) if math.isfinite(a[f"{p}_x"][i]) else None
            prop = pref_trials[k_tr]["prop_target"] if k_tr < len(pref_trials) else math.nan
            now = in_t["name"] if in_t else "elsewhere"
            msg = (f"Word trial {k_tr + 1}/{len(choice_trials)}  ·  looking at: {now}"
                   + (f"  ·  target looking {100 * prop:.0f}%"
                      if t > trial["onset"] + pm.PL_WINDOW_S[1] and prop == prop else ""))
            texts.append(((SCR_X + 10, ly + 34), msg, 17, True, rgb(INK)))
        else:
            texts.append(((SCR_X + 10, ly + 34),
                          f"Current AOI: {cur_name or '—'}", 17, True, rgb(INK)))

        # metric tiles
        means = [f["duration"] for f in fix[:done]]
        last_lat = None
        for k, on in enumerate(onsets):
            if k < len(lat_list) and lat_list[k] == lat_list[k] and t >= on + lat_list[k] / 1000:
                last_lat = lat_list[k]
        tiles = [("FIXATIONS", f"{done + (1 if cur is not None else 0)}", ""),
                 ("CURRENT FIXATION", f"{cur_dur * 1000:.0f}" if cur is not None else "—", "ms"),
                 ("MEAN FIXATION", f"{1000 * np.mean(means):.0f}" if means else "—", "ms"),
                 ("SHIFT LATENCY", f"{last_lat:.0f}" if last_lat is not None else "—", "ms"),
                 ("DISTANCE (NOSE)", f"{r['dist_nose_cm']:.0f}" if math.isfinite(r["dist_nose_cm"]) else "—", "cm")]
        tw = (CAM[2] - 4 * 12) // 5
        for k, (label, value, unit) in enumerate(tiles):
            x0, y0 = CAM[0] + k * (tw + 12), 694
            cv2.rectangle(canvas, (x0, y0), (x0 + tw, y0 + 112), (255, 255, 255), -1)
            cv2.rectangle(canvas, (x0, y0), (x0 + 5, y0 + 112), TEAL, -1)
            texts += [((x0 + 16, y0 + 12), label, 13, True, (107, 124, 143)),
                      ((x0 + 16, y0 + 36), value, 40, True, rgb(NAVY)),
                      ((x0 + 24 + int(font(40, True).getlength(value)), y0 + 62), unit, 16, False, (107, 124, 143))]

        # fixation timeline over the whole session, colored by AOI, with a playhead
        tl_x, tl_y, tl_w, tl_h = CAM[0], 840, CAM[2], 46
        texts.append(((tl_x, tl_y - 26), "FIXATION TIMELINE", 13, True, (107, 124, 143)))
        cv2.rectangle(canvas, (tl_x, tl_y), (tl_x + tl_w, tl_y + tl_h), (255, 255, 255), -1)
        t0, t1 = a["t"][0], a["t"][-1] + 1e-6
        names = [x["name"] for x in timeline_aois]
        for f in fix[:done + (1 if cur is not None else 0)]:
            name = _timeline_name(timeline_aois, f, a, page_mode)
            c = _palette(names.index(name)) if name in names else (200, 200, 200)
            fx0 = tl_x + int((f["start"] - t0) / (t1 - t0) * tl_w)
            fx1 = tl_x + max(int((min(f["end"], t) - t0) / (t1 - t0) * tl_w), fx0 - tl_x + 2)
            cv2.rectangle(canvas, (fx0, tl_y + 4), (fx1, tl_y + tl_h - 4), c, -1)
        for s0, s1 in away_list:
            if s0 <= t:
                ax0 = tl_x + int((s0 - t0) / (t1 - t0) * tl_w)
                ax1 = tl_x + int((min(s1, t) - t0) / (t1 - t0) * tl_w)
                cv2.rectangle(canvas, (ax0, tl_y + tl_h - 8), (max(ax1, ax0 + 2), tl_y + tl_h), AWAY_COL, -1)
        n_blinks = 0
        for b0, _ in blink_list:
            if b0 <= t:
                n_blinks += 1
                bxp = tl_x + int((b0 - t0) / (t1 - t0) * tl_w)
                cv2.line(canvas, (bxp, tl_y), (bxp, tl_y + 8), BLINK_COL, 2)
        n_away = sum(1 for s0, _ in away_list if s0 <= t)
        px = tl_x + int((t - t0) / (t1 - t0) * tl_w)
        cv2.line(canvas, (px, tl_y - 4), (px, tl_y + tl_h + 4), NAVY, 2)
        texts.append(((tl_x + 230, tl_y - 26), "▮ fixation (AOI color)", 13, False, (107, 124, 143)))
        texts.append(((tl_x + 420, tl_y - 26), "| blink", 13, True, rgb(BLINK_COL)))
        texts.append(((tl_x + 500, tl_y - 26), "▬ look-away", 13, True, rgb(AWAY_COL)))
        minutes = max((t - t0) / 60, 1e-6)
        texts.append(((tl_x, tl_y + tl_h + 72),
                      f"Blinks: {n_blinks} ({n_blinks / minutes:.0f}/min)   ·   look-aways: {n_away}",
                      15, True, rgb(INK)))
        dist_line = (f"Distance cues  ·  nose {r['dist_nose_cm']:.1f} cm   iris {r['dist_iris_cm']:.1f} cm   "
                     f"pupil {r['dist_pupil_cm']:.1f} cm" if r["face"] else "Distance cues  ·  no face")
        texts.append(((tl_x, tl_y + tl_h + 18), dist_line, 15, False, rgb(INK)))
        texts.append(((tl_x, tl_y + tl_h + 46),
                      f"Valid frames so far: {100 * np.mean(a['valid'][:i + 1]):.0f}%   ·   "
                      f"calibration: {res['trackers'][p]['calibration']}", 14, False, (107, 124, 143)))

        # dwell bars
        bx, by = SCR_X, 694
        texts.append(((bx, by - 2), "DWELL TIME PER PAGE ZONE (reading phase, live)" if page_mode else "DWELL TIME PER AOI (live)", 13, True, (107, 124, 143)))
        live = dict(dwell)
        if cur is not None:
            name = _timeline_name(timeline_aois, cur, a, page_mode)
            if name:
                live[name] = live.get(name, 0.0) + cur_dur
        shown = names if len(names) <= 9 else sorted(names, key=lambda n: -live.get(n, 0))[:9]
        vmax = max([live.get(n, 0) for n in shown] + [1.0])
        for k, name in enumerate(shown):
            y = by + 26 + k * 38
            v = live.get(name, 0.0)
            texts.append(((bx, y + 4), name, 14, False, rgb(INK)))
            cv2.rectangle(canvas, (bx + 130, y + 4), (bx + 700, y + 26), (236, 232, 228), -1)
            cv2.rectangle(canvas, (bx + 130, y + 4), (bx + 130 + int(570 * v / vmax), y + 26),
                          _palette(names.index(name)), -1)
            texts.append(((bx + 712, y + 4), f"{v:4.1f} s", 14, True, rgb(INK)))

        writer.write(_draw_texts(canvas, texts))
    vid.release()
    card = _end_card(res)
    for _ in range(int(END_CARD_S * fps)):
        writer.write(card)
    writer.release()


def _timeline_name(aois, f, a, page_mode):
    """AOI of a fixation for the dwell bars / timeline; with a page, only fixations made
    while the page was shown count (same rule as the report)."""
    if page_mode and a["phase"][f["i0"]] != "reading":
        return None
    return _aoi_name(aois, f)


def _aoi_name(aois, f):
    hit = pm.aoi_at(aois, f["x"], f["y"])
    return hit["name"] if hit else None


def _palette(k):
    cols = [(141, 139, 15), (214, 127, 29), (30, 135, 232), (91, 69, 214), (160, 98, 125),
            (60, 170, 80), (40, 162, 201), (180, 80, 160), (110, 110, 200), (90, 160, 160),
            (200, 140, 60), (120, 90, 60), (70, 130, 180), (150, 150, 60), (60, 60, 160)]
    return cols[k % len(cols)]


def _phase_label(phase):
    return {"free": "free viewing", "intro": "instructions", "calibration": "calibration",
            "fixation": "fixation / gaze-shift task", "reading": "guided reading",
            "choice_preview": "word trial: pictures", "choice": "word trial: listen and look"
            }.get(phase, phase)


def _draw_texts(canvas, texts):
    img = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(img)
    for (x, y), text, size, bold, color in texts:
        d.text((x, y), str(text), font=font(size, bold), fill=color)
    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)


def _end_card(res):
    p = res["primary"]
    fm = res["trackers"][p]["filters"]["median"]
    fs = fm["fixation"]
    canvas = np.full((H, W, 3), NAVY, np.uint8)
    canvas[150:154, 120:W - 120] = TEAL
    texts = [((120, 70), "SESSION SUMMARY", 44, True, (255, 255, 255)),
             ((120, 172), f"Participant {res['participant']}  ·  {res['duration_s']:.0f} s  ·  "
                          f"primary: tracker {p}  ·  {res['trackers'][p]['calibration']}",
              20, False, (159, 195, 214))]

    def f(v, nd=0):
        return "—" if v is None or not math.isfinite(v) else f"{v:.{nd}f}"

    acc = fm.get("accuracy", {}).get("accuracy_median_deg", math.nan)
    pref = fm.get("pref") or {"n_trials": 0}
    tiles = [("VALID DATA", f(100 * res["valid_share"]), "%"),
             ("FIXATIONS", f(fs["count"]), ""),
             ("MEAN FIXATION", f(fs["mean_ms"]), "ms"),
             ("SHIFT LATENCY", f(fm.get("latency_median_ms", math.nan)), "ms"),
             ("ACCURACY", f(acc, 1), "deg"),
             ("TARGET LOOKING", f(100 * pref["mean_prop_target"]) if pref["n_trials"] else "—", "%"),
             ("BLINK RATE", f(res["blinks"]["rate_per_min"]), "/min"),
             ("DISTANCE", f(res["distance"]["dist_nose_cm"]["median"]), "cm")]
    for k, (label, value, unit) in enumerate(tiles):
        x0, y0 = 120 + (k % 4) * 425, 220 + (k // 4) * 210
        cv2.rectangle(canvas, (x0, y0), (x0 + 400, y0 + 185), (92, 58, 26), -1)
        cv2.rectangle(canvas, (x0, y0), (x0 + 8, y0 + 185), TEAL, -1)
        texts += [((x0 + 30, y0 + 22), label, 22, True, (159, 195, 214)),
                  ((x0 + 30, y0 + 60), value, 80, True, (255, 255, 255)),
                  ((x0 + 42 + int(font(80, True).getlength(value)), y0 + 112), unit, 26, False, (159, 195, 214))]
    dwell = fm.get("page_dwell") or fm["grid_dwell"]
    top = sorted(dwell.items(), key=lambda kv: -kv[1]["dwell"])[:3]
    line = "   ".join(f"{n}: {d['dwell']:.1f} s" for n, d in top if d["dwell"] > 0) or "—"
    look = fm["look_aways"]
    attn = (f"{look['count']} look-aways ({100 * look['share']:.0f}% of time)   ·   "
            f"{res['blinks']['count']} blinks   ·   RT to named picture "
            f"{f(pref.get('rt_ms_median', math.nan))} ms")
    texts += [((120, 660), "MOST ATTENDED", 22, True, (159, 195, 214)),
              ((120, 694), line, 28, False, (255, 255, 255)),
              ((900, 660), "ATTENTION", 22, True, (159, 195, 214)),
              ((900, 694), attn, 22, False, (255, 255, 255)),
              ((120, 790), "TRACKER COMPARISON (median filter)", 22, True, (159, 195, 214))]
    for k, key in enumerate(res["trackers"]):
        texts.append(((120, 826 + 38 * k), f"{key}: {_cmp(res, key)}", 24, False, (255, 255, 255)))
    texts.append(((120, 1010), "Full report: report.html  ·  research use only, not a medical device",
                  18, False, (159, 195, 214)))
    return _draw_texts(canvas, texts)


def _cmp(res, k):
    m = res["trackers"][k]["filters"]["median"]
    acc = m.get("accuracy", {}).get("accuracy_median_deg")
    parts = [f"{m['fixation']['count']} fixations", f"mean {m['fixation']['mean_ms']:.0f} ms"
             if m["fixation"]["count"] else "mean —"]
    if acc is not None and math.isfinite(acc):
        parts.append(f"accuracy {acc:.1f}°")
    if m.get("latency_median_ms") is not None and math.isfinite(m["latency_median_ms"]):
        parts.append(f"latency {m['latency_median_ms']:.0f} ms")
    return "   ·   ".join(parts)
