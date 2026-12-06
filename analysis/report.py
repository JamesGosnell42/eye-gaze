"""Clinical-style HTML report (self-contained: charts are embedded PNGs)."""

import base64
import html
import io
import math

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from analysis import psychometrics as pm  # noqa: E402

INK, MUTED, GRID = "#1b2b3a", "#6b7c8f", "#e3e9ef"
TEAL, NAVY = "#0f8b8d", "#0b2545"
COLOR = {"A": "#1d7fd6", "B": "#e8871e", "C": "#2a9d6f", "truth": "#3c4a57"}

# Indicative adult reference values (lab-grade eye trackers; see report text)
REFERENCE = {
    "fixation_ms": (200, 300, "Mean fixation duration, reading / scene viewing (Rayner, 1998; 2009)"),
    "latency_ms": (150, 250, "Gaze-shift (saccade) latency to a step target, healthy adults"),
    "accuracy_deg": (0.0, 1.0, "Lab-grade tracker accuracy; webcam systems typically 2-5 deg"),
    "valid_pct": (75, 100, "Common data-quality inclusion threshold"),
    "blink_rate": (8, 21, "Spontaneous blink rate at rest, per minute; lower while reading "
                   "(Bentivoglio et al., 1997)"),
    "target_pct": (50, 100, "Looking-while-listening: target looking above chance (50%) "
                   "means the word was recognized (Fernald et al., 2008)"),
}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": GRID,
                     "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "axes.titlesize": 10, "axes.titlecolor": INK})


def _png(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _fmt(v, nd=0, unit=""):
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "—"
    return f"{v:,.{nd}f}{unit}"


def _status(value, ref_key, higher_is_better=None):
    """(label, css class) comparing a value with the reference range."""
    if value is None or not math.isfinite(value):
        return "Not measured", "na"
    lo, hi, _ = REFERENCE[ref_key]
    if lo <= value <= hi:
        return "Within reference", "ok"
    return ("Below reference", "warn") if value < lo else ("Above reference", "warn")


# ---------------------------------------------------------------- canvases

def _screen_canvas(res, page_info, px_w=900):
    """Background image of the screen (page if one was shown) and cm -> px scale."""
    sw, sh = res["screen_cm"]
    px_h = int(px_w * sh / sw)
    s = px_w / sw
    canvas = np.full((px_h, px_w, 3), 245, np.uint8)
    if page_info is not None:
        scale, ox, oy = page_info["layout"]
        spx = page_info["screen_px"]
        k = px_w / spx[0]
        page = cv2.resize(page_info["image"], None, fx=scale * k, fy=scale * k,
                          interpolation=cv2.INTER_AREA)
        y0, x0 = int(oy * k), int(ox * k)
        h, w = min(page.shape[0], px_h - y0), min(page.shape[1], px_w - x0)
        canvas[y0:y0 + h, x0:x0 + w] = page[:h, :w]
    return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB), s


def fig_heatmap(res, aois, page_info, fixations, title):
    canvas, s = _screen_canvas(res, page_info)
    h, w = canvas.shape[:2]
    heat = np.zeros((h, w), np.float32)
    for f in fixations:
        x, y = int(f["x"] * s), int(f["y"] * s)
        if 0 <= x < w and 0 <= y < h:
            heat[y, x] += f["duration"]
    sigma = 1.5 * s * 1.05          # ~1.5 deg at 60 cm
    heat = cv2.GaussianBlur(heat, (0, 0), sigma)
    fig, ax = plt.subplots(figsize=(6.2, 6.2 * h / w))
    ax.imshow(canvas)
    if heat.max() > 0:
        hm = heat / heat.max()
        ax.imshow(np.ma.masked_less(hm, 0.04), cmap="turbo", alpha=0.55, vmin=0, vmax=1)
    _draw_aois(ax, aois, s)
    ax.set_xticks([]), ax.set_yticks([])
    ax.set_title(title)
    return _png(fig)


def fig_scanpath(res, aois, page_info, fixations, title, max_fix=80):
    canvas, s = _screen_canvas(res, page_info)
    h, w = canvas.shape[:2]
    fig, ax = plt.subplots(figsize=(6.2, 6.2 * h / w))
    ax.imshow(canvas, alpha=0.6)
    _draw_aois(ax, aois, s)
    fx = fixations[:max_fix]
    if fx:
        xs, ys = [f["x"] * s for f in fx], [f["y"] * s for f in fx]
        ax.plot(xs, ys, "-", color=NAVY, lw=0.8, alpha=0.6)
        sizes = [30 + 260 * min(f["duration"], 2.0) for f in fx]
        ax.scatter(xs, ys, s=sizes, color=TEAL, alpha=0.55, edgecolor="white", lw=0.8)
        for i, (x, y) in enumerate(zip(xs, ys), 1):
            ax.text(x, y, str(i), ha="center", va="center", fontsize=6, color="white",
                    weight="bold")
    ax.set_xlim(0, w), ax.set_ylim(h, 0)
    ax.set_xticks([]), ax.set_yticks([])
    ax.set_title(title)
    return _png(fig)


def _draw_aois(ax, aois, s):
    for a in aois:
        x0, y0, x1, y1 = a["box"]
        ax.add_patch(plt.Rectangle((x0 * s, y0 * s), (x1 - x0) * s, (y1 - y0) * s, fill=False,
                                   lw=0.6, ec=MUTED, ls="--", alpha=0.7))
        ax.text(x0 * s + 3, y0 * s + 10, a["name"].replace("zone ", "Z"), fontsize=6, color=MUTED)


# ---------------------------------------------------------------- charts

def fig_fixation_hist(fixations):
    d = np.array([f["duration"] for f in fixations]) * 1000
    fig, ax = plt.subplots(figsize=(5.2, 2.6))
    lo, hi, _ = REFERENCE["fixation_ms"]
    ax.axvspan(lo, hi, color=TEAL, alpha=0.12, lw=0, label="reference range")
    if len(d):
        ax.hist(d, bins=np.arange(0, max(d.max(), 600) + 50, 50), color=NAVY, alpha=0.85,
                rwidth=0.9)
        ax.axvline(d.mean(), color=TEAL, lw=1.5, label=f"mean {d.mean():.0f} ms")
    ax.set_xlabel("fixation duration (ms)"), ax.set_ylabel("count")
    ax.legend(frameon=False, fontsize=7)
    ax.set_title("Fixation duration distribution")
    return _png(fig)


def fig_dwell(dwell, truth=None, title="Dwell time per area of interest"):
    names = list(dwell)
    vals = [dwell[k]["dwell"] for k in names]
    fig, ax = plt.subplots(figsize=(5.2, 0.32 * len(names) + 0.9))
    y = np.arange(len(names))
    ax.barh(y, vals, color=TEAL, height=0.6, label="measured")
    if truth:
        ax.scatter([truth.get(k, np.nan) for k in names], y, marker="|", s=180, color=INK,
                   lw=2, label="ground truth", zorder=3)
    ax.set_yticks(y, names), ax.invert_yaxis()
    ax.set_xlabel("seconds")
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    ax.set_title(title)
    return _png(fig)


def fig_timeline(res):
    a = res["_arrays"]
    t = a["t"]
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 3.6), sharex=True)
    for ax, axis, label in ((axes[0], "x", "horizontal (cm)"), (axes[1], "y", "vertical (cm)")):
        if np.isfinite(a[f"t{axis}"]).any():
            ax.plot(t, a[f"t{axis}"], color=COLOR["truth"], lw=1.6, label="target (truth)",
                    drawstyle="steps-post")
        for k in res["trackers"]:
            ax.plot(t, a.get(f"{k}_{axis}", np.full(len(t), np.nan)), color=COLOR[k], lw=0.9, alpha=0.9, label=f"tracker {k}")
        ax.set_ylabel(label)
        ax.grid(axis="y", color=GRID, lw=0.6)
    axes[1].invert_yaxis()                      # screen y grows downward
    axes[0].legend(frameon=False, fontsize=7, ncol=3, loc="upper right")
    axes[1].set_xlabel("time (s)")
    axes[0].set_title("Gaze position over time (calibrated, median filter)")
    return _png(fig)


def fig_distance(res):
    a = res["_arrays"]
    fig, ax = plt.subplots(figsize=(5.2, 2.6))
    for key, arr, label, c in (("n", a["dist"], "nose length 3D (Yoga)", NAVY),
                               ("i", a["dist_iris"], "iris width", TEAL),
                               ("p", a["dist_pupil"], "pupil spacing (Sebastian)", "#9aa7b4")):
        ax.plot(a["t"], arr, lw=1, color=c, label=label)
    ax.set_xlabel("time (s)"), ax.set_ylabel("camera distance (cm)")
    ax.legend(frameon=False, fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.28))
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_title("Viewing distance: three independent estimates")
    return _png(fig)


def fig_quality(res):
    reasons = res["reasons"]
    labels = list(reasons)
    vals = [reasons[k] for k in labels]
    colors = [TEAL if k == "ok" else c for k, c in
              zip(labels, ["#e8871e", "#d64545", "#9aa7b4", "#6b7c8f", "#c9a227", "#7d5ba6"] * 3)]
    fig, ax = plt.subplots(figsize=(2.8, 2.6))
    ax.pie(vals, colors=colors, startangle=90, counterclock=False,
           wedgeprops={"width": 0.32, "edgecolor": "white"})
    ax.text(0, 0, f"{100 * res['valid_share']:.0f}%\nvalid", ha="center", va="center",
            fontsize=11, weight="bold", color=INK)
    ax.legend([f"{k} ({v})" for k, v in zip(labels, vals)], frameon=False, fontsize=6,
              loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=2)
    ax.set_title("Frame validity")
    return _png(fig)


def fig_latency(lat_ms):
    g = np.array([x for x in lat_ms if x is not None and math.isfinite(x)])
    fig, ax = plt.subplots(figsize=(5.2, 2.4))
    lo, hi, _ = REFERENCE["latency_ms"]
    ax.axvspan(lo, hi, color=TEAL, alpha=0.12, lw=0, label="reference range")
    if len(g):
        ax.hist(g, bins=np.arange(0, 1050, 66.7), color=NAVY, rwidth=0.9)
        ax.axvline(np.median(g), color=TEAL, lw=1.5, label=f"median {np.median(g):.0f} ms")
    ax.set_xlabel("time to initiate gaze shift (ms)"), ax.set_ylabel("trials")
    ax.legend(frameon=False, fontsize=7)
    ax.set_title("Gaze-shift latency (target onsets)")
    return _png(fig)


def fig_preferential(pref):
    """Share of looks on the named picture, by time from the word onset."""
    fig, ax = plt.subplots(figsize=(5.2, 2.8))
    ct, cp = np.array(pref["curve_t"]) * 1000, np.array(pref["curve_p"], float)
    lo, hi = pm.PL_WINDOW_S
    ax.axvspan(lo * 1000, hi * 1000, color=TEAL, alpha=0.10, lw=0, label="analysis window")
    ax.axhline(0.5, color=MUTED, lw=0.8, ls="--", label="chance")
    ax.plot(ct, cp, color=NAVY, lw=1.8, marker="o", ms=3, label="target looking")
    if math.isfinite(pref.get("rt_ms_median", math.nan)):
        ax.axvline(pref["rt_ms_median"], color="#e8871e", lw=1.2,
                   label=f"median RT {pref['rt_ms_median']:.0f} ms")
    ax.set_ylim(-0.03, 1.03), ax.set_xlim(0, ct[-1] + 50 if len(ct) else 2500)
    ax.set_xlabel("time from word onset (ms)"), ax.set_ylabel("P(look at target)")
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.legend(frameon=False, fontsize=7, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    ax.set_title("Looking-while-listening curve")
    return _png(fig)


def fig_attention(res, look):
    """Session strip: valid gaze, look-aways and blinks over time."""
    a = res["_arrays"]
    t = a["t"]
    fig, ax = plt.subplots(figsize=(10.5, 1.5))
    rows = (("blinks", [(b[0], b[0] + b[1]) for b in res["blinks"]["blinks"]], "#7d5ba6"),
            ("look-aways", look["episodes"], "#d64545"),
            ("face found", _runs(t, a["face"]), TEAL))
    for y, (label, spans, color) in enumerate(rows):
        for s0, s1 in spans:
            ax.barh(y, max(s1 - s0, 0.06), left=s0, height=0.6, color=color, lw=0)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.set_xlim(t[0], t[-1]), ax.set_xlabel("time (s)")
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_title("Attention over the session")
    return _png(fig)


def _runs(t, mask):
    out, start = [], None
    for i, m in enumerate(mask):
        if m and start is None:
            start = t[i]
        if not m and start is not None:
            out.append((start, t[i]))
            start = None
    if start is not None:
        out.append((start, t[-1]))
    return out


def fig_benchmark(res):
    """The research question: does better CV accuracy mean better psychometrics?"""
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 2.8))
    specs = (("fixation_duration_error_ms", "fixation duration error (ms)"),
             ("dwell_mae_s", "dwell time error (s)"),
             ("lag_s", "temporal lag (ms)"))
    markers = {"raw": "o", "median": "s", "ema": "^", "dead_zone": "D", "snap": "P"}
    for ax, (key, label) in zip(axes, specs):
        for k, tres in res["trackers"].items():
            for f, fm in tres["filters"].items():
                acc = fm.get("accuracy", {}).get("accuracy_median_deg", np.nan)
                v = fm.get(key, np.nan)
                v = v * 1000 if key == "lag_s" and v is not None else v
                if v is not None and math.isfinite(acc) and math.isfinite(v):
                    ax.scatter(acc, v, color=COLOR[k], marker=markers[f], s=40,
                               label=f"{k} · {f}")
        ax.set_xlabel("accuracy, median error (deg)"), ax.set_ylabel(label)
        ax.grid(color=GRID, lw=0.6)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=6.5, ncol=10, loc="lower center",
               bbox_to_anchor=(0.5, -0.12))
    fig.suptitle("CV accuracy vs psychometric error (each point: tracker × filter)",
                 fontsize=10, weight="bold", color=INK)
    fig.tight_layout()
    return _png(fig)


# ---------------------------------------------------------------- HTML

CSS = """
*{box-sizing:border-box}body{margin:0;background:#eef2f5;color:#1b2b3a;
font:14px/1.5 -apple-system,'Segoe UI',Roboto,'DejaVu Sans',sans-serif}
.page{max-width:1080px;margin:24px auto;background:#fff;box-shadow:0 2px 14px rgba(11,37,69,.08)}
header{background:#0b2545;color:#fff;padding:22px 32px;display:flex;justify-content:space-between;
align-items:center;border-bottom:4px solid #0f8b8d}
header h1{margin:0;font-size:22px;letter-spacing:.3px}header .sub{color:#9fc3d6;font-size:12px}
.badge{border:1px solid #9fc3d6;color:#d7ecf5;font-size:11px;padding:3px 9px;border-radius:3px;
letter-spacing:1px;text-transform:uppercase}
section{padding:20px 32px;border-bottom:1px solid #e3e9ef}
h2{font-size:13px;letter-spacing:1.2px;text-transform:uppercase;color:#0f8b8d;margin:0 0 12px}
.info{display:grid;grid-template-columns:repeat(4,1fr);gap:10px 24px;font-size:13px}
.info div span{display:block;color:#6b7c8f;font-size:11px;text-transform:uppercase;letter-spacing:.6px}
.tiles{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}
.tile{border:1px solid #e3e9ef;border-left:4px solid #0f8b8d;padding:12px 14px;border-radius:3px}
.tile .k{font-size:11px;color:#6b7c8f;text-transform:uppercase;letter-spacing:.6px}
.tile .v{font-size:26px;font-weight:700;color:#0b2545;margin:2px 0}
.tile .v small{font-size:13px;color:#6b7c8f;font-weight:400}
.chip{display:inline-block;font-size:10.5px;padding:2px 8px;border-radius:10px;font-weight:600}
.ok{background:#dff3ee;color:#0b6b5c}.warn{background:#fdeedd;color:#9a5200}
.na{background:#eef1f4;color:#6b7c8f}
table{width:100%;border-collapse:collapse;font-size:12.5px}
th{text-align:left;color:#6b7c8f;font-weight:600;font-size:11px;text-transform:uppercase;
letter-spacing:.5px;border-bottom:2px solid #e3e9ef;padding:6px 8px}
td{padding:6px 8px;border-bottom:1px solid #eef1f4;font-variant-numeric:tabular-nums}
tr.best td{background:#f2faf8;font-weight:600}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:18px;align-items:start}
.grid3{display:grid;grid-template-columns:0.8fr 1.5fr 1.1fr;gap:16px;align-items:start}
.donut{max-width:240px;margin:auto}
img{max-width:100%;display:block}
.note{font-size:12px;color:#6b7c8f}
footer{padding:16px 32px;font-size:11px;color:#6b7c8f;background:#f7f9fb}
@media(max-width:760px){.info,.tiles,.grid2,.grid3{grid-template-columns:1fr}}
"""


def _tile(label, value, unit, status):
    text, cls = status
    return (f'<div class="tile"><div class="k">{label}</div><div class="v">{value}'
            f'<small> {unit}</small></div><span class="chip {cls}">{text}</span></div>')


def write_report(path, res, aois_page, page_info):
    p = res["primary"]
    tp = res["trackers"][p]
    fm = tp["filters"]["median"]
    fix = res["_arrays"][f"{p}_fix"]
    fs = fm["fixation"]
    sw, sh = res["screen_cm"]
    grid = pm.grid_aois(sw, sh)
    truth = res["has_truth"]
    reading_fix = [f for f in fix if res["_arrays"]["phase"][f["i0"]] == "reading"]
    use_page = bool(aois_page) and len(reading_fix) > 0
    aois = aois_page if use_page else grid
    dwell = fm["page_dwell"] if use_page else fm["grid_dwell"]
    top = max(dwell.items(), key=lambda kv: kv[1]["dwell"]) if dwell else (None, None)

    bl = res["blinks"]
    look = fm["look_aways"]
    pref = fm.get("pref") or {"n_trials": 0}
    pref_pct = 100 * pref["mean_prop_target"] if pref["n_trials"] else math.nan
    acc = fm.get("accuracy", {}).get("accuracy_median_deg", math.nan) if truth else math.nan
    lat = fm.get("latency_median_ms", math.nan) if truth else math.nan
    fix_mean = fs["mean_ms"]
    fix_status = _status(fix_mean, "fixation_ms") if not truth else \
        ("Task-driven (compare with truth)", "na")
    tiles = "".join([
        _tile("Valid data", _fmt(100 * res["valid_share"]), "%",
              _status(100 * res["valid_share"], "valid_pct")),
        _tile("Mean fixation duration", _fmt(fix_mean), "ms", fix_status),
        _tile("Fixations", _fmt(fs["count"]), f"({_fmt(fs['rate_per_s'], 1)}/s)",
              ("Detected (I-DT, 2°/100 ms)", "na")),
        _tile("Gaze-shift latency (median)", _fmt(lat), "ms", _status(lat, "latency_ms")),
        _tile("Accuracy (median error)", _fmt(acc, 1), "deg", _status(acc, "accuracy_deg")),
        _tile("Viewing distance", _fmt(res["distance"]["dist_nose_cm"]["median"]), "cm",
              ("From 3D nose length", "na")),
        _tile("Blink rate", _fmt(bl["rate_per_min"], 1), "/min",
              _status(bl["rate_per_min"], "blink_rate")),
        _tile("Look-aways", _fmt(look["count"]), f"({_fmt(100 * look['share'])}% of time)",
              ("Off screen or face lost ≥ 200 ms", "na")),
        _tile("Target looking (word trials)", _fmt(pref_pct), "%",
              _status(pref_pct, "target_pct")),
    ])

    info = "".join(f"<div><span>{k}</span>{html.escape(str(v))}</div>" for k, v in [
        ("Participant", res["participant"]), ("Generated", res["generated"]),
        ("Recording", res["source"].replace("\\", "/").split("/")[-2 if truth else -1]),
        ("Duration", f"{res['duration_s']:.1f} s · {res['n_frames']} frames"),
        ("Camera", f"{res['frame_size'][0]}×{res['frame_size'][1]} @ {res['video_fps']:.0f} fps"),
        ("Screen", f"{sw:g} × {sh:g} cm"),
        ("Primary tracker", TRACKER_LABEL[p]),
        ("Calibration", tp["calibration"]),
        ("Face detection", res.get("detection", "MediaPipe on every frame")),
        ("Trackers compared", ", ".join(res["trackers"]) + "".join(
            f" (not {k}: {v})" for k, v in res.get("skipped", {}).items())),
    ])

    # benchmark table
    rows_html = []
    for k, tres in res["trackers"].items():
        for f, m in tres["filters"].items():
            a = m.get("accuracy", {})
            cells = [f"Tracker {k}", f, _fmt(a.get("accuracy_median_deg"), 2),
                     _fmt(a.get("precision_rms_deg"), 2), _fmt(m["fixation"]["count"]),
                     _fmt(m["fixation"]["mean_ms"]),
                     _fmt(m.get("fixation_duration_error_ms")),
                     _fmt(m.get("latency_median_ms")),
                     _fmt(None if m.get("lag_s") is None else m["lag_s"] * 1000),
                     _fmt(m.get("dwell_mae_s"), 2)]
            cls = ' class="best"' if (k == p and f == "median") else ""
            rows_html.append(f"<tr{cls}>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")
    bench = ("<table><tr><th>Tracker</th><th>Filter</th><th>Accuracy °</th><th>Precision °</th>"
             "<th>Fixations</th><th>Mean fix ms</th><th>Fix-dur error ms</th>"
             "<th>Latency ms</th><th>Lag ms</th><th>Dwell error s</th></tr>"
             + "".join(rows_html) + "</table>")

    true_dwell = res.get("true_dwell") or {}
    dwell_rows = "".join(
        f"<tr><td>{html.escape(name)}</td><td>{_fmt(d['dwell'], 2)}</td>"
        f"<td>{_fmt(100 * d['share'])}%</td><td>{d['fixations']}</td><td>{d['visits']}</td>"
        f"<td>{_fmt(d['first'], 2)}</td>"
        + (f"<td>{_fmt(true_dwell.get(name), 2)}</td>" if use_page and true_dwell else "")
        + "</tr>" for name, d in dwell.items())
    dwell_table = ("<table><tr><th>AOI</th><th>Dwell s</th><th>Share</th><th>Fixations</th>"
                   "<th>Visits</th><th>First fixation s</th>"
                   + ("<th>True dwell s</th>" if use_page and true_dwell else "")
                   + "</tr>" + dwell_rows + "</table>")

    dist = res["distance"]
    dist_rows = "".join(
        f"<tr><td>{label}</td><td>{_fmt(dist[k]['median'], 1)}</td><td>{_fmt(dist[k]['sd'], 1)}</td>"
        f"<td>{_fmt(dist[k]['jitter_rms'], 2)}</td></tr>"
        for k, label in (("dist_nose_cm", "Nose length, 3D (Yoga)"), ("dist_iris_cm", "Iris width"),
                         ("dist_pupil_cm", "Pupil spacing (Sebastian)")))

    hm_fix = reading_fix if use_page else fix
    region = "reading page" if use_page else "screen"
    figs = {
        "heat": fig_heatmap(res, aois, page_info if use_page else None, hm_fix,
                            f"Attention heatmap ({region})"),
        "scan": fig_scanpath(res, aois, page_info if use_page else None, hm_fix,
                             f"Scanpath ({region}; circle size = duration)"),
        "hist": fig_fixation_hist(fix),
        "dwell": fig_dwell(dwell, true_dwell if use_page else None),
        "time": fig_timeline(res),
        "dist": fig_distance(res),
        "qual": fig_quality(res),
    }
    lat_html = ""
    bench_fig = ""
    if truth:
        figs["lat"] = fig_latency(fm.get("latencies_ms", []))
        lat_html = (f'<div class="grid2"><img src="{figs["lat"]}"><div class="note">'
                    f'Detected a gaze shift on {fm.get("latency_detected", 0)} of '
                    f'{len(fm.get("latencies_ms", []))} target jumps (gaze moved &gt; '
                    f'{pm.LATENCY_MOVE_DEG:g}° from its pre-onset position within '
                    f'{pm.LATENCY_MAX_S * 1000:.0f} ms). Resolution is one camera frame '
                    f'(±{1000 / res["video_fps"]:.0f} ms); display delay is not subtracted.'
                    f'<br><br>Temporal alignment (lag of gaze behind the target, best '
                    f'cross-correlation): <b>{_fmt(None if fm.get("lag_s") is None else fm["lag_s"] * 1000)} ms</b>'
                    f' (r = {_fmt(fm.get("lag_r"), 2)}).</div></div>')
        bench_fig = f'<img src="{fig_benchmark(res)}">'

    figs["attn"] = fig_attention(res, look)
    pref_html = ""
    if pref["n_trials"]:
        figs["pref"] = fig_preferential(pref)
        trial_rows = "".join(
            f"<tr><td>{i + 1}</td><td>{html.escape(str(tr.get('cue', '')))}</td>"
            f"<td>{_fmt(100 * tr['prop_target'], 0, '%') if math.isfinite(tr['prop_target']) else 'no looks'}</td>"
            f"<td>{ {'T': 'target', 'D': 'distractor'}.get(tr['start'], 'elsewhere') }</td>"
            f"<td>{_fmt(tr['rt'] * 1000 if math.isfinite(tr['rt']) else None)}</td></tr>"
            for i, tr in enumerate(pref["trials"]))
        pref_html = (
            '<section><h2>Word recognition (looking-while-listening)</h2><div class="grid2">'
            f'<img src="{figs["pref"]}"><div><p class="note">Two pictures are shown, then one is '
            f'named. Looking at the named picture more than half of the time from '
            f'{pm.PL_WINDOW_S[0] * 1000:.0f} to {pm.PL_WINDOW_S[1] * 1000:.0f} ms after the word '
            f'means it was recognized. Mean target looking <b>{_fmt(pref_pct)}%</b> over '
            f'{pref["n_trials"]} trials; median reaction time (trials starting off the target) '
            f'<b>{_fmt(pref["rt_ms_median"])} ms</b>.</p><table><tr><th>#</th><th>Word</th>'
            f'<th>Target looking</th><th>Gaze at onset</th><th>RT ms</th></tr>{trial_rows}'
            '</table></div></div></section>')
    attn_html = (
        '<section><h2>Attention and blinks</h2>'
        f'<img src="{figs["attn"]}"><p class="note">{bl["count"]} blinks '
        f'({_fmt(bl["rate_per_min"], 1)} per minute, mean {_fmt(bl["mean_ms"])} ms); '
        f'{bl["long_closures"]} eye closures longer than 500 ms. {look["count"]} look-aways '
        f'totalling {_fmt(look["total_s"], 1)} s ({_fmt(100 * look["share"])}% of the session), '
        f'mean {_fmt(look["mean_s"], 2)} s. A look-away is gaze more than 1 cm off the screen or '
        'no face in view for at least 200 ms; blinks come from the eye-openness check and are '
        'not counted as look-aways.</p></section>')

    ref_rows = "".join(f"<tr><td>{v[2]}</td><td>{v[0]:g}–{v[1]:g}</td></tr>"
                       for v in REFERENCE.values())

    doc = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Gaze Psychometrics Report</title><style>{CSS}</style></head><body><div class="page">
<header><div><h1>Gaze Psychometrics Report</h1>
<div class="sub">Point-of-Gaze in Language Learning · CS 5330 · webcam eye tracking</div></div>
<div class="badge">Research use only</div></header>

<section><h2>Session</h2><div class="info">{info}</div></section>

<section><h2>Summary of findings</h2><div class="tiles">{tiles}</div>
<p class="note">Reference ranges are indicative literature values for lab-grade eye trackers
and healthy adults; webcam measurements at {res['video_fps']:.0f} fps are coarser.
{'This session has ground truth from the target task.' if truth else
 'No ground truth for this recording: accuracy, latency and alignment need a target-task session.'}
</p></section>

<section><h2>Attention map</h2><div class="grid2"><img src="{figs['heat']}"><img src="{figs['scan']}"></div></section>

<section><h2>Fixations and dwell time</h2><div class="grid2"><div><img src="{figs['hist']}">
<p class="note">{fs['count']} fixations, mean {_fmt(fs['mean_ms'])} ms, median {_fmt(fs['median_ms'])} ms,
SD {_fmt(fs['sd_ms'])} ms. Most attended AOI: <b>{html.escape(str(top[0]))}</b>
({_fmt(100 * top[1]['share'] if top[1] else None)}% of fixation time).</p></div>
<img src="{figs['dwell']}"></div>{dwell_table}</section>

{'<section><h2>Gaze-shift latency and temporal alignment</h2>' + lat_html + '</section>' if truth else ''}

{pref_html}

{attn_html}

<section><h2>Gaze trace</h2><img src="{figs['time']}"></section>

<section><h2>Signal quality and viewing distance</h2><div class="grid3">
<img class="donut" src="{figs['qual']}"><img src="{figs['dist']}"><table><tr><th>Distance cue</th><th>Median cm</th>
<th>SD</th><th>Jitter</th></tr>{dist_rows}</table></div></section>

<section><h2>Benchmark: trackers × filters</h2>{bench}{bench_fig}
<p class="note">Highlighted row = values used in the summary. Accuracy and precision use the
fixation-task samples after the first {400} ms of each dot (not used for calibration).
Fixation-duration error compares the longest fixation on each dot with how long the dot was
shown; dwell error compares page-zone dwell with how long each zone was highlighted.</p></section>

<section><h2>Methods</h2><p class="note">One MediaPipe FaceLandmarker result per frame feeds
every estimate ({html.escape(res.get("detection", "MediaPipe on every frame"))}; in tracking
mode the face mesh is carried between detections by pyramidal Lucas-Kanade optical flow with
a forward-backward check, and re-detected whenever a frame fails validity). Validity: landmark plausibility, head turn, eye covered, jumps (Yoga) and blinks.
Distance: focal length (James's setup) × known size / size in pixels, for the 3D nose length,
iris width (11.7 mm) and pupil spacing (63 mm). Tracker A: eye-in-head angles and ray-screen
intersection (James). Tracker B: PoG2 iris-shift and head-turn chain (Sebastian), sharing the
same landmarks and config. Tracker C: horizontal and vertical iris position ratios mapped
to the screen with a linear fit to the calibration dots (Yoga, landmarks/gaze.py). Gaze is calibrated per tracker ({html.escape(tp['calibration'])}),
short gaps (≤ {pm.MAX_GAP_S * 1000:.0f} ms) are bridged, then fixations are found with a
dispersion threshold of {pm.FIX_MAX_DISPERSION_DEG:g}° and a minimum of
{pm.FIX_MIN_DURATION_S * 1000:.0f} ms. Filters compared: raw, 5-sample median, EMA (α 0.3),
PoG2 dead-zone chain, and snapping to the AOI centre.</p>
<table><tr><th>Reference</th><th>Range</th></tr>{ref_rows}</table></section>

<footer>Generated {res['generated']} by analysis/analyze_video.py · not a medical device;
for research and teaching only · Team: James Gosnell, Sebastian, Yoga Kasireddy</footer>
</div></body></html>"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(doc)


TRACKER_LABEL = {"A": "A — eyeangle + eyeposition", "B": "B — PoG2 chain",
                 "C": "C — iris ratios (gaze.py)"}
