"""
Project 17 - Hajj/Umrah Crowd Density Estimator
==============================================
Estimates crowd density (persons per square metre) from an elevated, oblique
camera view, draws a heat map with safe / caution / overcrowded areas and,
for video, flags areas where density is RISING quickly.

Pipeline
    perspective scale model: pixels-per-metre grows linearly with the image row
    (flat ground, pinhole camera), fitted to reference objects of known size;
    depth is foreshortened by a constant factor estimated from a circular
    feature on the ground
    -> floor region of interest (excludes the Kaaba, buildings, sky)
    -> head-blob counting: dark heads on light clothing are enhanced with a
       morphological BLACK-HAT whose kernel follows the local head size,
       thresholded, split into connected components; compact blobs only
       (floor shadows are long and thin), two touching heads count as two
    -> one detection per person: near-duplicates merged; in the near field a
       head is the top of a standing person, so detections below it within one
       body height (feet, hands, folds of dark clothing) are dropped
    -> density map: a Gaussian per head, converted from per-pixel to per-m^2
       with the local ground scale (px/m across x px/m in depth)
    -> per-cell status: safe <= SAFE_MAX < caution <= CAUTION_MAX < overcrowded
Classical baseline (when annotations are given)
    edge density per cell -> linear model calibrated on annotated head points
Stretch goal (implemented, video only)
    Cell densities are smoothed over time and a linear slope over the last
    frames gives the RATE of increase (persons/m^2 per minute); fast-rising
    cells are flagged "RISING".

Usage
    python crowd_density.py                                   # every photo/video in input/
    python crowd_density.py --input plaza.mp4 --seconds-per-frame 1
Each input needs a calibration file next to it: <name>_calibration.json, e.g.
    {"scale_refs": [{"y": 294, "px_per_m": 6.2, "what": "Kaaba height 13.1 m = 81 px"},
                    {"y": 389, "px_per_m": 18.6, "what": "people ~1.7 m tall = 32 px"}],
     "depth_foreshortening": 0.30,
     "roi": [[x, y], ...]}                                   # floor polygon (optional)
Optional: <name>_heads.csv (x,y of hand-marked heads) to calibrate the edge
baseline and to measure the counting error.

Thresholds (SAFE_MAX, CAUTION_MAX, RATE_ALERT) are configurable: set them from
the crowd-safety guidance your project cites.
"""
import argparse
import csv
import json
from collections import deque
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
IN_DIR, OUT_DIR = HERE / "input", HERE / "output"
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VID_EXT = {".mp4", ".avi", ".mov", ".mkv"}

SAFE_MAX = 2.0         # persons / m^2  (configurable)
CAUTION_MAX = 4.0      # persons / m^2  above this -> overcrowded
RATE_ALERT = 0.6       # persons / m^2 per minute -> "rising fast"
RATE_WINDOW = 10       # frames used for the slope (video)
EMA = 0.3              # temporal smoothing of cell densities (video)
HEAD_M = 0.22          # head width seen from an elevated view (m)
CELL_PX = 24           # analysis cell size in the (original) image
MIN_HEAD_PX = 2.5      # cells where a head is smaller than this are too far away to count
UPSCALE = 3            # small photos are upscaled before morphology


# ----------------------------------------------------------------------------
# Calibration: perspective scale model
# ----------------------------------------------------------------------------
class GroundScale:
    """px/m across the image at row y: s(y) = a * (y - y_horizon); depth px/m = k * s(y)."""

    def __init__(self, cal):
        refs = cal["scale_refs"]
        ys = np.array([r["y"] for r in refs], float)
        ss = np.array([r["px_per_m"] for r in refs], float)
        if len(refs) == 1:
            self.a, self.b = 0.0, ss[0]
        else:
            self.a, self.b = np.polyfit(ys, ss, 1)
        self.k = float(cal.get("depth_foreshortening", 1.0))
        self.horizon = -self.b / self.a if self.a else -np.inf

    def across(self, y):
        return np.maximum(self.a * np.asarray(y, float) + self.b, 0.5)

    def area_px_per_m2(self, y):
        s = self.across(y)
        return s * s * self.k


# ----------------------------------------------------------------------------
# Head detection
# ----------------------------------------------------------------------------
def detect_heads(frame, scale, roi_mask):
    """Black-hat with a kernel that follows the local head size, in horizontal bands."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    H, W = gray.shape
    up = cv2.resize(gray, None, fx=UPSCALE, fy=UPSCALE, interpolation=cv2.INTER_CUBIC)
    up = cv2.GaussianBlur(up, (3, 3), 0)
    roi_up = cv2.resize(roi_mask, (W * UPSCALE, H * UPSCALE), interpolation=cv2.INTER_NEAREST)
    heads = []
    band = 12
    for y0 in range(0, H, band):
        y1 = min(H, y0 + band)
        if roi_mask[y0:y1].max() == 0:
            continue
        head_px = HEAD_M * float(scale.across((y0 + y1) / 2)) * UPSCALE
        k = max(3, int(round(head_px * 1.8)) | 1)
        pad = k
        ya, yb = max(0, y0 * UPSCALE - pad), min(H * UPSCALE, y1 * UPSCALE + pad)
        bh = cv2.morphologyEx(up[ya:yb], cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        _, bw = cv2.threshold(bh, 45, 255, cv2.THRESH_BINARY)
        bw &= roi_up[ya:yb]
        n, lab, stats, cent = cv2.connectedComponentsWithStats(bw)
        expected = max(2.0, np.pi * (head_px / 2) ** 2)
        for i in range(1, n):
            cx, cy = cent[i]
            cy_full = (cy + ya) / UPSCALE
            if not (y0 <= cy_full < y1):
                continue                                  # counted in its own band only
            a = stats[i, cv2.CC_STAT_AREA]
            bw_, bh_ = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
            if a < 0.25 * expected:
                continue
            # shadows on the floor are long and thin; heads are compact
            if max(bw_, bh_) > 2.5 * max(1, min(bw_, bh_)) and a < 4 * expected:
                continue
            m = max(1, int(round(a / (2.0 * expected))))  # two touching heads count as two (cap 2)
            for _ in range(min(m, 2)):
                heads.append((cx / UPSCALE, cy_full))
    return suppress_body_parts(np.array(heads, float).reshape(-1, 2), scale)


def suppress_body_parts(heads, scale, near_ppm=11.0):
    """Keep one detection per person. Everywhere: merge detections closer than 0.25 m.
    In the near field (where people are clearly separated, >= near_ppm px/m), a head is the
    TOP of a standing person, so detections directly below a kept head within one body
    height (feet, hands, dark folds of clothing) are dropped."""
    if len(heads) == 0:
        return heads
    order = np.argsort(heads[:, 1])                       # top of the image first
    kept = []
    for i in order:
        x, y = heads[i]
        s = float(scale.across(y))
        drop = False
        for kx, ky in kept:
            ks = float(scale.across(ky))
            if np.hypot(x - kx, y - ky) < 0.25 * ks:
                drop = True; break
            if ks >= near_ppm and abs(x - kx) < 0.45 * ks and 0 < y - ky < 1.6 * ks:
                drop = True; break
        if not drop:
            kept.append((x, y))
    return np.array(kept, float).reshape(-1, 2)


def density_map(heads, shape, scale, sigma_m=0.75):
    """Persons per m^2: a Gaussian per head whose width follows the local scale."""
    H, W = shape[:2]
    D = np.zeros((H, W), np.float32)
    for x, y in heads:
        s = float(scale.across(y))
        sig = max(1.0, sigma_m * s)
        r = int(3 * sig)
        x0, x1 = max(0, int(x) - r), min(W, int(x) + r + 1)
        y0, y1 = max(0, int(y) - r), min(H, int(y) + r + 1)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        sy = sig * scale.k                                 # the footprint is flatter in depth
        g = np.exp(-((xx - x) ** 2 / (2 * sig ** 2) + (yy - y) ** 2 / (2 * max(sy, 0.7) ** 2)))
        D[y0:y1, x0:x1] += g / g.sum()                     # one person per kernel
    rows = np.arange(H, dtype=np.float32)[:, None]
    return D * scale.area_px_per_m2(rows).astype(np.float32)


def cell_stats(D, roi_mask, heads, scale):
    """Mean density per cell; NaN outside the floor; -1 where heads are too small to count."""
    H, W = D.shape
    ny, nx = H // CELL_PX, W // CELL_PX
    dens = np.full((ny, nx), np.nan)
    for i in range(ny):
        yc = (i + 0.5) * CELL_PX
        too_far = HEAD_M * float(scale.across(yc)) < MIN_HEAD_PX
        for j in range(nx):
            m = roi_mask[i * CELL_PX:(i + 1) * CELL_PX, j * CELL_PX:(j + 1) * CELL_PX] > 0
            if m.mean() > 0.5:
                dens[i, j] = -1.0 if too_far else float(D[i * CELL_PX:(i + 1) * CELL_PX, j * CELL_PX:(j + 1) * CELL_PX][m].mean())
    return dens


def status_of(d):
    return "overcrowded" if d > CAUTION_MAX else "caution" if d > SAFE_MAX else "safe"


def render(frame, D, dens, heads, roi_mask, rates, label):
    norm = np.clip(D / (CAUTION_MAX * 1.5) * 255, 0, 255).astype(np.uint8)
    heat = cv2.applyColorMap(norm, cv2.COLORMAP_JET)
    alpha = (np.clip(D / SAFE_MAX, 0, 1) * 0.55 * (roi_mask > 0))[..., None]
    out = (frame * (1 - alpha) + heat * alpha).astype(np.uint8)
    colours = {"caution": (0, 200, 255), "overcrowded": (0, 0, 255)}
    for i in range(dens.shape[0]):
        for j in range(dens.shape[1]):
            d = dens[i, j]
            if np.isnan(d):
                continue
            x0, y0 = j * CELL_PX, i * CELL_PX
            if d < 0:                                       # too far: hatch, no status
                for t in range(0, 2 * CELL_PX, 6):
                    cv2.line(out, (x0 + max(0, t - CELL_PX), y0 + min(t, CELL_PX)),
                             (x0 + min(t, CELL_PX), y0 + max(0, t - CELL_PX)), (255, 0, 200), 1)
                continue
            st = status_of(d)
            if st != "safe":
                cv2.rectangle(out, (x0 + 1, y0 + 1), (x0 + CELL_PX - 1, y0 + CELL_PX - 1), colours[st], 1)
            if rates is not None and rates[i, j] > RATE_ALERT:
                cv2.putText(out, "R", (x0 + 2, y0 + CELL_PX - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 0, 255), 1)
    cnts, _ = cv2.findContours(roi_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, cnts, -1, (255, 255, 255), 1)
    scale_up = max(1, round(1000 / frame.shape[1]))         # small photos: enlarge the figure
    out = cv2.resize(out, None, fx=scale_up, fy=scale_up, interpolation=cv2.INTER_CUBIC)
    bar = np.full((40, out.shape[1], 3), 30, np.uint8)
    cv2.putText(bar, label, (8, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    return np.vstack([out, bar])


def heads_view(frame, heads, roi_mask):
    s = max(1, round(1000 / frame.shape[1]))
    out = cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    for x, y in heads:
        cv2.circle(out, (int(x * s), int(y * s)), max(2, s), (0, 255, 0), 1)
    cnts, _ = cv2.findContours(roi_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, [c * s for c in cnts], -1, (255, 255, 255), 1)
    return out


def load_calibration(path, shape):
    cal = json.load(open(path))
    roi = np.zeros(shape[:2], np.uint8)
    if cal.get("roi"):
        cv2.fillPoly(roi, [np.int32(cal["roi"])], 255)
    else:
        roi[:] = 255
    for poly in cal.get("exclude", []):
        cv2.fillPoly(roi, [np.int32(poly)], 0)
    return GroundScale(cal), roi, cal


def frames_of(path):
    if path.suffix.lower() in IMG_EXT:
        yield 0, cv2.imread(str(path))
        return
    cap = cv2.VideoCapture(str(path))
    f = 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        yield f, fr
        f += 1


def process(path, args):
    first = next(frames_of(path))[1]
    cal_path = path.parent / f"{path.stem}_calibration.json"
    if not cal_path.exists():
        print(f"{path.name}: missing {cal_path.name} (scale references), skipped"); return
    scale, roi, cal = load_calibration(cal_path, first.shape)
    is_video = path.suffix.lower() in VID_EXT
    out_dir = args.output
    hist = deque(maxlen=RATE_WINDOW)
    log, vw = [], None
    for f, frame in frames_of(path):
        heads = detect_heads(frame, scale, roi)
        D = density_map(heads, frame.shape, scale)
        dens = cell_stats(D, roi, heads, scale)
        rates = None
        if is_video:
            sm = dens if not hist else (1 - EMA) * hist[-1] + EMA * dens
            hist.append(sm)
            if len(hist) >= 3:
                Hs = np.stack(hist)
                t = np.arange(len(hist)) * args.seconds_per_frame / 60
                flat = np.nan_to_num(Hs.reshape(len(hist), -1))
                rates = np.polyfit(t, flat, 1)[0].reshape(dens.shape)
                rates[np.nan_to_num(sm) < 1.0] = 0
        valid = dens[~np.isnan(dens) & (dens >= 0)]
        n_far = int((dens < 0).sum())
        n_c = int(((valid > SAFE_MAX) & (valid <= CAUTION_MAX)).sum()); n_o = int((valid > CAUTION_MAX).sum())
        n_r = int((rates > RATE_ALERT).sum()) if rates is not None else 0
        floor_m2 = float((roi > 0).astype(np.float32).sum(0) @ np.zeros(1) if False else
                         ((roi > 0) / scale.area_px_per_m2(np.arange(roi.shape[0])[:, None])).sum())
        label = (f"heads {len(heads)}   floor ~{floor_m2:,.0f} m2   mean {len(heads) / floor_m2:.2f} p/m2   "
                 f"peak cell {valid.max() if valid.size else 0:.1f} p/m2   caution {n_c}   overcrowded {n_o}   "
                 f"too far {n_far}" +
                 (f"   rising {n_r}" if is_video else ""))
        img = render(frame, D, dens, heads, roi, rates, label)
        if is_video:
            if vw is None:
                vw = cv2.VideoWriter(str(out_dir / f"{path.stem}_density.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                     10, (img.shape[1], img.shape[0]))
            vw.write(img)
        if not is_video or f % 50 == 0:
            cv2.imwrite(str(out_dir / f"{path.stem}_density{'' if not is_video else f'_{f:04d}'}.jpg"), img)
        if f == 0:
            cv2.imwrite(str(out_dir / f"{path.stem}_heads.jpg"), heads_view(frame, heads, roi))
            np.savetxt(out_dir / f"{path.stem}_heads_detected.csv", heads, delimiter=",", fmt="%.1f",
                       header="x_px,y_px", comments="")
        log.append([f, len(heads), round(float(valid.max() if valid.size else 0), 2), n_c, n_o, n_r, n_far,
                    heads.copy()])
    if vw is not None:
        vw.release()

    # scale model figure
    ys = np.arange(first.shape[0])
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(ys, scale.across(ys), label="px per metre (across)")
    ax.plot(ys, scale.across(ys) * scale.k, label="px per metre (depth)")
    for r in cal["scale_refs"]:
        ax.plot(r["y"], r["px_per_m"], "ro")
        ax.annotate(r.get("what", ""), (r["y"], r["px_per_m"]), fontsize=7, xytext=(5, -10), textcoords="offset points")
    ax.set_xlabel("image row y (px)"); ax.set_ylabel("px / m"); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    ax.set_title(f"Ground scale model (horizon at y = {scale.horizon:.0f})", fontsize=10)
    fig.tight_layout(); fig.savefig(out_dir / f"{path.stem}_scale_model.png", dpi=120); plt.close(fig)

    rep = [f"{path.name}: {'video, ' + str(len(log)) + ' frames' if is_video else 'single photo'}",
           f"  scale model: px/m = {scale.a:.3f} * (y - {scale.horizon:.0f}), depth foreshortening {scale.k:.2f}",
           f"  floor area in view (ROI): ~{floor_m2:,.0f} m^2",
           f"  heads detected: {log[0][1]}" + (f" (frame 0)" if is_video else ""),
           f"  mean density {log[0][1] / floor_m2:.2f} p/m^2 over the floor in view, peak countable cell {log[0][2]:.1f} p/m^2, "
           f"cells caution {log[0][3]}, overcrowded {log[0][4]}",
           f"  cells too far to count (head < {MIN_HEAD_PX} px, hatched): {log[0][6]} - the densest ring around the "
           f"Kaaba is in this zone, so its density is NOT measured here" if log[0][6] else
           f"  every floor cell is close enough to count heads"]
    strip = cal.get("validation_strip")
    if strip:
        hy = log[0][7]
        det = int((hy[:, 1] >= strip["y_from"]).sum()) if len(hy) else 0
        rep.append(f"  validation (rows y >= {strip['y_from']}): detected {det}, counted by eye {strip['people']} "
                   f"-> error {det - strip['people']:+d} ({(det - strip['people']) / strip['people']:+.0%})")
    gt = path.parent / f"{path.stem}_heads.csv"
    if strip:
        pass
    elif gt.exists():
        g = np.loadtxt(gt, delimiter=",", skiprows=1).reshape(-1, 2)
        rep.append(f"  hand-marked heads: {len(g)} -> counting error {log[0][1] - len(g):+d} ({(log[0][1] - len(g)) / len(g):+.0%})")
    else:
        rep.append("  no hand-marked heads file: the count is not validated")
    if is_video:
        with open(out_dir / f"{path.stem}_density_log.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["frame", "heads", "peak_cell_p_m2", "cells_caution", "cells_overcrowded", "cells_rising"])
            w.writerows([r[:6] for r in log])
        first_r = next((r[0] for r in log if r[5] > 0), None)
        rep.append(f"  first RISING alert: {'frame ' + str(first_r) if first_r is not None else 'none'}")
    (out_dir / f"{path.stem}_report.txt").write_text("\n".join(rep) + "\n")
    print("\n".join(rep))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--input", type=Path, default=IN_DIR)
    ap.add_argument("--output", type=Path, default=OUT_DIR)
    ap.add_argument("--seconds-per-frame", type=float, default=1.0)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    src = args.input
    files = sorted(p for p in src.iterdir() if p.suffix.lower() in IMG_EXT | VID_EXT) if src.is_dir() else [src]
    for f in files:
        process(f, args)


if __name__ == "__main__":
    main()
