"""
Project 2 - Ring-Road Lane & Vehicle-Edge Detector
=================================================
Classical, explainable lane-marking detector for dashcam footage.

Pipeline
    grayscale + blur -> Canny -> trapezoidal ROI mask -> HoughLinesP
    -> slope-based left/right lane separation -> temporal smoothing (EMA)
Stretch goal (implemented)
    * Lane-departure warning from the car's offset to the lane centre (metres)
    * Robustness report: detection rate on an easy clip vs a hard clip

Usage
    python lane_detector.py                     # demo: downloads two Udacity dashcam clips
    python lane_detector.py --input clip.mp4    # your own dashcam clip(s)
    python lane_detector.py --input folder/     # every video in a folder
"""
import argparse
import csv
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
IN_DIR, OUT_DIR = HERE / "input", HERE / "output"
VID_EXT = {".mp4", ".avi", ".mov", ".mkv"}

LANE_WIDTH_M = 3.5          # standard lane width used to convert px -> metres
DEPARTURE_WARN_M = 0.45     # warn when the car centre is this far off lane centre
EMA_ALPHA = 0.25            # temporal smoothing weight for the new frame


# ----------------------------------------------------------------------------
# Demo data: Udacity CarND dashcam clips (MIT licence)
# ----------------------------------------------------------------------------
RAW = "https://raw.githubusercontent.com/udacity/CarND-LaneLines-P1/master/test_videos"
DEMO_FILES = {"solidWhiteRight.mp4": f"{RAW}/solidWhiteRight.mp4",   # easy daytime clip
              "challenge.mp4": f"{RAW}/challenge.mp4"}               # curve, shadows, light concrete


def fetch_demo_inputs():
    import urllib.request
    IN_DIR.mkdir(parents=True, exist_ok=True)
    for name, url in DEMO_FILES.items():
        if not (IN_DIR / name).exists():
            print(f"[demo] downloading {name}")
            urllib.request.urlretrieve(url, IN_DIR / name)


# ----------------------------------------------------------------------------
# Detector
# ----------------------------------------------------------------------------
class LaneDetector:
    def __init__(self, W, H):
        self.W, self.H = W, H
        self.y_bot, self.y_top = H, int(H * 0.64)
        self.roi = np.int32([[int(W * 0.05), H], [int(W * 0.44), int(H * 0.61)],
                             [int(W * 0.56), int(H * 0.61)], [int(W * 0.95), H]])
        self.left = self.right = None   # smoothed (slope, intercept)

    def edges(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # CLAHE makes faint night markings usable without changing day frames much
        gray = cv2.createCLAHE(2.0, (8, 8)).apply(gray)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        v = np.median(blur)
        e = cv2.Canny(blur, int(max(20, 0.66 * v)), int(min(255, 1.33 * v + 60)))
        mask = np.zeros_like(e)
        cv2.fillPoly(mask, [self.roi], 255)
        return e & mask

    @staticmethod
    def _fit(segs):
        if not segs:
            return None
        xs, ys, ws = [], [], []
        for x1, y1, x2, y2 in segs:
            L = np.hypot(x2 - x1, y2 - y1)
            xs += [x1, x2]; ys += [y1, y2]; ws += [L, L]
        # fit x = m*y + b (robust for near-vertical lines)
        m, b = np.polyfit(ys, xs, 1, w=ws)
        return np.array([m, b])

    def _smooth(self, old, new):
        if new is None:
            return old
        return new if old is None else (1 - EMA_ALPHA) * old + EMA_ALPHA * new

    def process(self, frame):
        e = self.edges(frame)
        lines = cv2.HoughLinesP(e, 1, np.pi / 180, 25, minLineLength=20, maxLineGap=60)
        if lines is not None:   # OpenCV 4 returns (N,1,4), OpenCV 5 may return (N,4)
            lines = lines.reshape(-1, 4).astype(int)
        left, right = [], []
        if lines is not None:
            for x1, y1, x2, y2 in lines:
                if x2 == x1:
                    continue
                slope = (y2 - y1) / (x2 - x1)
                if abs(slope) < 0.4:              # reject near-horizontal clutter
                    continue
                mid = (x1 + x2) / 2
                if slope < 0 and mid < self.W * 0.55:
                    left.append((x1, y1, x2, y2))
                elif slope > 0 and mid > self.W * 0.45:
                    right.append((x1, y1, x2, y2))
        fl, fr = self._fit(left), self._fit(right)
        self.left, self.right = self._smooth(self.left, fl), self._smooth(self.right, fr)
        return e, lines, fl is not None, fr is not None

    def x_at(self, line, y):
        return line[0] * y + line[1]

    def draw(self, frame, lines, det_l, det_r):
        out = frame.copy()
        if lines is not None:
            for x1, y1, x2, y2 in lines:
                cv2.line(out, (x1, y1), (x2, y2), (255, 0, 255), 1)
        offset_m = None
        if self.left is not None and self.right is not None:
            pts = np.int32([[self.x_at(self.left, self.y_bot), self.y_bot],
                            [self.x_at(self.left, self.y_top), self.y_top],
                            [self.x_at(self.right, self.y_top), self.y_top],
                            [self.x_at(self.right, self.y_bot), self.y_bot]])
            lay = out.copy()
            cv2.fillPoly(lay, [pts], (0, 200, 0))
            out = cv2.addWeighted(lay, 0.3, out, 0.7, 0)
            cv2.line(out, tuple(pts[0]), tuple(pts[1]), (0, 255, 255), 6, cv2.LINE_AA)
            cv2.line(out, tuple(pts[3]), tuple(pts[2]), (0, 255, 255), 6, cv2.LINE_AA)
            xl, xr = pts[0][0], pts[3][0]
            lane_px = max(1, xr - xl)
            offset_m = ((self.W / 2) - (xl + xr) / 2) * LANE_WIDTH_M / lane_px
            cv2.line(out, (int((xl + xr) / 2), self.H - 30), (int((xl + xr) / 2), self.H), (255, 255, 0), 3)
            cv2.line(out, (self.W // 2, self.H - 40), (self.W // 2, self.H), (0, 0, 255), 3)
            warn = abs(offset_m) > DEPARTURE_WARN_M
            side = "RIGHT" if offset_m > 0 else "LEFT"
            txt = f"Offset {offset_m:+.2f} m"
            cv2.rectangle(out, (10, 10), (430, 95), (0, 0, 0), -1)
            cv2.putText(out, txt, (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
            if warn:
                cv2.putText(out, f"LANE DEPARTURE {side}", (20, 82), cv2.FONT_HERSHEY_SIMPLEX,
                            0.9, (0, 0, 255), 3)
            else:
                cv2.putText(out, "In lane", (20, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        cv2.polylines(out, [self.roi], True, (255, 128, 0), 1)
        status = f"L:{'ok' if det_l else '--'}  R:{'ok' if det_r else '--'}"
        cv2.putText(out, status, (self.W - 220, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        return out, offset_m


def run_clip(path, out_dir):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    det = LaneDetector(W, H)
    vw = cv2.VideoWriter(str(out_dir / f"{path.stem}_lanes.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    rows, n, nl, nr, i = [], 0, 0, 0, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        e, lines, dl, dr = det.process(frame)
        out, off = det.draw(frame, lines, dl, dr)
        vw.write(out)
        n += 1; nl += dl; nr += dr
        rows.append([i, int(dl), int(dr), "" if off is None else f"{off:.3f}",
                     int(off is not None and abs(off) > DEPARTURE_WARN_M)])
        if i == 30:
            cv2.imwrite(str(out_dir / f"{path.stem}_edges_roi.jpg"), e)
            cv2.imwrite(str(out_dir / f"{path.stem}_frame030.jpg"), out)
        if i == 85:
            cv2.imwrite(str(out_dir / f"{path.stem}_frame085.jpg"), out)
        i += 1
    cap.release(); vw.release()
    with open(out_dir / f"{path.stem}_log.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame", "left_detected", "right_detected", "offset_m", "departure_warning"])
        w.writerows(rows)
    offs = [float(r[3]) if r[3] else np.nan for r in rows]
    return dict(clip=path.stem, frames=n, left_rate=nl / max(n, 1), right_rate=nr / max(n, 1),
                warnings=sum(r[4] for r in rows), offsets=offs)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--input", type=Path, default=None)
    ap.add_argument("--output", type=Path, default=OUT_DIR)
    args = ap.parse_args()
    src = args.input
    if src is None:
        IN_DIR.mkdir(parents=True, exist_ok=True)
        if not any(p.suffix.lower() in VID_EXT for p in IN_DIR.iterdir()):
            fetch_demo_inputs()
        src = IN_DIR
    clips = sorted(p for p in src.iterdir() if p.suffix.lower() in VID_EXT) if src.is_dir() else [src]
    args.output.mkdir(parents=True, exist_ok=True)

    results = [run_clip(c, args.output) for c in clips]
    with open(args.output / "robustness_report.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["clip", "frames", "left_detection_rate", "right_detection_rate", "departure_warnings"])
        for r in results:
            w.writerow([r["clip"], r["frames"], f"{r['left_rate']:.3f}", f"{r['right_rate']:.3f}", r["warnings"]])
            print(f"{r['clip']}: {r['frames']} frames, left {r['left_rate']:.1%}, "
                  f"right {r['right_rate']:.1%}, {r['warnings']} warning frames")

    fig, ax = plt.subplots(figsize=(9, 3.5))
    for r in results:
        ax.plot(r["offsets"], label=r["clip"])
    ax.axhline(DEPARTURE_WARN_M, color="r", ls="--", lw=1)
    ax.axhline(-DEPARTURE_WARN_M, color="r", ls="--", lw=1, label="warning threshold")
    ax.set_xlabel("frame"); ax.set_ylabel("offset from lane centre (m)")
    ax.legend(); ax.grid(alpha=0.3); fig.tight_layout()
    fig.savefig(args.output / "offset_plot.png", dpi=120)


if __name__ == "__main__":
    main()
