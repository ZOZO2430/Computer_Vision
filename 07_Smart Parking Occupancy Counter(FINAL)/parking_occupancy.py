"""
Project 7 - Smart Parking Occupancy Counter
==========================================
Reports which marked parking bays are occupied from one fixed camera.

Pipeline
    one-time setup: bay ROI polygons (bays file) [+ optional empty-lot frame]
    -> per-bay features: Canny edge density (+ Lab colour difference from the
       empty-lot frame when one is given)
    -> per-bay occupied / free decision. Without an empty-lot frame, two
       texture features (edge density and grey-level standard deviation) are
       thresholded automatically with Otsu's method over every bay-frame value
       in the clip (cars are textured, empty asphalt is not); a bay is occupied
       if either feature is above its threshold
    -> temporal smoothing (majority vote over the last N frames)
Stretch goal (implemented)
    Occupancy logged over time (CSV) and plotted as an occupancy-rate chart.

Usage
    python parking_occupancy.py                     # demo: downloads a real car-park clip
    python parking_occupancy.py --input lot.mp4 --bays bays.json [--empty empty_lot.jpg]
    python parking_occupancy.py --input lot.mp4 --pick-frame   # save frame 0 to draw bays

Bays file: JSON {"bays": [[[x,y],[x,y],[x,y],[x,y]], ...]} or the YAML list
format "- id: 0 / coordinates: [[x,y],...]" used by several parking repos.

Demo data (downloaded at run time, not committed: the source repos have no
licence file):
    video  olgarose/ParkingLot  parking_lot/videos/parking_lot_1.mp4  (854x480, 15 fps, 150 s)
    bays   rhys-lit/perfect-parking-fyp  PerfectParkingClient/data/coordinates_1.yml (12 bays)
"""
import argparse
import csv
import json
import re
from collections import deque
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
IN_DIR, OUT_DIR = HERE / "input", HERE / "output"
SMOOTH_N = 15         # frames in the majority vote (1 s at 15 fps)
EDGE_DELTA = 0.035    # with an empty-lot frame: extra edge density => car
COLOR_DELTA = 22.0    # with an empty-lot frame: mean Lab difference => car
SAMPLE_EVERY = 5      # frames sampled when choosing the automatic threshold

RAW = "https://raw.githubusercontent.com"
DEMO_FILES = {
    "parking_lot_1.mp4": f"{RAW}/olgarose/ParkingLot/master/parking_lot/videos/parking_lot_1.mp4",
    "bays.yml": f"{RAW}/rhys-lit/perfect-parking-fyp/master/PerfectParkingClient/data/coordinates_1.yml",
}


def fetch_demo_inputs():
    import urllib.request
    IN_DIR.mkdir(parents=True, exist_ok=True)
    for name, url in DEMO_FILES.items():
        if not (IN_DIR / name).exists():
            print(f"[demo] downloading {name}")
            urllib.request.urlretrieve(url, IN_DIR / name)


def load_bays(path):
    """Read bay polygons as data only (JSON parse, never eval / pickle)."""
    txt = Path(path).read_text()
    if path.suffix.lower() == ".json":
        return json.loads(txt)["bays"]
    found = re.findall(r"coordinates:\s*(\[\[[0-9,\[\]\s]*\]\])", txt)
    if not found:
        raise SystemExit(f"no 'coordinates: [[x,y],...]' entries found in {path}")
    return [json.loads(c) for c in found]


class BayClassifier:
    def __init__(self, bays, shape, empty_bgr=None):
        self.bays = [np.int32(b) for b in bays]
        h, w = shape[:2]
        self.masks = []
        for b in self.bays:
            m = np.zeros((h, w), np.uint8)
            cv2.fillPoly(m, [b], 255)
            self.masks.append(cv2.erode(m, np.ones((3, 3), np.uint8)))
        self.ref_lab = None
        self.ref_edge = [0.0] * len(self.bays)
        if empty_bgr is not None:
            self.ref_lab = cv2.cvtColor(cv2.GaussianBlur(empty_bgr, (5, 5), 0), cv2.COLOR_BGR2Lab).astype(np.float32)
            e = self.edges(empty_bgr)
            self.ref_edge = [float((e[m > 0] > 0).mean()) for m in self.masks]
        self.edge_thresh = EDGE_DELTA
        self.std_thresh = None
        self.hist = [deque(maxlen=SMOOTH_N) for _ in self.bays]

    @staticmethod
    def edges(bgr):
        g = cv2.GaussianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (3, 3), 0)
        return cv2.Canny(g, 50, 150)

    def edge_features(self, frame):
        e = self.edges(frame)
        return np.array([float((e[m > 0] > 0).mean()) - r for m, r in zip(self.masks, self.ref_edge)])

    def std_features(self, frame):
        g = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (3, 3), 0)
        return np.array([float(g[m > 0].std()) for m in self.masks])

    @staticmethod
    def otsu(values):
        """Otsu's threshold on all sampled bay values (two classes: free / car)."""
        v = np.clip(np.asarray(values).ravel(), 0, None)
        scale = 255.0 / max(v.max(), 1e-6)
        t, _ = cv2.threshold((v * scale).astype(np.uint8).reshape(-1, 1), 0, 255,
                             cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return t / scale

    def raw_decision(self, frame):
        ed = self.edge_features(frame)
        occ = ed > self.edge_thresh
        if self.std_thresh is not None:
            occ |= self.std_features(frame) > self.std_thresh
        return occ, ed

    def classify(self, frame):
        occ, ed = self.raw_decision(frame)
        if self.ref_lab is not None:
            lab = cv2.cvtColor(cv2.GaussianBlur(frame, (5, 5), 0), cv2.COLOR_BGR2Lab).astype(np.float32)
            lab[..., 0] *= np.median(self.ref_lab[..., 0]) / max(np.median(lab[..., 0]), 1)
            absdiff = np.abs(lab - self.ref_lab)
            for i, m in enumerate(self.masks):
                d = absdiff[m > 0]
                occ[i] |= float(np.median(d[:, 1:].sum(1) + 0.5 * d[:, 0])) > COLOR_DELTA
        smooth = []
        for i, o in enumerate(occ):
            self.hist[i].append(bool(o))
            smooth.append(sum(self.hist[i]) * 2 > len(self.hist[i]))
        return occ.tolist(), smooth, ed

    def draw(self, frame, state, label):
        out = frame.copy()
        lay = out.copy()
        for b, s in zip(self.bays, state):
            cv2.fillPoly(lay, [b], (0, 0, 230) if s else (0, 200, 0))
        out = cv2.addWeighted(lay, 0.4, out, 0.6, 0)
        for i, (b, s) in enumerate(zip(self.bays, state)):
            cv2.polylines(out, [b], True, (0, 0, 255) if s else (0, 255, 0), 2)
            c = b.mean(0).astype(int)
            cv2.putText(out, str(i), (int(c[0]) - 5, int(c[1]) + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        free = len(state) - sum(state)
        cv2.rectangle(out, (0, 0), (out.shape[1], 30), (0, 0, 0), -1)
        cv2.putText(out, f"{label}   occupied {sum(state)}/{len(state)}   free {free}", (10, 21),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--input", type=Path, default=None)
    ap.add_argument("--bays", type=Path, default=None)
    ap.add_argument("--empty", type=Path, default=None, help="photo of the lot with every bay empty (optional)")
    ap.add_argument("--output", type=Path, default=OUT_DIR)
    ap.add_argument("--pick-frame", action="store_true", help="save frame 0 for drawing bays, then exit")
    args = ap.parse_args()
    if args.input is None:
        fetch_demo_inputs()
        args.input = IN_DIR / "parking_lot_1.mp4"
        args.bays = args.bays or IN_DIR / "bays.yml"
    args.output.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(args.input))
    ok, first = cap.read()
    if not ok:
        raise SystemExit(f"cannot read {args.input}")
    if args.pick_frame:
        cv2.imwrite(str(args.output / "frame0_for_bay_setup.jpg"), first); return
    bays = load_bays(args.bays or args.input.parent / "bays.json")
    empty = cv2.imread(str(args.empty)) if args.empty else None
    clf = BayClassifier(bays, first.shape, empty)
    fps = cap.get(cv2.CAP_PROP_FPS) or 15

    # pass 1 (no empty-lot frame): pick the edge threshold automatically
    if empty is None:
        ev, sv, f = [], [], 0
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if f % SAMPLE_EVERY == 0:
                ev.append(clf.edge_features(frame)); sv.append(clf.std_features(frame))
            f += 1
        clf.edge_thresh, clf.std_thresh = clf.otsu(ev), clf.otsu(sv)
        fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
        for a, v, t, name in ((ax[0], ev, clf.edge_thresh, "edge density"), (ax[1], sv, clf.std_thresh, "grey-level std")):
            a.hist(np.ravel(v), bins=60, color="#3b7dd8")
            a.axvline(t, color="r", ls="--", label=f"Otsu threshold {t:.3f}")
            a.set_xlabel(f"{name} inside bay"); a.set_ylabel("bay-frames"); a.legend()
        fig.suptitle("Bay texture: free asphalt (low) vs cars (high)")
        fig.tight_layout(); fig.savefig(args.output / "texture_histograms.png", dpi=120)
        print(f"automatic thresholds (Otsu): edge density {clf.edge_thresh:.3f}, grey std {clf.std_thresh:.1f}")

    # pass 2: classify every frame
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    fh, fw = first.shape[:2]
    vw = cv2.VideoWriter(str(args.output / "occupancy_annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (fw, fh))
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    snaps = {int(n_total * q) for q in (0.05, 0.35, 0.65, 0.95)}
    log, f = [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        raw, smooth, ed = clf.classify(frame)
        t = f / fps
        label = f"t={int(t // 60):02d}:{t % 60:04.1f}"
        out = clf.draw(frame, smooth, label)
        vw.write(out)
        if f in snaps:
            cv2.imwrite(str(args.output / f"frame_{f:04d}.jpg"), out)
        log.append([f, f"{t:.2f}", sum(smooth), len(bays)] + [int(s) for s in smooth])
        f += 1
    vw.release()
    with open(args.output / "occupancy_log.csv", "w", newline="") as fh_:
        w = csv.writer(fh_)
        w.writerow(["frame", "time_s", "occupied", "bays"] + [f"bay{b}" for b in range(len(bays))])
        w.writerows(log)

    L = np.array([r[4:] for r in log])
    times = np.array([float(r[1]) for r in log])
    fig, ax = plt.subplots(2, 1, figsize=(10, 6), gridspec_kw={"height_ratios": [1, 1.3]})
    ax[0].plot(times, L.mean(1) * 100, lw=2)
    ax[0].set_ylabel("occupancy (%)"); ax[0].set_ylim(0, 105); ax[0].grid(alpha=0.3)
    ax[0].set_title("Car-park occupancy over the clip")
    ax[1].imshow(L.T, aspect="auto", cmap="RdYlGn_r", interpolation="nearest",
                 extent=[times[0], times[-1], len(bays) - 0.5, -0.5])
    ax[1].set_ylabel("bay"); ax[1].set_xlabel("time (s)"); ax[1].set_title("Per-bay state (red = occupied)")
    fig.tight_layout(); fig.savefig(args.output / "occupancy_rate_chart.png", dpi=120)

    changes = int((np.diff(L, axis=0) != 0).sum())
    thr = (f"edge density {clf.edge_thresh:.3f} + grey std {clf.std_thresh:.1f} (Otsu, no empty-lot frame)"
           if empty is None else f"edge {clf.edge_thresh:.3f} + Lab {COLOR_DELTA} vs empty lot")
    rep = [f"video: {args.input.name}, {f} frames at {fps:.0f} fps ({f / fps:.0f} s), {len(bays)} bays",
           f"thresholds: {thr}",
           f"mean occupancy {L.mean() * 100:.0f}%, min {L.mean(1).min() * 100:.0f}%, max {L.mean(1).max() * 100:.0f}%",
           f"bay state changes after smoothing: {changes}",
           "per bay, share of time occupied: " +
           ", ".join(f"{i}:{v * 100:.0f}%" for i, v in enumerate(L.mean(0)))]
    labels = args.input.parent / "hand_labels.csv"          # frame,bay0..bayN (1 = vehicle in bay)
    if labels.exists():
        rows = list(csv.reader(open(labels)))[1:]
        per_bay = np.zeros(len(bays)); n = 0
        for r in rows:
            fr = int(r[0])
            if fr < len(L):
                per_bay += (L[fr] == np.array(list(map(int, r[1:])))); n += 1
        if n:
            rep.append(f"accuracy vs {n} hand-labelled frames ({n * len(bays)} bay labels): "
                       f"{per_bay.sum() / (n * len(bays)):.1%}")
            rep.append("  per bay: " + ", ".join(f"{i}:{v / n:.0%}" for i, v in enumerate(per_bay)))
    (args.output / "report.txt").write_text("\n".join(rep) + "\n")
    print("\n".join(rep))


if __name__ == "__main__":
    main()
