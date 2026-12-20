"""
Project 4 - Egyptian Currency Coin Counter & Sorter
==================================================
Counts Egyptian coins in a photo, sorts them by denomination (size + colour)
and computes the total value.

Pipeline
    find a rectangular reference object of known size (default: a Trident
    14-stick gum pack, 85.7 x 54.0 mm)
    -> homography from its 4 corners to a metric top-down plane (PX_PER_MM)
       (removes the camera tilt, so sizes are measured in true millimetres)
    -> hide the reference -> Gaussian blur -> HoughCircles
    -> diameter in mm -> nearest denomination
    -> colour check (gold / silver / bimetallic ring) breaks size ties
    -> total value
Stretch goal (implemented)
    Colour check: HSV saturation of the coin's centre vs its outer ring
    separates the bimetallic 1 pound from single-metal coins of similar size.

Usage
    python coin_counter.py                                 # every photo in input/
    python coin_counter.py --input coins.jpg
    python coin_counter.py --ref-size 85.6x54.0            # e.g. a bank card
    python coin_counter.py --ref-size 50x50                # a printed 50 mm square

The reference must lie flat on the same surface as the coins with all 4
corners visible. Measure your reference with a ruler and pass --ref-size if it
differs from the default.
"""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
IN_DIR, OUT_DIR = HERE / "input", HERE / "output"
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Trident 14-stick wallet pack: 3.375 x 2.125 in (Target product listing) = 85.7 x 54.0 mm
REF_SIZE_MM = (85.7, 54.0)
PX_PER_MM = 6.0          # resolution of the rectified top-down plane
# name, value (EGP), diameter (mm), colour signature
COINS = [
    ("1 pound", 1.00, 25.0, "bimetal"),
    ("50 piastres", 0.50, 23.0, "gold"),
    ("25 piastres", 0.25, 21.0, "silver"),
]
DIAM_TOL_MM = 1.6
DRAW = {"1 pound": (0, 215, 255), "50 piastres": (0, 140, 255), "25 piastres": (255, 200, 0)}


# ----------------------------------------------------------------------------
# Reference rectangle + rectification
# ----------------------------------------------------------------------------
def order_corners(pts):
    pts = np.asarray(pts, np.float32).reshape(4, 2)
    s, d = pts.sum(1), np.diff(pts, axis=1).ravel()
    return np.float32([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]])


def plausible_quad(q, ref_mm, img_area):
    """Area, side-ratio and corner-angle checks for a candidate reference quad."""
    q = order_corners(q)
    a = cv2.contourArea(q)
    if a < 0.02 * img_area or a > 0.6 * img_area:
        return False
    sides = [np.linalg.norm(q[(i + 1) % 4] - q[i]) for i in range(4)]
    r = max(sides[0] + sides[2], sides[1] + sides[3]) / max(1e-6, min(sides[0] + sides[2], sides[1] + sides[3]))
    ref_r = max(ref_mm) / min(ref_mm)
    if not (0.65 * ref_r <= r <= 1.5 * ref_r):
        return False
    for i in range(4):
        v1, v2 = q[i - 1] - q[i], q[(i + 1) % 4] - q[i]
        ang = np.degrees(np.arccos(np.clip(v1 @ v2 / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9), -1, 1)))
        if not 55 <= ang <= 125:
            return False
    return True


def quads_from_mask(mask, open_px):
    """Separate touching objects with a morphological opening, then fit 4-corner polygons."""
    filled = np.zeros_like(mask)                       # fill holes (printed text, logos)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(filled, cnts, -1, 255, -1)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_px, open_px))
    m = cv2.morphologyEx(filled, cv2.MORPH_OPEN, k)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in cnts:
        hull = cv2.convexHull(c)
        peri = cv2.arcLength(hull, True)
        # growing tolerance: a small bump (a coin touching the edge) is absorbed
        for eps in (0.02, 0.03, 0.05, 0.07, 0.09, 0.11):
            ap = cv2.approxPolyDP(hull, eps * peri, True)
            if len(ap) == 4:
                out.append(ap.reshape(4, 2).astype(np.float32)); break
    return out


def find_reference(img, ref_mm=REF_SIZE_MM):
    """Largest plausible rectangle in the photo -> corners TL, TR, BR, BL.
    Tries (1) filled edge contours and (2) an Otsu object/background mask; in
    both, objects touching the reference (e.g. a coin) are cut off by an opening."""
    h, w = img.shape[:2]
    blur = cv2.GaussianBlur(img, (5, 5), 0)
    edges = np.zeros((h, w), np.uint8)
    for ch in cv2.split(blur):
        edges |= cv2.Canny(ch, 50, 150)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=2)
    filled = np.zeros_like(edges)
    cnts, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(filled, cnts, -1, 255, -1)
    v = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)[..., 2]
    _, bright = cv2.threshold(v, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    cands = []
    for frac in (0.02, 0.035, 0.05, 0.07):              # stronger openings cut wider contacts
        open_px = max(9, int(frac * max(h, w)) | 1)
        for mask in (filled, bright, 255 - bright):
            cands += [q for q in quads_from_mask(mask, open_px) if plausible_quad(q, ref_mm, h * w)]
        if cands:
            break
    if not cands:
        return None
    return order_corners(max(cands, key=cv2.contourArea))


def rectify(img, corners, ref_mm):
    """Homography that maps the reference to a ref_mm rectangle at PX_PER_MM,
    applied to the whole photo (the table plane)."""
    tl, tr, br, bl = corners
    long_first = np.linalg.norm(tr - tl) >= np.linalg.norm(bl - tl)
    L, S = max(ref_mm), min(ref_mm)
    wmm, hmm = (L, S) if long_first else (S, L)
    dst = np.float32([[0, 0], [wmm, 0], [wmm, hmm], [0, hmm]]) * PX_PER_MM
    H = cv2.getPerspectiveTransform(corners, dst)
    h, w = img.shape[:2]
    frame = cv2.perspectiveTransform(np.float32([[[0, 0]], [[w, 0]], [[w, h]], [[0, h]]]), H).reshape(4, 2)
    x0, y0 = np.floor(frame.min(0)); x1, y1 = np.ceil(frame.max(0))
    # keep the canvas reasonable (strong tilt can push far corners towards infinity)
    lim = 4000
    x0, y0, x1, y1 = max(x0, -lim), max(y0, -lim), min(x1, lim), min(y1, lim)
    T = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], float)
    Ht = T @ H
    size = (int(x1 - x0), int(y1 - y0))
    top = cv2.warpPerspective(img, Ht, size, flags=cv2.INTER_CUBIC)
    ref_poly = cv2.perspectiveTransform(corners.reshape(-1, 1, 2), Ht).reshape(-1, 2)
    return top, Ht, ref_poly


# ----------------------------------------------------------------------------
# Coins
# ----------------------------------------------------------------------------
def colour_signature(img, x, y, r):
    """'gold', 'silver' or 'bimetal' from the saturation of the centre vs the ring."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    yy, xx = np.ogrid[:img.shape[0], :img.shape[1]]
    d = np.sqrt((xx - x) ** 2 + (yy - y) ** 2)
    centre = float(np.median(hsv[d < 0.45 * r][:, 1]))
    ring = float(np.median(hsv[(d > 0.72 * r) & (d < 0.9 * r)][:, 1]))
    # bimetal: one part clearly more saturated (gold) than the other (silver)
    if abs(centre - ring) > 25:
        return "bimetal", centre, ring
    return ("gold" if max(centre, ring) > 70 else "silver"), centre, ring


def classify(d_mm, sig):
    """A distinctive colour (e.g. the bimetallic 1 pound) wins within 2x the size
    tolerance; otherwise the nearest diameter within the tolerance."""
    colour = [c for c in COINS if c[3] == sig and abs(c[2] - d_mm) <= 2 * DIAM_TOL_MM]
    if colour and sum(1 for c in COINS if c[3] == sig) == 1:
        return colour[0]
    cands = [c for c in COINS if abs(c[2] - d_mm) <= DIAM_TOL_MM]
    if not cands:
        return None
    match = [c for c in cands if c[3] == sig]
    return min(match or cands, key=lambda c: abs(c[2] - d_mm))


def count_coins(img, ref_mm):
    corners = find_reference(img, ref_mm)
    if corners is None:
        raise RuntimeError("reference rectangle not found - all 4 corners must be visible")
    top, H, ref_poly = rectify(img, corners, ref_mm)
    gray = cv2.cvtColor(top, cv2.COLOR_BGR2GRAY)
    valid = cv2.warpPerspective(np.full(img.shape[:2], 255, np.uint8), H, (top.shape[1], top.shape[0]))
    work = gray.copy()
    m = np.zeros_like(gray)
    cv2.fillPoly(m, [cv2.convexHull(ref_poly.astype(np.int32))], 255)
    m = cv2.dilate(m, np.ones((15, 15), np.uint8))
    work[m > 0] = int(np.median(gray[valid > 0]))                    # hide the reference
    blur = cv2.GaussianBlur(work, (9, 9), 2)
    rmin = int(min(c[2] for c in COINS) * PX_PER_MM / 2 * 0.8)
    rmax = int(max(c[2] for c in COINS) * PX_PER_MM / 2 * 1.2)
    circles = cv2.HoughCircles(blur, cv2.HOUGH_GRADIENT, dp=1.2, minDist=rmin * 1.6,
                               param1=100, param2=30, minRadius=rmin, maxRadius=rmax)
    coins = []
    if circles is not None:
        for x, y, r in circles.reshape(-1, 3):
            if valid[int(min(y, valid.shape[0] - 1)), int(min(x, valid.shape[1] - 1))] == 0:
                continue
            d_mm = 2 * r / PX_PER_MM
            sig, sc, sr = colour_signature(top, x, y, r)
            c = classify(d_mm, sig)
            coins.append(dict(x=float(x), y=float(y), r=float(r), d_mm=d_mm, sig=sig, sat_centre=sc,
                              sat_ring=sr, name=c[0] if c else "unknown", value=c[1] if c else 0.0))
    return coins, top, H, ref_poly, corners


def annotate(img, top, coins, H, ref_poly, corners, ref_mm):
    Hinv = np.linalg.inv(H)
    out = img.copy()
    cv2.polylines(out, [corners.astype(np.int32)], True, (0, 0, 255), 3, cv2.LINE_AA)
    cv2.putText(out, f"reference {ref_mm[0]:g} x {ref_mm[1]:g} mm", tuple(int(v) for v in corners[0] + [0, -12]),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    tv = top.copy()
    cv2.polylines(tv, [ref_poly.astype(np.int32)], True, (0, 0, 255), 3, cv2.LINE_AA)
    for c in coins:
        col = DRAW.get(c["name"], (0, 0, 255))
        cv2.circle(tv, (int(c["x"]), int(c["y"])), int(c["r"]), col, 3, cv2.LINE_AA)
        cv2.putText(tv, f"{c['name']} {c['d_mm']:.1f} mm", (int(c["x"] - c["r"]), int(c["y"] - c["r"] - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
        # the same circle drawn back on the original photo (an ellipse there)
        t = np.linspace(0, 2 * np.pi, 72)
        ring = np.float32(np.stack([c["x"] + c["r"] * np.cos(t), c["y"] + c["r"] * np.sin(t)], 1)).reshape(-1, 1, 2)
        back = cv2.perspectiveTransform(ring, Hinv).astype(np.int32)
        cv2.polylines(out, [back], True, col, 4, cv2.LINE_AA)
        p = back.reshape(-1, 2)
        cv2.putText(out, f"{c['name']} ({c['d_mm']:.1f} mm, {c['sig']})", (int(p[:, 0].min()), int(p[:, 1].max()) + 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, 2)
    total = sum(c["value"] for c in coins)
    counts = {}
    for c in coins:
        counts[c["name"]] = counts.get(c["name"], 0) + 1
    line = f"Coins: {len(coins)}   Total: {total:.2f} EGP   " + "   ".join(f"{k}: {v}" for k, v in sorted(counts.items()))
    bar = np.full((60, out.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, line, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)
    return np.vstack([out, bar]), tv, total


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--input", type=Path, default=IN_DIR)
    ap.add_argument("--output", type=Path, default=OUT_DIR)
    ap.add_argument("--ref-size", default=None, help="reference rectangle size in mm, e.g. 85.7x54.0")
    args = ap.parse_args()
    ref_mm = tuple(float(v) for v in args.ref_size.lower().split("x")) if args.ref_size else REF_SIZE_MM
    src = args.input
    files = sorted(p for p in src.iterdir() if p.suffix.lower() in IMG_EXT) if src.is_dir() else [src]
    args.output.mkdir(parents=True, exist_ok=True)

    summary = []
    for f in files:
        img = cv2.imread(str(f))
        try:
            coins, top, H, ref_poly, corners = count_coins(img, ref_mm)
        except RuntimeError as e:
            print(f"{f.name}: {e}"); continue
        out, tv, total = annotate(img, top, coins, H, ref_poly, corners, ref_mm)
        cv2.imwrite(str(args.output / f"{f.stem}_annotated.jpg"), out)
        cv2.imwrite(str(args.output / f"{f.stem}_top_down.jpg"), tv)
        with open(args.output / f"{f.stem}_coins.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["x_mm", "y_mm", "diameter_mm", "colour", "saturation_centre", "saturation_ring",
                        "denomination", "value_egp"])
            for c in coins:
                w.writerow([f"{c['x'] / PX_PER_MM:.1f}", f"{c['y'] / PX_PER_MM:.1f}", f"{c['d_mm']:.2f}", c["sig"],
                            f"{c['sat_centre']:.0f}", f"{c['sat_ring']:.0f}", c["name"], c["value"]])
        summary.append([f.name, len(coins), f"{total:.2f}"] + [f"{c['name']} {c['d_mm']:.1f}mm" for c in coins])
        print(f"{f.name}: {len(coins)} coin(s), {total:.2f} EGP  " +
              ", ".join(f"{c['name']} ({c['d_mm']:.1f} mm, {c['sig']})" for c in coins))
        nominal = {n: d for n, _, d, _ in COINS}
        for c in coins:
            if c["name"] in nominal and abs(c["d_mm"] - nominal[c["name"]]) > DIAM_TOL_MM:
                print(f"  note: {c['name']} measured {c['d_mm']:.1f} mm vs nominal {nominal[c['name']]:.1f} mm - "
                      f"check the reference size (--ref-size); the scale may be off by "
                      f"{(nominal[c['name']] / c['d_mm'] - 1) * 100:+.0f} %")
    with open(args.output / "summary.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["image", "coins", "total_egp", "details"]); w.writerows(summary)


if __name__ == "__main__":
    main()
