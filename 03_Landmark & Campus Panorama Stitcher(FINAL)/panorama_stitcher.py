"""
Project 3 - Landmark & Campus Panorama Stitcher
==============================================
Stitches N overlapping photos (3 or more) into one wide panorama.

Pipeline
    SIFT (or ORB) detection + matching -> Lowe ratio test -> RANSAC homography
    -> cylindrical projection (focal length estimated from the homographies)
    -> inverse warping onto a common canvas -> feather AND multi-band blending
Stretch goal (implemented)
    N-image stitching with automatic pairwise-order detection: the photos may be
    given in any order (the demo saves them shuffled). A pairwise inlier graph picks
    the reference image and a maximum-spanning tree chains the homographies.

Usage
    python panorama_stitcher.py                         # demo: downloads 6 OpenCV test photos (boat set)
    python panorama_stitcher.py --input my_photos/      # folder of overlapping shots
    python panorama_stitcher.py --input my_photos/ --detector orb
"""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
IN_DIR, OUT_DIR = HERE / "input", HERE / "output"
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
RATIO = 0.75
MIN_INLIERS = 30
WORK_WIDTH = 900   # images are resized to this width for speed


# ----------------------------------------------------------------------------
# Demo data: OpenCV stitching test photos (opencv/opencv_extra, "boat" set)
# The files are downloaded at run time and are not committed (opencv_extra has
# no explicit licence file). They are saved in shuffled order to test the
# automatic ordering.
# ----------------------------------------------------------------------------
RAW = "https://raw.githubusercontent.com/opencv/opencv_extra/4.x/testdata/stitching"
DEMO_ORDER = [4, 1, 6, 3, 5, 2]          # boatN saved as shot_A..shot_F in this order


def fetch_demo_inputs():
    import urllib.request
    IN_DIR.mkdir(parents=True, exist_ok=True)
    for k, n in enumerate(DEMO_ORDER):
        dst = IN_DIR / f"shot_{chr(65 + k)}.jpg"
        if not dst.exists():
            print(f"[demo] downloading boat{n}.jpg -> {dst.name}")
            urllib.request.urlretrieve(f"{RAW}/boat{n}.jpg", dst)
    (IN_DIR / "true_order.txt").write_text(
        "left-to-right order of the original set (boat1..6):\n" +
        "\n".join(f"boat{n} = shot_{chr(65 + DEMO_ORDER.index(n))}" for n in range(1, 7)) + "\n")


# ----------------------------------------------------------------------------
# Matching
# ----------------------------------------------------------------------------
def detect(imgs, kind):
    det = cv2.SIFT_create(4000) if kind == "sift" else cv2.ORB_create(5000)
    feats = []
    for im in imgs:
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        feats.append(det.detectAndCompute(g, None))
    norm = cv2.NORM_L2 if kind == "sift" else cv2.NORM_HAMMING
    return feats, cv2.BFMatcher(norm)


def match_pair(fa, fb, matcher):
    (ka, da), (kb, db) = fa, fb
    if da is None or db is None or len(ka) < 4 or len(kb) < 4:
        return None, [], None
    good = [m for m, n in (p for p in matcher.knnMatch(da, db, k=2) if len(p) == 2)
            if m.distance < RATIO * n.distance]
    if len(good) < 8:
        return None, good, None
    pa = np.float32([ka[m.queryIdx].pt for m in good])
    pb = np.float32([kb[m.trainIdx].pt for m in good])
    H, mask = cv2.findHomography(pa, pb, cv2.RANSAC, 4.0)   # maps a -> b
    return H, good, mask


def build_graph(imgs, kind):
    feats, matcher = detect(imgs, kind)
    n = len(imgs)
    Hs, inl, vis = {}, np.zeros((n, n), int), {}
    for i in range(n):
        for j in range(i + 1, n):
            H, good, mask = match_pair(feats[i], feats[j], matcher)
            if H is None:
                continue
            k = int(mask.sum())
            if k < MIN_INLIERS:
                continue
            inl[i, j] = inl[j, i] = k
            Hs[(i, j)] = H                      # i -> j
            Hs[(j, i)] = np.linalg.inv(H)       # j -> i
            vis[(i, j)] = (good, mask)
    return feats, Hs, inl, vis


def chain_to_reference(n, Hs, inl):
    """Max-spanning tree (Prim) rooted at the best-connected image."""
    ref = int(np.argmax(inl.sum(1)))
    T = {ref: np.eye(3)}
    while len(T) < n:
        best = None
        for a in T:
            for b in range(n):
                if b not in T and inl[a, b] > 0 and (best is None or inl[a, b] > best[2]):
                    best = (a, b, inl[a, b])
        if best is None:
            break                                  # disconnected images are dropped
        a, b, _ = best
        T[b] = T[a] @ Hs[(b, a)]                   # b -> a -> ... -> ref
    return ref, T


def left_to_right_order(imgs, T):
    xs = {}
    for i, H in T.items():
        h, w = imgs[i].shape[:2]
        c = cv2.perspectiveTransform(np.float32([[[w / 2, h / 2]]]), H)[0, 0]
        xs[i] = c[0]
    return sorted(xs, key=xs.get)


# ----------------------------------------------------------------------------
# Cylindrical projection (keeps wide panoramas from blowing up on a flat plane)
# ----------------------------------------------------------------------------
def _focals_from_h(H):
    """Szeliski & Shum focal estimates (same formulas as OpenCV's autocalib)."""
    h = (H / H[2, 2]).ravel()
    def pick(v1, v2, d1, d2):
        if v1 < v2:
            v1, v2 = v2, v1
        if v1 > 0 and v2 > 0:
            return np.sqrt(v1 if abs(d1) > abs(d2) else v2)
        return np.sqrt(v1) if v1 > 0 else None
    d1, d2 = h[6] * h[7], (h[7] - h[6]) * (h[7] + h[6])
    f1 = pick(-(h[0] * h[1] + h[3] * h[4]) / d1 if d1 else -1,
              (h[0] ** 2 + h[3] ** 2 - h[1] ** 2 - h[4] ** 2) / d2 if d2 else -1, d1, d2)
    d1, d2 = h[0] * h[3] + h[1] * h[4], h[0] ** 2 + h[1] ** 2 - h[3] ** 2 - h[4] ** 2
    f0 = pick(-h[2] * h[5] / d1 if d1 else -1, (h[5] ** 2 - h[2] ** 2) / d2 if d2 else -1, d1, d2)
    return f0, f1


def estimate_focal(Hs, sizes, fallback):
    """Median focal length (px) over all image pairs; homographies are first
    re-expressed in image-centred coordinates."""
    fs = []
    for (i, j), H in Hs.items():
        if i >= j:
            continue
        (wi, hi), (wj, hj) = sizes[i], sizes[j]
        Ti = np.array([[1, 0, wi / 2], [0, 1, hi / 2], [0, 0, 1]], float)
        Tj = np.array([[1, 0, -wj / 2], [0, 1, -hj / 2], [0, 0, 1]], float)
        f0, f1 = _focals_from_h(Tj @ H @ Ti)
        if f0 and f1:
            fs.append(np.sqrt(f0 * f1))
    return float(np.median(fs)) if fs else fallback


def cylindrical(img, f):
    h, w = img.shape[:2]
    cx, cy = w / 2, h / 2
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    theta, hh = (xs - cx) / f, (ys - cy) / f
    map_x = (f * np.tan(theta) + cx).astype(np.float32)
    map_y = (f * hh / np.cos(theta) + cy).astype(np.float32)
    out = cv2.remap(img, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    # crop the empty columns at both sides
    valid = cv2.remap(np.full((h, w), 255, np.uint8), map_x, map_y, cv2.INTER_NEAREST)
    cols = np.where(valid.max(0) > 0)[0]
    return out[:, cols.min():cols.max() + 1]


# ----------------------------------------------------------------------------
# Warping + blending
# ----------------------------------------------------------------------------
def warp_all(imgs, T):
    corners = []
    for i, H in T.items():
        h, w = imgs[i].shape[:2]
        c = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
        corners.append(cv2.perspectiveTransform(c, H))
    allc = np.concatenate(corners)
    xmin, ymin = np.floor(allc.min((0, 1))).astype(int)
    xmax, ymax = np.ceil(allc.max((0, 1))).astype(int)
    Tr = np.array([[1, 0, -xmin], [0, 1, -ymin], [0, 0, 1]], float)
    size = (int(xmax - xmin), int(ymax - ymin))
    if size[0] * size[1] > 40e6:
        raise SystemExit(f"canvas would be {size[0]}x{size[1]} px - use --projection cylindrical "
                         "or fewer / narrower images")
    warped, masks = {}, {}
    for i, H in T.items():
        h, w = imgs[i].shape[:2]
        # warpPerspective performs inverse mapping (dst pixel -> src lookup)
        warped[i] = cv2.warpPerspective(imgs[i], Tr @ H, size, flags=cv2.INTER_LINEAR)
        masks[i] = cv2.warpPerspective(np.full((h, w), 255, np.uint8), Tr @ H, size,
                                       flags=cv2.INTER_NEAREST)
        masks[i] = cv2.erode(masks[i], np.ones((3, 3), np.uint8))
    return warped, masks


def blend_naive(warped, masks):
    out = np.zeros_like(next(iter(warped.values())))
    for i in warped:
        out[masks[i] > 0] = warped[i][masks[i] > 0]
    return out


def feather_weights(masks):
    return {i: cv2.distanceTransform((m > 0).astype(np.uint8), cv2.DIST_L2, 5).astype(np.float32)
            for i, m in masks.items()}


def blend_feather(warped, masks):
    W = feather_weights(masks)
    acc = np.zeros(next(iter(warped.values())).shape, np.float32)
    wsum = np.zeros(acc.shape[:2], np.float32)
    for i in warped:
        acc += warped[i].astype(np.float32) * W[i][..., None]
        wsum += W[i]
    return np.clip(acc / np.maximum(wsum, 1e-6)[..., None], 0, 255).astype(np.uint8)


def blend_multiband(warped, masks, levels=5):
    """Burt-Adelson multi-band blending with winner-take-all seam masks."""
    W = feather_weights(masks)
    ids = list(warped)
    stack = np.stack([W[i] for i in ids])
    win = np.argmax(stack, 0)
    valid = stack.max(0) > 0
    shape = next(iter(warped.values())).shape
    h, w = shape[:2]
    ph, pw = int(np.ceil(h / 2 ** levels) * 2 ** levels), int(np.ceil(w / 2 ** levels) * 2 ** levels)
    pad = lambda a: cv2.copyMakeBorder(a, 0, ph - h, 0, pw - w, cv2.BORDER_REFLECT)

    acc = None
    wacc = None
    for k, i in enumerate(ids):
        img = pad(warped[i].astype(np.float32))
        m = pad(((win == k) & valid).astype(np.float32))
        gp_m = [m]
        gp_i = [img]
        for _ in range(levels):
            gp_m.append(cv2.pyrDown(gp_m[-1]))
            gp_i.append(cv2.pyrDown(gp_i[-1]))
        lp = [gp_i[l] - cv2.pyrUp(gp_i[l + 1], dstsize=gp_i[l].shape[1::-1]) for l in range(levels)]
        lp.append(gp_i[-1])
        if acc is None:
            acc = [np.zeros_like(x) for x in lp]
            wacc = [np.zeros_like(x) for x in gp_m]
        for l in range(levels + 1):
            acc[l] += lp[l] * gp_m[l][..., None]
            wacc[l] += gp_m[l]
    bands = [acc[l] / np.maximum(wacc[l], 1e-6)[..., None] for l in range(levels + 1)]
    out = bands[-1]
    for l in range(levels - 1, -1, -1):
        out = cv2.pyrUp(out, dstsize=bands[l].shape[1::-1]) + bands[l]
    out = np.clip(out[:h, :w], 0, 255).astype(np.uint8)
    out[~valid] = 0
    return out


def crop_to_content(img):
    ys, xs = np.where(img.max(2) > 0)
    return img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--input", type=Path, default=None, help="folder of overlapping photos")
    ap.add_argument("--output", type=Path, default=OUT_DIR)
    ap.add_argument("--detector", choices=["sift", "orb"], default="sift")
    ap.add_argument("--projection", choices=["cylindrical", "planar"], default="cylindrical",
                    help="cylindrical suits wide rotating-camera panoramas; planar suits flat scenes")
    args = ap.parse_args()
    src = args.input
    if src is None:
        IN_DIR.mkdir(parents=True, exist_ok=True)
        if not any(p.suffix.lower() in IMG_EXT for p in IN_DIR.iterdir()):
            fetch_demo_inputs()
        src = IN_DIR
    files = sorted(p for p in src.iterdir() if p.suffix.lower() in IMG_EXT)
    if len(files) < 2:
        raise SystemExit("need at least 2 overlapping images")
    imgs = []
    for f in files:
        im = cv2.imread(str(f))
        s = WORK_WIDTH / im.shape[1]
        imgs.append(cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else im)
    args.output.mkdir(parents=True, exist_ok=True)

    feats, Hs, inl, vis = build_graph(imgs, args.detector)
    if args.projection == "cylindrical":
        f = estimate_focal(Hs, [im.shape[1::-1] for im in imgs], fallback=float(imgs[0].shape[1]))
        print(f"estimated focal length: {f:.0f} px -> cylindrical projection")
        imgs = [cylindrical(im, f) for im in imgs]
        feats, Hs, inl, vis = build_graph(imgs, args.detector)
    ref, T = chain_to_reference(len(imgs), Hs, inl)
    order = left_to_right_order(imgs, T)
    print("pairwise RANSAC inliers:\n", inl)
    print("reference image:", files[ref].name)
    print("detected left-to-right order:", [files[i].name for i in order])
    dropped = [files[i].name for i in range(len(imgs)) if i not in T]
    if dropped:
        print("not connected (dropped):", dropped)

    with open(args.output / "pairwise_inliers.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow([""] + [f.name for f in files])
        for i, f in enumerate(files):
            w.writerow([f.name] + list(inl[i]))
    (args.output / "detected_order.txt").write_text("\n".join(files[i].name for i in order) + "\n")

    # visualise matches between consecutive images
    for a, b in zip(order[:-1], order[1:]):
        key = (min(a, b), max(a, b))
        if key in vis:
            good, mask = vis[key]
            inl_m = [m for m, k in zip(good, mask.ravel()) if k]
            i, j = key
            viz = cv2.drawMatches(imgs[i], feats[i][0], imgs[j], feats[j][0], inl_m[:80], None,
                                  matchColor=(0, 255, 0), flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
            cv2.imwrite(str(args.output / f"matches_{files[i].stem}_{files[j].stem}.jpg"), viz)

    warped, masks = warp_all(imgs, T)
    results = {"naive_overwrite": blend_naive(warped, masks),
               "feather": blend_feather(warped, masks),
               "multiband": blend_multiband(warped, masks)}
    for name, im in results.items():
        cv2.imwrite(str(args.output / f"panorama_{name}.jpg"), crop_to_content(im), [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"panoramas -> {args.output}")


if __name__ == "__main__":
    main()
