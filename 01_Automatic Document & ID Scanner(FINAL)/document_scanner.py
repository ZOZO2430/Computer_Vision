"""
Project 1 - Automatic Document & ID Scanner
==========================================
Turns an angled phone photo of a page / ID card into a flat, rectified scan.

Pipeline
    Canny edges -> contour / corner detection (4 page corners)
    -> homography -> warpPerspective -> adaptive threshold ("scanned" look)
Stretch goal (implemented)
    * Automatic corner detection with no user clicks. If the contour search
      fails, a Hough-line fallback intersects the four dominant page edges.
    * Batch-process a whole folder and save every scan into one PDF.

Usage
    python document_scanner.py                    # demo: downloads real sample photos
    python document_scanner.py --input my_photos  # folder of your own photos
    python document_scanner.py --input page.jpg   # a single photo
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
IN_DIR, OUT_DIR = HERE / "input", HERE / "output"
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


# ----------------------------------------------------------------------------
# Demo data: real photos from MIT-licensed GitHub repositories
# ----------------------------------------------------------------------------
RAW = "https://raw.githubusercontent.com"
DEMO_FILES = {
    "jscanify_test.png": f"{RAW}/puffinsoft/jscanify/master/docs/images/test/test.png",
    "jscanify_test10.jpg": f"{RAW}/puffinsoft/jscanify/master/docs/images/test/test10.jpg",
    "pyimgscan_card.png": f"{RAW}/hacksider/pyimgscan/master/test/1.png",
    "fmeow_book.jpg": f"{RAW}/fMeow/document-scanner/master/data/images/segment/328817937.jpg",
    "fmeow_magazine.jpg": f"{RAW}/fMeow/document-scanner/master/data/images/segment/47866230.jpg",
}


def fetch_demo_inputs():
    """Download the demo photos into input/ (skips files that are already there)."""
    import urllib.request
    IN_DIR.mkdir(parents=True, exist_ok=True)
    for name, url in DEMO_FILES.items():
        dst = IN_DIR / name
        if not dst.exists():
            print(f"[demo] downloading {name}")
            urllib.request.urlretrieve(url, dst)


# ----------------------------------------------------------------------------
# Geometry helpers
# ----------------------------------------------------------------------------
def order_corners(pts):
    """Return corners ordered TL, TR, BR, BL."""
    pts = np.asarray(pts, np.float32).reshape(4, 2)
    s, d = pts.sum(1), np.diff(pts, axis=1).ravel()
    return np.float32([pts[np.argmin(s)], pts[np.argmin(d)],
                       pts[np.argmax(s)], pts[np.argmax(d)]])


def corners_from_contours(edges, min_area):
    cnts, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    for c in sorted(cnts, key=cv2.contourArea, reverse=True)[:10]:
        if cv2.contourArea(c) < min_area:
            break
        peri = cv2.arcLength(c, True)
        for eps in (0.02, 0.03, 0.05):
            approx = cv2.approxPolyDP(c, eps * peri, True)
            if len(approx) == 4 and cv2.isContourConvex(approx):
                return approx.reshape(4, 2).astype(np.float32)
    return None


def line_intersection(l1, l2):
    (r1, t1), (r2, t2) = l1, l2
    A = np.array([[np.cos(t1), np.sin(t1)], [np.cos(t2), np.sin(t2)]])
    if abs(np.linalg.det(A)) < 1e-6:
        return None
    return np.linalg.solve(A, [r1, r2])


def corners_from_hough(edges):
    """Stretch goal: intersect the 4 dominant page edges found by HoughLines."""
    lines = cv2.HoughLines(edges, 1, np.pi / 180, 120)
    if lines is None:
        return None
    lines = lines[:, 0, :]
    horiz = [l for l in lines if abs(np.sin(l[1])) > 0.7]   # theta near 90 deg
    vert = [l for l in lines if abs(np.sin(l[1])) <= 0.7]
    if len(horiz) < 2 or len(vert) < 2:
        return None
    pick = lambda group, key: (min(group, key=key), max(group, key=key))
    h_rho = lambda l: l[0] * np.sin(l[1])     # ~ y-intercept proxy
    v_rho = lambda l: l[0] * np.cos(l[1])     # ~ x-intercept proxy
    top, bot = pick(horiz, h_rho)
    left, right = pick(vert, v_rho)
    pts = [line_intersection(a, b) for a, b in
           [(top, left), (top, right), (bot, right), (bot, left)]]
    if any(p is None for p in pts):
        return None
    return np.float32(pts)


def scan(img):
    """Full pipeline on one BGR image; returns dict of stage images."""
    scale = 800.0 / max(img.shape[:2])
    small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    # Canny on every colour channel, OR-ed: catches a page edge that has the
    # same brightness as the desk but a different colour (e.g. blue ID header).
    blurred = cv2.GaussianBlur(small, (5, 5), 0)
    edges = np.zeros(gray.shape, np.uint8)
    for ch in cv2.split(blurred):
        edges |= cv2.Canny(ch, 50, 150)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=2)

    min_area = 0.15 * small.shape[0] * small.shape[1]
    corners, method = corners_from_contours(edges, min_area), "contour"
    if corners is None:
        corners, method = corners_from_hough(cv2.Canny(gray, 50, 150)), "hough"
    if corners is None:  # last resort: whole frame
        h, w = small.shape[:2]
        corners, method = np.float32([[0, 0], [w, 0], [w, h], [0, h]]), "full-frame"

    corners = order_corners(corners) / scale
    tl, tr, br, bl = corners
    W = int(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl)))
    H = int(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr)))
    dst = np.float32([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]])
    Hm = cv2.getPerspectiveTransform(corners, dst)
    warped = cv2.warpPerspective(img, Hm, (W, H), flags=cv2.INTER_CUBIC)

    wg = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    block = max(15, (min(W, H) // 25) | 1)
    scanned = cv2.adaptiveThreshold(wg, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                    cv2.THRESH_BINARY, block, 10)
    scanned = cv2.medianBlur(scanned, 3)

    overlay = img.copy()
    cv2.polylines(overlay, [corners.astype(np.int32)], True, (0, 255, 0),
                  max(3, img.shape[1] // 300), cv2.LINE_AA)
    for p in corners.astype(int):
        cv2.circle(overlay, tuple(p), max(8, img.shape[1] // 120), (0, 0, 255), -1)
    return dict(edges=edges, overlay=overlay, warped=warped, scanned=scanned,
                method=method, corners=corners)


def montage(res, h=420):
    tiles = [cv2.cvtColor(res["edges"], cv2.COLOR_GRAY2BGR), res["overlay"],
             res["warped"], cv2.cvtColor(res["scanned"], cv2.COLOR_GRAY2BGR)]
    tiles = [cv2.resize(t, (int(t.shape[1] * h / t.shape[0]), h)) for t in tiles]
    labels = ["1 Canny edges", "2 Detected corners", "3 Rectified", "4 Scanned"]
    for t, s in zip(tiles, labels):
        cv2.rectangle(t, (0, 0), (260, 34), (0, 0, 0), -1)
        cv2.putText(t, s, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return np.hstack(tiles)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--input", type=Path, default=None, help="image file or folder")
    ap.add_argument("--output", type=Path, default=OUT_DIR)
    args = ap.parse_args()

    src = args.input
    if src is None:
        if not IN_DIR.exists() or not any(p.suffix.lower() in IMG_EXT for p in IN_DIR.iterdir()):
            fetch_demo_inputs()
        src = IN_DIR
    files = sorted(p for p in src.iterdir() if p.suffix.lower() in IMG_EXT) if src.is_dir() else [src]
    args.output.mkdir(parents=True, exist_ok=True)

    pdf_pages = []
    for f in files:
        img = cv2.imread(str(f))
        if img is None:
            print(f"skip {f.name}: unreadable")
            continue
        res = scan(img)
        stem = f.stem
        cv2.imwrite(str(args.output / f"{stem}_corners.jpg"), res["overlay"])
        cv2.imwrite(str(args.output / f"{stem}_rectified.jpg"), res["warped"])
        cv2.imwrite(str(args.output / f"{stem}_scanned.png"), res["scanned"])
        cv2.imwrite(str(args.output / f"{stem}_steps.jpg"), montage(res))
        pdf_pages.append(Image.fromarray(res["scanned"]).convert("L"))
        print(f"{f.name}: corners via {res['method']}, scan size "
              f"{res['scanned'].shape[1]}x{res['scanned'].shape[0]}")

    if pdf_pages:
        pdf = args.output / "all_scans.pdf"
        pdf_pages[0].save(pdf, save_all=True, append_images=pdf_pages[1:], resolution=150)
        print(f"batch PDF -> {pdf}")


if __name__ == "__main__":
    main()
