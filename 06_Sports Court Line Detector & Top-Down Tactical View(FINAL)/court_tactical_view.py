"""
Project 6 - Sports Court Line Detector & Top-Down Tactical View (tennis)
=======================================================================
Detects a tennis court in a single photo taken from the stands and warps it
into a top-down tactical diagram, with player positions in metres.

Pipeline
    court surface segmentation (HSV, the dominant court colour, default blue)
    -> largest region, holes closed -> convex hull -> 4 corners of the surface
    -> white line mask (low saturation, high value) inside the court
    -> each edge moved inwards onto the outermost parallel painted line
       (Hough segments) -> 4 corners of the doubles court
    -> homography for each of the 8 ways to match the 4 corners to the ITF
       court template; keep the one whose template lines best overlap the
       painted lines
    -> chamfer refinement: the homography is adjusted so every template line
       lies on painted line pixels (robust least squares on a distance transform)
    -> warp to a top-down view + template overlay
Stretch goal (implemented)
    Player positions (manually clicked, as the brief asks) are read from
    input/<photo>_points.csv (player,u,v = pixel at the player's feet) or
    --points, projected into court metres and drawn on the tactical diagram.
    --auto-players tries automatic detection instead (blobs that stand out from
    a median-filtered floor, minus painted lines and the net, 1-2.6 m tall at
    their local scale); it needs players taller than about 30 px.

Usage
    python court_tactical_view.py                          # every photo in input/
    python court_tactical_view.py --input court.jpg
    python court_tactical_view.py --input court.jpg --points "420,180;455,175"
    python court_tactical_view.py --auto-players
    python court_tactical_view.py --court-hsv 35,40,40,85,255,255   # green court
"""
import argparse
import csv
from itertools import permutations
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
IN_DIR, OUT_DIR = HERE / "input", HERE / "output"
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# ITF tennis court (metres)
LENGTH, DOUBLES_W, SINGLES_W = 23.77, 10.97, 8.23
SERVICE_FROM_NET = 6.40
PX_PER_M, MARGIN = 30, 4.0               # template resolution and run-off shown around the court
TPL_W = int((LENGTH + 2 * MARGIN) * PX_PER_M)
TPL_H = int((DOUBLES_W + 2 * MARGIN) * PX_PER_M)
COURT_HSV = ((95, 80, 60), (130, 255, 255))   # blue hard court


def m2px(x, y):
    return (x + MARGIN) * PX_PER_M, (y + MARGIN) * PX_PER_M


CORNERS_M = np.float32([[0, 0], [LENGTH, 0], [LENGTH, DOUBLES_W], [0, DOUBLES_W]])
CORNERS_PX = np.float32([m2px(*p) for p in CORNERS_M])


def court_lines_m():
    a = (DOUBLES_W - SINGLES_W) / 2
    half, sv1, sv2 = LENGTH / 2, LENGTH / 2 - SERVICE_FROM_NET, LENGTH / 2 + SERVICE_FROM_NET
    return [((0, 0), (LENGTH, 0)), ((0, DOUBLES_W), (LENGTH, DOUBLES_W)),          # doubles sidelines
            ((0, 0), (0, DOUBLES_W)), ((LENGTH, 0), (LENGTH, DOUBLES_W)),          # baselines
            ((0, a), (LENGTH, a)), ((0, DOUBLES_W - a), (LENGTH, DOUBLES_W - a)),  # singles sidelines
            ((sv1, a), (sv1, DOUBLES_W - a)), ((sv2, a), (sv2, DOUBLES_W - a)),    # service lines
            ((sv1, DOUBLES_W / 2), (sv2, DOUBLES_W / 2)),                          # centre service line
            ((half, -0.9), (half, DOUBLES_W + 0.9))]                               # net (posts 0.914 m out)


def draw_template(img=None, colour=(255, 255, 255), th=2, surface=True):
    if img is None:
        img = np.full((TPL_H, TPL_W, 3), (80, 140, 70), np.uint8)                   # green run-off
        if surface:
            x0, y0 = map(int, m2px(0, 0)); x1, y1 = map(int, m2px(LENGTH, DOUBLES_W))
            img[y0:y1, x0:x1] = (170, 100, 40)                                      # blue court (BGR)
    for (a, b) in court_lines_m():
        pa = tuple(int(round(v)) for v in m2px(*a)); pb = tuple(int(round(v)) for v in m2px(*b))
        cv2.line(img, pa, pb, colour, th, cv2.LINE_AA)
    return img


def template_line_mask(th=5):
    m = np.zeros((TPL_H, TPL_W), np.uint8)
    for i, (a, b) in enumerate(court_lines_m()):
        if i == 9:      # skip the net: it is not painted on the ground
            continue
        cv2.line(m, tuple(int(v) for v in m2px(*a)), tuple(int(v) for v in m2px(*b)), 255, th)
    return m


# ----------------------------------------------------------------------------
# Detection
# ----------------------------------------------------------------------------
def court_mask(img, hsv_range):
    hsv = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, np.array(hsv_range[0]), np.array(hsv_range[1]))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    if n < 2:
        return None
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    m = (lab == k).astype(np.uint8) * 255
    # close gaps left by lines, the net and players, then fill holes
    s = max(5, int(0.015 * max(img.shape[:2])) | 1)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (s, s)))
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(m)
    cv2.drawContours(filled, [max(cnts, key=cv2.contourArea)], -1, 255, -1)
    return filled


def quad_from_mask(mask):
    hull = cv2.convexHull(max(cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0],
                              key=cv2.contourArea))
    peri = cv2.arcLength(hull, True)
    for eps in np.linspace(0.01, 0.12, 23):
        ap = cv2.approxPolyDP(hull, eps * peri, True)
        if len(ap) == 4:
            return ap.reshape(4, 2).astype(np.float32)
    return None


def _line_through(points):
    vx, vy, x0, y0 = cv2.fitLine(np.float32(points), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
    return np.array([x0, y0]), np.array([vx, vy])


def _intersect(l1, l2):
    (p, d), (q, e) = l1, l2
    t = np.linalg.solve(np.array([d, -e]).T, q - p)
    return p + t[0] * d


def refine_quad(quad, lines):
    """The coloured surface usually extends past the doubles lines. Move each edge of the
    surface quad inwards onto the outermost painted line parallel to it."""
    segs = cv2.HoughLinesP(lines, 1, np.pi / 360, 20, minLineLength=15, maxLineGap=6)
    if segs is None:
        return quad, 0
    segs = segs.reshape(-1, 4).astype(float)
    centre = quad.mean(0)
    new_lines, moved = [], 0
    for i in range(4):
        a, b = quad[i], quad[(i + 1) % 4]
        d = (b - a) / np.linalg.norm(b - a)
        n = np.array([-d[1], d[0]])
        if (centre - a) @ n < 0:
            n = -n                                         # normal points into the court
        depth = (centre - a) @ n                           # distance from this edge to the centre
        best = []
        for x1, y1, x2, y2 in segs:
            sd = np.array([x2 - x1, y2 - y1]); sd /= np.linalg.norm(sd) + 1e-9
            if abs(sd @ d) < np.cos(np.radians(8)):
                continue                                   # not parallel to this edge
            mid = np.array([(x1 + x2) / 2, (y1 + y2) / 2])
            off = (mid - a) @ n
            along = (mid - a) @ d
            if 0 <= off < 0.35 * depth and -0.05 * np.linalg.norm(b - a) <= along <= 1.05 * np.linalg.norm(b - a):
                best.append((off, (x1, y1), (x2, y2)))
        if best:
            o_min = min(o for o, _, _ in best)
            pts = [p for o, p1, p2 in best if o < o_min + 0.04 * depth for p in (p1, p2)]
            new_lines.append(_line_through(pts)); moved += 1
        else:
            new_lines.append((a, d))
    q = np.float32([_intersect(new_lines[i - 1], new_lines[i]) for i in range(4)])
    # corner i lies between edge i-1 and edge i
    return q, moved


def white_mask(img, region):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (0, 0, 165), (180, 70, 255))
    reg = cv2.dilate(region, np.ones((9, 9), np.uint8))
    return m & reg


def best_homography(quad, lines):
    """Try every assignment of the 4 image corners to the template corners that keeps
    the polygon order (4 rotations x 2 directions); score by line overlap."""
    tpl = template_line_mask() > 0
    best = (-1, None, None)
    order = list(range(4))
    for start in range(4):
        for direction in (1, -1):
            idx = [(start + direction * k) % 4 for k in order]
            src = quad[idx]
            H = cv2.getPerspectiveTransform(src, CORNERS_PX)
            warped = cv2.warpPerspective(lines, H, (TPL_W, TPL_H))
            score = float((warped[tpl] > 0).mean())
            if score > best[0]:
                best = (score, H, src)
    return best


def template_points(step_m=0.2):
    pts = []
    for i, (a, b) in enumerate(court_lines_m()):
        if i == 9:                                         # the net is not painted on the ground
            continue
        a, b = np.array(a, float), np.array(b, float)
        n = max(2, int(np.linalg.norm(b - a) / step_m))
        pts += [m2px(*(a + (b - a) * t)) for t in np.linspace(0, 1, n)]
    return np.float32(pts)


def refine_homography(H, lines, max_d=12.0):
    """Chamfer refinement: adjust the image->template homography so that every painted
    line of the template lands on white paint in the photo (robust least squares on the
    distance transform of the line mask)."""
    from scipy.optimize import least_squares
    dist = cv2.distanceTransform(255 - (lines > 0).astype(np.uint8) * 255, cv2.DIST_L2, 3)
    dist = np.minimum(dist, max_d).astype(np.float32)
    P = template_points()

    def project(h):
        Hi = np.linalg.inv(np.append(h, 1).reshape(3, 3))
        return cv2.perspectiveTransform(P.reshape(-1, 1, 2), Hi).reshape(-1, 2)

    def residuals(h):
        q = project(h)
        x = np.clip(q[:, 0], 0, dist.shape[1] - 1.001); y = np.clip(q[:, 1], 0, dist.shape[0] - 1.001)
        return cv2.remap(dist, x.reshape(-1, 1).astype(np.float32), y.reshape(-1, 1).astype(np.float32),
                         cv2.INTER_LINEAR).ravel()

    h0 = (H / H[2, 2]).ravel()[:8]
    before = float(np.mean(residuals(h0)))
    res = least_squares(residuals, h0, loss="soft_l1", f_scale=2.0, x_scale="jac", max_nfev=400)
    after = float(np.mean(residuals(res.x)))
    if after < before:
        return np.append(res.x, 1).reshape(3, 3), before, after
    return H, before, before


def local_px_per_m(H, x_m, y_m):
    Hinv = np.linalg.inv(H)
    p = cv2.perspectiveTransform(np.float32([[m2px(x_m, y_m)], [m2px(x_m + 1, y_m)], [m2px(x_m, y_m + 1)]]),
                                 Hinv).reshape(3, 2)
    return float((np.linalg.norm(p[1] - p[0]) + np.linalg.norm(p[2] - p[0])) / 2)


def find_players(img, court, H, side_margin=1.0, end_margin=5.0, net_height=1.07):
    """People = blobs that stand out from the surrounding floor colour (not painted lines,
    not the net), with their feet on the court or in the run-off behind the baselines."""
    h, w = img.shape[:2]
    Hinv = np.linalg.inv(H)
    # anything that stands out from the locally uniform court surface: compare each pixel with
    # a median-filtered copy (the filter wipes out objects smaller than ~2 m but keeps the floor)
    k = max(9, int(2.5 * local_px_per_m(H, LENGTH / 2, DOUBLES_W / 2)) | 1)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2Lab).astype(np.float32)
    bg = cv2.cvtColor(cv2.medianBlur(img, k), cv2.COLOR_BGR2Lab).astype(np.float32)
    diff = np.linalg.norm(lab - bg, axis=2)
    stands_out = (diff > 22).astype(np.uint8) * 255
    # painted lines: only where the template says a line is (white clothing stays)
    painted = cv2.warpPerspective(template_line_mask(th=3), Hinv, (w, h))
    painted = cv2.dilate(painted, np.ones((3, 3), np.uint8))
    # the net: from its ground line up to net height (local scale)
    a_m, b_m = court_lines_m()[9]
    g = cv2.perspectiveTransform(np.float32([[m2px(*a_m)], [m2px(*b_m)]]), Hinv).reshape(2, 2)
    up = net_height * local_px_per_m(H, LENGTH / 2, DOUBLES_W / 2)
    net_poly = np.int32([g[0], g[1], g[1] - [0, up], g[0] - [0, up]])
    net = np.zeros((h, w), np.uint8)
    cv2.fillPoly(net, [net_poly], 255)
    net = cv2.dilate(net, np.ones((5, 5), np.uint8))
    zone = np.float32([m2px(-end_margin, -side_margin), m2px(LENGTH + end_margin, -side_margin),
                       m2px(LENGTH + end_margin, DOUBLES_W + side_margin), m2px(-end_margin, DOUBLES_W + side_margin)])
    poly = cv2.perspectiveTransform(zone.reshape(-1, 1, 2), Hinv).astype(np.int32)
    region = np.zeros((h, w), np.uint8)
    cv2.fillPoly(region, [poly], 255)
    # people stand up out of the zone, so allow blobs to extend upwards from it
    reach = int(2.2 * local_px_per_m(H, LENGTH / 2, DOUBLES_W / 2))
    region_up = cv2.dilate(region, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 2 * reach + 1)), anchor=(0, 2 * reach))
    cand = region_up & stands_out & ~painted & ~net
    cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 5)))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(cand)
    players = []
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        ys, xs = np.where(lab == i)
        foot = (float(xs[ys >= ys.max() - 1].mean()), float(ys.max()))
        if cv2.pointPolygonTest(poly, foot, False) < 0:
            continue
        fm = cv2.perspectiveTransform(np.float32([[foot]]), H).reshape(2) / PX_PER_M - MARGIN
        s = local_px_per_m(H, float(fm[0]), float(fm[1]))         # pixels per metre where the blob stands
        if not (1.0 * s <= bh <= 2.6 * s and bw <= 1.3 * s and area >= 0.25 * s * s):
            continue
        players.append(foot)
    return players, poly


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--input", type=Path, default=IN_DIR)
    ap.add_argument("--output", type=Path, default=OUT_DIR)
    ap.add_argument("--points", type=str, default=None, help='clicked foot pixels "u,v;u,v;..."')
    ap.add_argument("--auto-players", action="store_true",
                    help="detect players automatically instead of reading <photo>_points.csv")
    ap.add_argument("--court-hsv", type=str, default=None, help="court colour range h1,s1,v1,h2,s2,v2")
    args = ap.parse_args()
    global COURT_HSV
    if args.court_hsv:
        v = [int(x) for x in args.court_hsv.split(",")]
        COURT_HSV = (tuple(v[:3]), tuple(v[3:]))
    src = args.input
    files = sorted(p for p in src.iterdir() if p.suffix.lower() in IMG_EXT) if src.is_dir() else [src]
    args.output.mkdir(parents=True, exist_ok=True)

    for f in files:
        img = cv2.imread(str(f))
        stem = f.stem
        court = court_mask(img, COURT_HSV)
        if court is None:
            print(f"{f.name}: court colour not found (try --court-hsv)"); continue
        quad = quad_from_mask(court)
        if quad is None:
            print(f"{f.name}: could not fit 4 court corners"); continue
        lines = white_mask(img, court)
        surface_quad = quad.copy()
        quad, n_moved = refine_quad(quad, lines)
        score0, H, src_corners = best_homography(quad, lines)
        H, d_before, d_after = refine_homography(H, lines)
        tpl = template_line_mask() > 0
        score = float((cv2.warpPerspective(lines, H, (TPL_W, TPL_H))[tpl] > 0).mean())
        src_corners = cv2.perspectiveTransform(CORNERS_PX.reshape(-1, 1, 2), np.linalg.inv(H)).reshape(4, 2)
        top = cv2.warpPerspective(img, H, (TPL_W, TPL_H))
        overlay = draw_template(top.copy(), colour=(0, 255, 255), th=1)

        # visualisations
        cv2.imwrite(str(args.output / f"{stem}_1_court_mask.png"), court)
        cv2.imwrite(str(args.output / f"{stem}_2_line_mask.png"), lines)
        viz = img.copy()
        cv2.polylines(viz, [surface_quad.astype(np.int32)], True, (255, 200, 0), 1, cv2.LINE_AA)
        cv2.polylines(viz, [quad.astype(np.int32)], True, (0, 255, 255), 2, cv2.LINE_AA)
        names = ["baseline A / side 1", "baseline B / side 1", "baseline B / side 2", "baseline A / side 2"]
        for p, name in zip(src_corners.astype(int), names):
            cv2.circle(viz, tuple(int(v) for v in p), 5, (0, 0, 255), -1)
        # template lines projected back onto the photo (alignment check)
        Hinv = np.linalg.inv(H)
        for (a, b) in court_lines_m():
            pts = cv2.perspectiveTransform(np.float32([[m2px(*a)], [m2px(*b)]]), Hinv).reshape(2, 2).astype(int)
            cv2.line(viz, tuple(pts[0]), tuple(pts[1]), (0, 0, 255), 1, cv2.LINE_AA)
        cv2.imwrite(str(args.output / f"{stem}_3_detected_court.jpg"), viz)
        cv2.imwrite(str(args.output / f"{stem}_4_top_down_warp.jpg"), top)
        cv2.imwrite(str(args.output / f"{stem}_5_top_down_with_template.jpg"), overlay)

        # players
        names = None
        pts_file = f.parent / f"{stem}_points.csv"            # clicked foot positions: player,u,v
        if args.points:
            feet = [tuple(map(float, p.split(","))) for p in args.points.split(";")]
            source = "--points"
        elif pts_file.exists() and not args.auto_players:
            rows_ = list(csv.reader(open(pts_file)))[1:]
            names = [r[0] for r in rows_]
            feet = [(float(r[1]), float(r[2])) for r in rows_]
            source = pts_file.name
        else:
            feet, _ = find_players(img, court, H)
            source = "automatic detection (experimental)"
        tactical = draw_template()
        rows = []
        if feet:
            proj = cv2.perspectiveTransform(np.float32(feet).reshape(-1, 1, 2), H).reshape(-1, 2)
            pv = img.copy()
            for k, ((u, v), (px, py)) in enumerate(zip(feet, proj)):
                xm, ym = px / PX_PER_M - MARGIN, py / PX_PER_M - MARGIN
                cv2.circle(tactical, (int(px), int(py)), 9, (0, 0, 230), -1, cv2.LINE_AA)
                cv2.circle(tactical, (int(px), int(py)), 9, (255, 255, 255), 2, cv2.LINE_AA)
                cv2.putText(tactical, f"P{k + 1}", (int(px) + 11, int(py) + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
                cv2.circle(pv, (int(u), int(v)), 4, (0, 0, 255), -1)
                cv2.putText(pv, f"P{k + 1}", (int(u) + 5, int(v)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 2)
                rows.append([names[k] if names else f"P{k + 1}", f"{u:.0f}", f"{v:.0f}", f"{xm:.2f}", f"{ym:.2f}"])
            cv2.imwrite(str(args.output / f"{stem}_6_players_in_photo.jpg"), pv)
        cv2.imwrite(str(args.output / f"{stem}_7_tactical_view.png"), tactical)
        with open(args.output / f"{stem}_player_positions.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["player", "image_u", "image_v", "court_x_m (along length)", "court_y_m (across)"])
            w.writerows(rows)

        rep = [f"{f.name}: court corners (px) {[[round(float(a)), round(float(b))] for a, b in src_corners]}"
               f" ({n_moved}/4 edges snapped to painted lines)",
               f"  mean distance from template lines to painted lines: {d_before:.1f} px (corners only) -> "
               f"{d_after:.1f} px (after chamfer refinement)",
               f"  line agreement: {score0:.0%} -> {score:.0%} of the template's line pixels fall on detected white paint",
               f"  players: {len(rows)} (positions from {source})" +
               "".join(f"\n    {r[0]} at ({r[3]} m along, {r[4]} m across)" for r in rows)]
        (args.output / f"{stem}_report.txt").write_text("\n".join(rep) + "\n")
        print("\n".join(rep))


if __name__ == "__main__":
    main()
