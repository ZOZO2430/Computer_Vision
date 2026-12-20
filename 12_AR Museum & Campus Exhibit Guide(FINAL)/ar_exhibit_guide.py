"""
Project 12 - AR Museum & Campus Exhibit Guide
============================================
Point a camera at a printed marker next to an exhibit and an information card
appears anchored to the marker in 3D.

Pipeline
    one-time camera calibration (chessboard, cv2.calibrateCamera)
    -> detect ArUco markers in each frame -> solvePnP (IPPE_SQUARE) for the
       marker pose -> project an info card defined in the marker's 3D frame
       -> warp + blend the card into the frame (plus 3D axes)
Stretch goal (implemented)
    Multiple distinct markers, each triggering its own overlay content
    (EXHIBITS dictionary below). Markers without content get pose axes only.

Usage
    python ar_exhibit_guide.py                 # demo: downloads real calibration photos + ArUco video
    python ar_exhibit_guide.py --calib-dir chessboards/ --input walk.mp4 --marker-size 0.10
    python ar_exhibit_guide.py --input walk.mp4 --camera-yml my_camera.yml --dict DICT_4X4_50
    python ar_exhibit_guide.py --make-markers  # printable markers -> output/markers/

Use the SAME camera for the chessboard photos and the video (or pass --camera-yml).
Print markers so the black square is exactly --marker-size metres.

Demo data
    calibration  opencv/opencv samples/data left01..left14.jpg (13 photos, 9x6 board,
                 25 mm squares, Apache-2.0)
    AR video     fdcl-gwu/aruco-markers test_data/test_video.mp4 (BSD-3-Clause), first 9 s
                 re-encoded to H.264/bt709 as input/aruco_board.mp4; its own camera
                 intrinsics in input/camera_fdcl.yml (calibration_params.yml)
    The two come from different cameras, so the chessboard calibration is reported on
    its own and the video uses the intrinsics that ship with it.
"""
import argparse
import csv
import json
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
IN_DIR, OUT_DIR = HERE / "input", HERE / "output"
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}

MARKER_SIZE_M = 0.10
BOARD = (9, 6)            # inner corners
SQUARE_M = 0.025

EXHIBITS = {
    # demo video (DICT_ARUCO_ORIGINAL board, ids 0-7): cards on the right-hand column
    3: ("Pharaonic Sundial", "c. 1500 BC  |  Hall A", "Shadow clock used to split", "daylight into 12 hours."),
    7: ("Lab 9: Mini ISP", "CSE381 student project", "Demosaic, white balance", "and gamma, step by step."),
    # your own printed markers (DICT_4X4_50)
    12: ("Engineering Building", "Opened 2004  |  Floor 3", "Computer vision lab:", "room 3.14, open 9-17."),
    23: ("Main Library", "Ground floor", "Arabic manuscripts", "collection, open 9-17."),
}

RAW = "https://raw.githubusercontent.com"
CALIB_IDS = ["01", "02", "03", "04", "05", "06", "07", "08", "09", "11", "12", "13", "14"]   # left10 does not exist
VIDEO_URL = f"{RAW}/fdcl-gwu/aruco-markers/master/test_data/test_video.mp4"
CAMERA_URL = f"{RAW}/fdcl-gwu/aruco-markers/master/calibration_params.yml"


def fetch_demo_inputs():
    import urllib.request
    cal = IN_DIR / "calibration"
    cal.mkdir(parents=True, exist_ok=True)
    for n in CALIB_IDS:
        if not (cal / f"left{n}.jpg").exists():
            print(f"[demo] downloading left{n}.jpg")
            urllib.request.urlretrieve(f"{RAW}/opencv/opencv/4.x/samples/data/left{n}.jpg", cal / f"left{n}.jpg")
    if not (IN_DIR / "camera_fdcl.yml").exists():
        urllib.request.urlretrieve(CAMERA_URL, IN_DIR / "camera_fdcl.yml")
    if not (IN_DIR / "aruco_board.mp4").exists():
        raw = IN_DIR / "test_video_original.mp4"
        print("[demo] downloading the ArUco test video (13 MB)")
        urllib.request.urlretrieve(VIDEO_URL, raw)
        # the original is tagged bt2020, which some OpenCV builds cannot decode
        if shutil.which("ffmpeg"):
            subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(raw), "-t", "9", "-vf",
                            "scale=in_color_matrix=bt2020:out_color_matrix=bt709,format=yuv420p",
                            "-colorspace", "bt709", "-c:v", "libx264", "-crf", "23", "-an",
                            str(IN_DIR / "aruco_board.mp4")], check=True)
            raw.unlink()
        else:
            raw.rename(IN_DIR / "aruco_board.mp4")


def load_camera_yml(path):
    fs = cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)
    K, dist = fs.getNode("camera_matrix").mat(), fs.getNode("distortion_coefficients").mat()
    fs.release()
    if K is None or dist is None:
        raise SystemExit(f"{path}: needs camera_matrix and distortion_coefficients")
    return K, dist.ravel()


def make_marker_img(dictionary, mid, px=200):
    return cv2.aruco.generateImageMarker(dictionary, mid, px)


# ------------------------------- calibration ---------------------------------
def calibrate(cal_dir, out_dir):
    objp = np.zeros((BOARD[0] * BOARD[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:BOARD[0], 0:BOARD[1]].T.reshape(-1, 2) * SQUARE_M
    obj, img_pts, size = [], [], None
    files = sorted(p for p in cal_dir.iterdir() if p.suffix.lower() in IMG_EXT)
    for k, f in enumerate(files):
        g = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
        size = g.shape[::-1]
        ok, c = cv2.findChessboardCorners(g, BOARD, cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE)
        if not ok:
            continue
        c = cv2.cornerSubPix(g, c, (11, 11), (-1, -1), (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3))
        obj.append(objp); img_pts.append(c)
        if k == 0:
            viz = cv2.drawChessboardCorners(cv2.cvtColor(g, cv2.COLOR_GRAY2BGR), BOARD, c, ok)
            cv2.imwrite(str(out_dir / "calibration_corners_example.jpg"), viz)
    if len(obj) < 5:
        raise SystemExit(f"only {len(obj)} chessboards found - need at least 5")
    # k3 is fixed to 0: with a phone-like lens and ~15 views it otherwise over-fits
    rms, K, dist, _, _ = cv2.calibrateCamera(obj, img_pts, size, None, None, flags=cv2.CALIB_FIX_K3)
    return dict(rms=rms, K=K, dist=dist.ravel(), used=len(obj), total=len(files), size=size)


# ---------------------------------- AR ---------------------------------------
def info_card(mid):
    title, sub, l1, l2 = EXHIBITS.get(mid, (f"Marker {mid}", "no content registered", "", ""))
    card = np.full((240, 520, 3), (45, 35, 25), np.uint8)
    cv2.rectangle(card, (0, 0), (519, 239), (0, 200, 255), 6)
    cv2.putText(card, title, (20, 55), cv2.FONT_HERSHEY_DUPLEX, 1.1, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(card, sub, (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2, cv2.LINE_AA)
    cv2.putText(card, l1, (20, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (230, 230, 230), 2, cv2.LINE_AA)
    cv2.putText(card, l2, (20, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (230, 230, 230), 2, cv2.LINE_AA)
    return card


def marker_object_points(s):
    # IPPE_SQUARE order: TL, TR, BR, BL with marker Y axis up, Z out of the marker
    return np.float32([[-s / 2, s / 2, 0], [s / 2, s / 2, 0], [s / 2, -s / 2, 0], [-s / 2, -s / 2, 0]])


def overlay_card(frame, card, rvec, tvec, K, dist, s):
    # card sits beside the marker, slightly in front of the wall (z > 0 toward the viewer)
    cw, ch = 2.6 * s, 1.2 * s
    x0, y0 = 0.75 * s, 0.6 * s
    obj = np.float32([[x0, y0 + ch, 0.02], [x0 + cw, y0 + ch, 0.02], [x0 + cw, y0, 0.02], [x0, y0, 0.02]])
    # the distortion polynomial is only valid inside the calibrated field of view:
    # outside it, project the card with the pinhole model; skip cards behind the camera
    R, _ = cv2.Rodrigues(rvec)
    pc = (R @ obj.T + tvec.reshape(3, 1)).T
    if (pc[:, 2] < 0.05).any():
        return frame
    xn = np.abs(pc[:, :2] / pc[:, 2:3])
    lim = np.array([frame.shape[1], frame.shape[0]]) / 2 / np.array([K[0, 0], K[1, 1]])
    use_dist = dist if (xn <= lim * 1.05).all() else np.zeros_like(dist)
    img_pts, _ = cv2.projectPoints(obj, rvec, tvec, K, use_dist)
    dst = img_pts.reshape(4, 2).astype(np.float32)
    src = np.float32([[0, 0], [card.shape[1], 0], [card.shape[1], card.shape[0]], [0, card.shape[0]]])
    Hm = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(card, Hm, (frame.shape[1], frame.shape[0]))
    mask = cv2.warpPerspective(np.full(card.shape[:2], 255, np.uint8), Hm, (frame.shape[1], frame.shape[0]))
    blend = cv2.addWeighted(frame, 0.15, warped, 0.85, 0)
    out = np.where(mask[..., None] > 0, blend, frame)
    # leader line from the marker centre to the card
    a, _ = cv2.projectPoints(np.float32([[0, 0, 0], [x0, y0, 0.02]]), rvec, tvec, K, use_dist)
    a = a.reshape(-1, 2).astype(int)
    cv2.line(out, tuple(a[0]), tuple(a[1]), (0, 200, 255), 2, cv2.LINE_AA)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--input", type=Path, default=None, help="video of the markers")
    ap.add_argument("--calib-dir", type=Path, default=None, help="folder of chessboard photos")
    ap.add_argument("--camera-yml", type=Path, default=None,
                    help="OpenCV YAML with camera_matrix + distortion_coefficients for the video camera")
    ap.add_argument("--dict", default="DICT_4X4_50", help="ArUco dictionary name, e.g. DICT_4X4_50")
    ap.add_argument("--marker-size", type=float, default=MARKER_SIZE_M, help="black square side (m)")
    ap.add_argument("--output", type=Path, default=OUT_DIR)
    ap.add_argument("--make-markers", action="store_true")
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, args.dict))
    if args.make_markers:
        (args.output / "markers").mkdir(exist_ok=True)
        for mid in EXHIBITS:
            m = cv2.copyMakeBorder(make_marker_img(dictionary, mid, 600), 60, 60, 60, 60,
                                   cv2.BORDER_CONSTANT, value=255)
            cv2.imwrite(str(args.output / "markers" / f"marker_{mid}.png"), m)
        print("markers -> output/markers/ (print so the black square is", args.marker_size * 1000, "mm)")
        return
    demo = args.input is None
    if demo:
        fetch_demo_inputs()
        args.input = IN_DIR / "aruco_board.mp4"
        args.calib_dir = args.calib_dir or IN_DIR / "calibration"
        args.camera_yml = args.camera_yml or IN_DIR / "camera_fdcl.yml"
        args.dict = "DICT_ARUCO_ORIGINAL"
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_ARUCO_ORIGINAL)
        args.marker_size = 0.04      # marker size on the monitor is not documented: assumed 4 cm

    rep = []
    # 1) calibration from chessboard photos
    K = dist = None
    if args.calib_dir:
        cal = calibrate(args.calib_dir, args.output)
        K, dist = cal["K"], cal["dist"]
        rep += [f"chessboard calibration ({args.calib_dir.name}): {cal['used']}/{cal['total']} boards used, "
                f"RMS reprojection error {cal['rms']:.3f} px, image {cal['size'][0]}x{cal['size'][1]}",
                f"  fx={K[0, 0]:.1f} fy={K[1, 1]:.1f} cx={K[0, 2]:.1f} cy={K[1, 2]:.1f}  "
                f"k1,k2,p1,p2 = {np.round(dist[:4], 4).tolist()}"]
        json.dump({"K": K.tolist(), "dist": dist.tolist(), "rms": cal["rms"], "image_size": cal["size"]},
                  open(args.output / "camera_calibration.json", "w"), indent=2)
    if args.camera_yml:
        K, dist = load_camera_yml(args.camera_yml)
        rep.append(f"video camera intrinsics from {args.camera_yml.name}: fx={K[0, 0]:.1f} fy={K[1, 1]:.1f}")
    if K is None:
        raise SystemExit("give --calib-dir (chessboard photos) or --camera-yml")

    # 2) AR on the video
    detector = cv2.aruco.ArucoDetector(dictionary, cv2.aruco.DetectorParameters())
    cards = {}
    cap = cv2.VideoCapture(str(args.input))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    fw, fh = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    vw = cv2.VideoWriter(str(args.output / "ar_overlay.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (fw, fh))
    objp = marker_object_points(args.marker_size)
    snaps = {int(n_total * q) for q in (0.1, 0.5, 0.9)}
    log, reproj, f, frames_with = [], [], 0, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        corners, ids, _ = detector.detectMarkers(frame)
        out = frame.copy()
        if ids is not None:
            frames_with += 1
            for c, mid in zip(corners, ids.ravel()):
                pts = c.reshape(4, 2)
                ok_p, rvec, tvec = cv2.solvePnP(objp, pts, K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
                if not ok_p:
                    continue
                back, _ = cv2.projectPoints(objp, rvec, tvec, K, dist)
                err = float(np.linalg.norm(back.reshape(4, 2) - pts, axis=1).mean())
                reproj.append(err)
                if int(mid) in EXHIBITS:
                    cards.setdefault(int(mid), info_card(int(mid)))
                    out = overlay_card(out, cards[int(mid)], rvec, tvec, K, dist, args.marker_size)
                cv2.aruco.drawDetectedMarkers(out, [c], np.array([[mid]]))
                cv2.drawFrameAxes(out, K, dist, rvec, tvec, args.marker_size * 0.6, 3)
                log.append([f, int(mid), *np.round(tvec.ravel(), 5), *np.round(rvec.ravel(), 5), round(err, 3)])
        cv2.putText(out, f"markers: {0 if ids is None else len(ids)}", (20, 50), cv2.FONT_HERSHEY_SIMPLEX,
                    1.4, (255, 255, 255), 3)
        vw.write(out)
        if f in snaps:
            cv2.imwrite(str(args.output / f"ar_frame_{f:03d}.jpg"), out)
        f += 1
    vw.release()
    with open(args.output / "pose_log.csv", "w", newline="") as fh_:
        w = csv.writer(fh_)
        w.writerow(["frame", "marker_id", "tx_m", "ty_m", "tz_m", "rx", "ry", "rz", "reproj_err_px"])
        w.writerows(log)
    ids_seen = sorted(set(r[1] for r in log))
    per_id = {i: sum(1 for r in log if r[1] == i) for i in ids_seen}
    rep.append(f"video {args.input.name}: {f} frames, markers found in {frames_with} frames, "
               f"{len(log)} marker poses ({args.dict}, marker size {args.marker_size} m)")
    rep.append("  detections per id: " + ", ".join(f"{i}:{n}" for i, n in per_id.items()))
    if reproj:
        rep.append(f"  corner reprojection error after solvePnP: mean {np.mean(reproj):.2f} px, "
                   f"95th percentile {np.percentile(reproj, 95):.2f} px")
    if demo:
        rep.append("  note: the printed marker size in the demo video is not documented, so the "
                   "translations in pose_log.csv are scaled by the assumed 4 cm")
    (args.output / "report.txt").write_text("\n".join(rep) + "\n")
    print("\n".join(rep))


if __name__ == "__main__":
    main()
