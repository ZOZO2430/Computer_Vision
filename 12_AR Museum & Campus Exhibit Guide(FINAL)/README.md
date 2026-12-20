# 12 · AR Museum & Campus Exhibit Guide

Point a camera at a printed ArUco marker and an information card appears, anchored to the marker in 3D. Each marker ID shows its own content.

![ar](output/ar_frame_135.jpg)

## Pipeline
1. **Camera calibration:** 9×6-corner chessboard → `findChessboardCorners` + `cornerSubPix` → `calibrateCamera` (k3 fixed at 0) → `camera_calibration.json`. Alternatively, load existing intrinsics with `--camera-yml`.
2. Per frame: `ArucoDetector` with the chosen dictionary.
3. `solvePnP` (`SOLVEPNP_IPPE_SQUARE`) → marker rotation and translation. Quality check: reprojection error of the 4 corners.
4. The info card is defined in the marker's own 3D frame (beside the marker, slightly in front of it), projected with `projectPoints`, warped and blended, with a leader line and 3D axes.
5. **Several markers (stretch goal):** `EXHIBITS` maps marker ID → card. Markers without content get axes only.

## Run
```bash
python ar_exhibit_guide.py                                          # demo
python ar_exhibit_guide.py --make-markers                           # printable DICT_4X4_50 markers
python ar_exhibit_guide.py --calib-dir chessboards/ --input walk.mp4 --marker-size 0.10
python ar_exhibit_guide.py --input walk.mp4 --camera-yml phone.yml --dict DICT_4X4_50
```

## Demo data (real photos and video; licence notices in `input/licenses/`)
| File | Source | Licence | Properties |
|------|--------|---------|------------|
| `calibration/left01–14.jpg` (13 files; left10 does not exist) | opencv/opencv `samples/data` | Apache-2.0 | 640×480, 9×6 board, 25 mm squares |
| `aruco_board.mp4` | fdcl-gwu/aruco-markers `test_data/test_video.mp4` | BSD-3-Clause | first 9 s of the original, re-encoded from bt2020 to H.264/bt709 (the original fails to decode in some OpenCV builds); 1920×1080, 30 fps, DICT_ARUCO_ORIGINAL ids 0–7 shown on a monitor |
| `camera_fdcl.yml` | fdcl-gwu/aruco-markers `calibration_params.yml` | BSD-3-Clause | intrinsics of the camera that filmed the video |

The chessboard photos and the video come from **different cameras**. The demo therefore reports the chessboard calibration on its own and runs the AR on the video's own intrinsics. The printed marker size in the video is not documented; the demo assumes 4 cm, so the reported distances are only to scale, not absolute.

## Outputs
`ar_overlay.mp4`, `ar_frame_*.jpg`, `calibration_corners_example.jpg`, `camera_calibration.json`, `pose_log.csv` (id, translation, rotation, reprojection error), `report.txt`.

## Demo result
- **Calibration:** all 13 boards are detected. RMS reprojection error 0.41 px, fx = 536.5 and fy = 536.4. That matches OpenCV's own `left_intrinsics.yml` for these photos (fx ≈ 535.9).
- **Video:** markers are found in all 270 frames, giving 2064 marker poses. The mean corner reprojection error after `solvePnP` is 0.30 px (95th percentile 0.61 px).
- **False detections:** two frames report id 1023, a false detection from the default detector settings.
