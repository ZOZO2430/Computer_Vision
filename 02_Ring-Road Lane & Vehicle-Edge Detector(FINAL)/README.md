# 02 · Ring-Road Lane & Vehicle-Edge Detector

A classical, explainable lane-marking detector for dashcam footage.

![frame](output/challenge_frame085.jpg)

## Pipeline
1. Grayscale → **CLAHE** → Gaussian blur.
2. Canny with thresholds set from the frame median (adapts to brightness).
3. Trapezoidal ROI mask, defined as fractions of the frame so any resolution works.
4. `HoughLinesP` → reject near-horizontal segments → split left/right by slope sign and image half.
5. Length-weighted fit `x = m·y + b` per side.
6. **Temporal smoothing:** exponential moving average (α = 0.25). A missing side keeps its last estimate.
7. **Lane-departure warning (stretch goal):** offset from the lane centre in metres (3.5 m lane width). Warning above 0.45 m.

## Run
```bash
python lane_detector.py                    # demo clips (downloaded if missing)
python lane_detector.py --input clip.mp4   # your own dashcam clip
```

## Demo data (real dashcam video, MIT licence, © Udacity; notice in `input/licenses/`)
| File | Source | Properties |
|------|--------|------------|
| `solidWhiteRight.mp4` | udacity/CarND-LaneLines-P1 | 960×540, 25 fps, 8.8 s, straight highway |
| `challenge.mp4` | udacity/CarND-LaneLines-P1 | 1280×720, 25 fps, 10 s, curve, tree shadows, light concrete |

No public night-time clip was found. Add your own to test night robustness.

## Outputs
`*_lanes.mp4` (annotated video), `*_frameNNN.jpg`, `*_edges_roi.jpg`, `*_log.csv` (per-frame detection and offset), `robustness_report.csv`, `offset_plot.png`.

## Demo result
| Clip | Left line found | Right line found | Departure-warning frames |
|------|-----------------|------------------|--------------------------|
| solidWhiteRight | 100 % | 100 % | 0 |
| challenge | 99.6 % | 100 % | 2 |

"Found" means at least one segment passed the filters in that frame. The sample frames show the fitted lines following the painted markings in both clips. The camera in `challenge.mp4` is not mounted at the car's centre, so the measured offset includes that mounting bias.
