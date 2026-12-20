# 07 · Smart Parking Occupancy Counter

Reports which marked bays are occupied from one fixed camera and logs occupancy over time.

![frame](output/frame_0786.jpg)
![chart](output/occupancy_rate_chart.png)

## Pipeline
1. **One-time setup:** bay polygons from a bays file (JSON, or the YAML `coordinates:` format). Each bay mask is eroded slightly. The file is parsed as data only, never `eval` or pickle.
2. Per bay, per frame: **Canny edge density** and **grey-level standard deviation** inside the bay. Cars are textured; empty asphalt is not.
3. **Automatic thresholds:** with no empty-lot photo, both thresholds are set with **Otsu's method** over every sampled bay-frame value in the clip (`texture_histograms.png`). A bay is occupied if either feature is above its threshold.
4. **With an empty-lot photo** (`--empty`), fixed thresholds are used instead: the bay's difference from that photo in edge density and in Lab colour (after brightness normalisation).
5. **Temporal smoothing:** a 15-frame (1 s) majority vote removes flicker from passing cars and people.
6. **Log and chart (stretch goal):** `occupancy_log.csv` and `occupancy_rate_chart.png` (occupancy % and per-bay timeline).

## Run
```bash
python parking_occupancy.py                                   # demo (downloaded at run time)
python parking_occupancy.py --input lot.mp4 --pick-frame      # frame to read bay corners from
python parking_occupancy.py --input lot.mp4 --bays bays.json --empty empty_lot.jpg
```

## Demo data (real video, downloaded at run time, not committed)
| File | Source | Properties |
|------|--------|------------|
| `parking_lot_1.mp4` | olgarose/ParkingLot | 854×480, 15 fps, 150 s, fixed elevated camera |
| `bays.yml` | rhys-lit/perfect-parking-fyp (`coordinates_1.yml`) | 12 bay polygons for that video |
| `hand_labels.csv` | made for this project | 8 frames × 12 bays labelled by eye |

Neither source repo has a licence file, so the files are not redistributed here.

## Demo result
On the 96 hand-labelled bay states, the smoothed decision is correct for **84.4 %**.

| Bays | Accuracy | Reason |
|------|----------|--------|
| 0, 1, 2, 7, 9, 11 | 100 % | |
| 3, 6 | 88 % | |
| 4, 5, 10 | 62–75 % | cars driving across bays 4 and 5 are counted as occupied |
| 8 | 25 % | a black car on dark asphalt has about as much texture as an empty bay with a painted line |

No single texture threshold for the whole lot can separate bay 8's car from an empty bay. The fix is an empty-lot reference photo (`--empty`) or a per-bay calibration. This clip has neither, which is a good discussion point for the write-up.
