# 06 · Sports Court Line Detector & Top-Down Tactical View (tennis)

Finds a tennis court in a photo taken from the stands and warps it into a top-down tactical diagram, with the players placed in court metres.

![detected](output/tennisground_3_detected_court.jpg)
![tactical](output/tennisground_7_tactical_view.png)

## Pipeline
1. **Court surface:** HSV segmentation of the court colour (blue by default, `--court-hsv` for others). The largest region is kept and its holes (lines, net, players) are closed.
2. **Surface corners:** convex hull → polygon fit to 4 corners.
3. **Painted lines:** a white mask (low saturation, high value) inside the court.
4. **Snap to the doubles lines:** the coloured surface extends past the doubles lines, so each edge of the quad moves inwards onto the outermost painted line parallel to it (`HoughLinesP` segments + robust line fit).
5. **Match to the ITF template:** court 23.77 × 10.97 m, singles 8.23 m, service lines 6.40 m from the net. All 8 corner assignments are tried, and the one whose template lines best overlap the painted lines is kept. This decides which edges are baselines and which are sidelines.
6. **Chamfer refinement:** the homography is adjusted by robust least squares so every template line lies on painted pixels (distance transform of the line mask). This fixes the small corner errors that perspective magnifies at the far end.
7. **Top-down view:** the photo is warped onto the template, and the template is drawn over the warp as an alignment check.
8. **Players (stretch goal, manually clicked as the brief asks):** the foot pixels in `input/<photo>_points.csv` are projected through the homography into court metres. `--auto-players` tries automatic detection instead (blobs that stand out from a median-filtered floor, minus lines and net, 1–2.6 m tall at the local scale). It needs players taller than about 30 px; the players in this photo are about 15 px.

## Run
```bash
python court_tactical_view.py                          # every photo in input/
python court_tactical_view.py --input court.jpg --points "313,224;337,213"
python court_tactical_view.py --auto-players
python court_tactical_view.py --court-hsv 35,40,40,85,255,255    # green court
```

## Input
- `input/tennisground.jpeg` (665 × 461): a hard court with a blue surface and green run-off, shot from the upper stands at a stadium, with four players standing in the far half before play.
- `input/tennisground_points.csv`: the four players' foot positions, marked by eye.

## Result
| Item | Value |
|------|-------|
| Doubles-court corners | (509, 281), (371, 192), (273, 208), (358, 306) |
| Template-to-paint distance | 2.9 px from the corners alone → **2.1 px** after chamfer refinement |
| Template line pixels on white paint | 25 % → **49 %** |

Painted lines are 1–2 px wide in this photo, so 49 % is close to the limit. Player positions in court metres (x along the 23.77 m length, y across the 10.97 m width):

| Player | x (m) | y (m) |
|--------|-------|-------|
| P1, dark kit | 17.0 | 8.7 |
| P2, red/black kit | 19.0 | 5.6 |
| P3, white kit | 14.8 | 7.2 |
| P4, green shirt | 19.1 | 4.4 |

All four are in the far half, between the net (11.9 m) and the far service line (18.3 m) or just behind it, which matches the photo. The red line drawn at the net marks the net's *ground* line; the net tape is about 1 m higher, so it appears above that line in the photo.

## Outputs
`*_1_court_mask.png`, `*_2_line_mask.png`, `*_3_detected_court.jpg` (template projected back onto the photo), `*_4_top_down_warp.jpg`, `*_5_top_down_with_template.jpg`, `*_6_players_in_photo.jpg`, `*_7_tactical_view.png`, `*_player_positions.csv`, `*_report.txt`.
