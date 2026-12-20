# 17 · Hajj/Umrah Crowd Density Estimator

Estimates crowd density (people per m²) from an elevated, oblique photo or video and marks safe, caution and overcrowded areas. For video, it also flags areas where density is **rising** quickly.

![density](output/makkah_CV_density.jpg)

## Pipeline
1. **Perspective scale model:** for a flat floor and a pinhole camera, pixels-per-metre across the image grows linearly with the image row: `s(y) = a·(y − y_horizon)`.
   - It is fitted to reference objects of known size, given in `input/<photo>_calibration.json`.
   - Depth is foreshortened by a constant factor, estimated from a feature that is circular on the ground.
2. **Floor region:** a polygon in the same file restricts the analysis to the floor, excluding the Kaaba, buildings and sky.
3. **Head-blob counting:**
   - Dark heads on light clothing are enhanced with a morphological **black-hat**. Its kernel follows the local head size (0.22 m × `s(y)`), on a 3× upscaled image.
   - The result is thresholded and split into connected components.
   - Only compact blobs are kept, since floor shadows are long and thin, and two touching heads count as two.
4. **One detection per person:** near-duplicates are merged. In the near field a head is the *top* of a standing person, so detections below it within one body height (feet, hands, dark clothing) are dropped.
5. **Density map:** a Gaussian per head, converted from per-pixel to per-m² with the local ground scale. The result is drawn as a heat map.
6. **Cell status:** safe ≤ 2, caution ≤ 4, overcrowded > 4 people/m² (configurable). Cells where a head would be smaller than 2.5 px are marked **too far to count** (hatched) and get no status, instead of a misleadingly low density.
7. **Video (stretch goal):** cell densities are smoothed over time, and the slope over the last 10 frames gives the rate of increase. Fast-rising cells are flagged.
8. **Classical baseline:** with hand-marked heads (`<name>_heads.csv`), an edge-density model can be calibrated and the counting error measured.

## Run
```bash
python crowd_density.py                                  # every photo/video in input/
python crowd_density.py --input plaza.mp4 --seconds-per-frame 1
```

## Input
- `input/makkah_CV.jpg` (329 × 403): the Mataf around the Kaaba at sunset, seen from an upper level.
- `input/makkah_CV_calibration.json`, measured by eye:
  - **Kaaba:** its front corner is about 81 px tall at floor level (y = 294). The Kaaba is 13.1 m high, giving 6.2 px/m.
  - **Foreground people:** about 32 px tall at y ≈ 389. At about 1.7 m, that gives 18.6 px/m.
  - **Depth foreshortening 0.30:** the crowd ring around the Kaaba is roughly circular on the ground but about 315 px wide and 76 px deep in the photo.
  - **Floor polygon**, excluding the Kaaba.
  - **Validation:** a strip below row 340 where I counted 36 people by eye.

## Result
| Item | Value |
|------|-------|
| Scale model | px/m = 0.131 · (y − 247), so the horizon is at row 247 |
| Floor in view | about 2,900 m² |
| Heads detected | 766 |
| Validation strip (y ≥ 340) | 42 detected vs 36 counted by eye (+17 %) |
| Cells too far to count | 33 |

In the validation strip, a few feet and floor shadows are still counted, and a few heads in white caps are missed.

**The dense ring around the Kaaba is in the "too far to count" zone.** At this photo's size, heads there are 1–2 px wide, so the density of the densest area is *not* measured. The countable cells show 0.3 people/m² or less, so no caution or overcrowded cells appear. That reflects the photo's resolution, not the real crowd. A photo of 2000 px or more, or a camera closer to the crowd, would bring the ring into the countable zone.

## Outputs
`makkah_CV_density.jpg` (heat map, status cells, hatched too-far cells, summary bar), `makkah_CV_heads.jpg` (every detection), `makkah_CV_heads_detected.csv`, `makkah_CV_scale_model.png` (fitted px/m with the two references), `makkah_CV_report.txt`. Video inputs also give `*_density.mp4` and `*_density_log.csv`.
