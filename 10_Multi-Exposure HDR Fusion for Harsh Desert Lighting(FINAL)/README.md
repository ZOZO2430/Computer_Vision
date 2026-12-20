# 10 · Multi-Exposure HDR Fusion for Harsh Lighting

Merges an exposure bracket into a radiance map and tone-maps it so the bright skylight and windows and the dark dome are all readable.

![comparison](output/comparison_sheet.jpg)

## Pipeline
1. Sort the bracket by exposure time.
2. **Guarded MTB alignment:** median-threshold bitmaps on histogram-equalised images, relative to the middle exposure. Shifts larger than 2 % of the image are rejected, because MTB is unreliable on nearly black frames. `--no-align` skips this step for tripod shots.
3. **Linearise:** undo the sRGB gamma (default), or recover the camera response curve with Debevec & Malik's method (`--response calibrated`, best with many shots about 1 stop apart).
4. **Weighted merge:** `E = Σ w·lin/t / Σ w`. Each pixel gets **one hat weight shared by all three channels** (from its darkest and brightest channel), multiplied by √(t / t_max). Per-channel weights would mix channels from different exposures and tint the shadows.
5. Save the radiance map as `radiance_map.hdr`.
6. **Tone map:** Reinhard global operator (key 0.18, white point at the 99.5th percentile) plus a black point at the 0.5th percentile, then sRGB 8-bit.
7. **Ghost removal (stretch goal):** neighbouring exposures are compared after exposure compensation, on blurred pixels that are well exposed in every channel. Regions that disagree by more than 2× are refilled from the single best-exposed frame.
8. OpenCV's Mertens exposure fusion is saved as a reference.

## Run
```bash
python hdr_fusion.py                      # demo bracket (downloaded at run time)
python hdr_fusion.py --input bracket/ --times 1/1000,1/250,1/60
python hdr_fusion.py --input bracket/ --response calibrated --no-align
```
Or put `exposures.csv` (`file,seconds`) in the bracket folder.

## Demo data (real photos, downloaded at run time, not committed)
Debevec & Malik's **Memorial Church** bracket (SIGGRAPH 97) from OpenCV's test data (`opencv/opencv_extra`, `testdata/cv/hdr/exposures`). The demo uses memorial04, 06, 08, 10 and 12, with exposure times 2 s, 1/2 s, 1/8 s, 1/32 s and 1/128 s, at 484×714. OpenCV's `list.txt` stores **1/t**, and the downloader converts it.

## Outputs
`hdr_reinhard_deghosted.jpg`, `hdr_reinhard_no_deghost.jpg`, `mertens_fusion_reference.jpg`, `radiance_map.hdr`, `radiance_false_colour.png`, `ghost_mask.png`, `comparison_sheet.jpg`, `report.txt` (plus `camera_response_curve.png` with `--response calibrated`).

## Demo result
- **Alignment:** MTB proposed shifts of 63 px and 31 px for the two darkest shots of this tripod sequence. Both were rejected by the guard. Without the guard, the skylight appeared twice.
- **Ghost removal:** this static scene gives a 0 % ghost region.
- **Clipping:** the longest shot has 1.9 % blown pixels; the result has 0.7 % blown (the skylight centre) and 1.0 % crushed (after the black point).
- **Shadows:** the tone-mapped result shows more of the dark dome and side walls than Mertens fusion, with some colour noise in the darkest corners.
- **Response curve:** with only five shots two stops apart, about 1 % of pixels are well exposed in two neighbouring shots. That is too few for a reliable Debevec response curve, so the demo uses the sRGB curve.
