# 01 · Automatic Document & ID Scanner

Turns an angled phone photo of a page or card into a flat, clean "scanned" image.

![steps](output/jscanify_test_steps.jpg)

## Pipeline
1. Downscale, blur, and run **Canny on every colour channel** (OR-ed), so a page edge that matches the desk in brightness but not in colour is still found.
2. Dilate the edges, find contours, and keep the largest convex 4-corner polygon (`approxPolyDP`).
3. **Fallback (stretch goal):** if no quadrilateral is found, `HoughLines` finds the four dominant page edges, and their intersections become the corners.
4. Order the corners, `getPerspectiveTransform` + `warpPerspective`.
5. `adaptiveThreshold` (Gaussian) + median filter gives the black-and-white scan.
6. **Batch mode (stretch goal):** every photo in the folder is saved into `all_scans.pdf`.

## Run
```bash
python document_scanner.py                    # demo photos (downloaded if missing)
python document_scanner.py --input photos/    # your own photos
```

## Demo data (real photos, MIT licence; notices in `input/licenses/`)
| File | Source | Content |
|------|--------|---------|
| `jscanify_test.png`, `jscanify_test10.jpg` | puffinsoft/jscanify | letter and form on a dark desk |
| `pyimgscan_card.png` | hacksider/pyimgscan | card at an angle (ID-card stand-in) |
| `fmeow_book.jpg`, `fmeow_magazine.jpg` | fMeow/document-scanner | book cover, magazine |

Some jscanify test photos are copies of images from andrewdcampbell/OpenCV-Document-Scanner, which has no licence file. The two used here are credited to jscanify. No openly licensed ID-card photo exists, so test ID cards with your own (masked) photos.

## Outputs
`*_steps.jpg` (edges → corners → rectified → scanned), `*_corners.jpg`, `*_rectified.jpg`, `*_scanned.png`, `all_scans.pdf`.

## Demo result
4 of 5 photos are rectified correctly using the contour method. The book cover fails: its dark left side blends into the dark table, no 4-corner contour closes, and the Hough fallback locks onto table edges. This is a known limitation of edge-based corner finding when page and background have no contrast.
