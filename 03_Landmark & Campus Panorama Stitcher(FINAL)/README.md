# 03 · Landmark & Campus Panorama Stitcher

Stitches 3 or more overlapping photos, given in **any order**, into one wide panorama.

![panorama](output/panorama_multiband.jpg)

## Pipeline
1. SIFT (default) or ORB keypoints and descriptors on each image (resized to 900 px wide).
2. kNN matching + **Lowe ratio test** (0.75).
3. **RANSAC homography** for every pair. Pairs with fewer than 30 inliers are treated as non-overlapping.
4. **Focal length estimate** from the pairwise homographies (Szeliski & Shum), then **cylindrical projection** of every image. Without it, a wide rotating-camera panorama stretches without limit on a flat plane. `--projection planar` is available for flat scenes.
5. Matching and homographies are repeated on the cylindrical images.
6. **Automatic ordering (stretch goal):** the image with the most inliers is the reference. A maximum-spanning tree over the inlier graph chains each homography to it, and the left-to-right order is read from the warped centres.
7. Inverse warping onto one canvas, then three blends for comparison: naive overwrite, **feather** (distance-transform weights) and **multi-band** (5-level Laplacian pyramids, Burt & Adelson).

## Run
```bash
python panorama_stitcher.py                       # demo photos (downloaded at run time)
python panorama_stitcher.py --input my_photos/
python panorama_stitcher.py --input scans/ --projection planar
```

## Demo data (real photos, downloaded at run time, not committed)
`boat1.jpg`–`boat6.jpg` from OpenCV's test data (`opencv/opencv_extra`, `testdata/stitching`): a river panorama, 3888×2592. They are saved in shuffled order as `shot_A`–`shot_F` to test the automatic ordering. `input/true_order.txt` lists the true order. opencv_extra has no explicit licence file, so the photos are credited as OpenCV test data and are not redistributed in this repo.

## Outputs
`panorama_multiband.jpg`, `panorama_feather.jpg`, `panorama_naive_overwrite.jpg`, `matches_*.jpg` (RANSAC inliers), `pairwise_inliers.csv`, `detected_order.txt`.

## Demo result
The estimated focal length is 793 px at the working size. The recovered order B, F, D, A, E, C is boat1 → boat6, which is correct. The multi-band blend removes the exposure seams that are visible in the naive result. On flat planar projection, the same six images exceeded the memory limit, which is why the cylindrical step was added.
