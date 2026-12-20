# CSE5635 Computer Vision: Capstone & Portfolio Projects

Ten computer-vision projects from the CSE5635 Capstone & Portfolio Project Catalog. Each one is a
complete classical pipeline written in Python with OpenCV and NumPy.

| # | Project | Tier |
|---|---------|------|
| 01 | Automatic Document & ID Scanner | 1 |
| 02 | Ring-Road Lane & Vehicle-Edge Detector | 1 |
| 03 | Landmark & Campus Panorama Stitcher | 1 |
| 04 | Egyptian Currency Coin Counter & Sorter | 1 |
| 05 | Automated Bubble-Sheet Exam Grader | 1 |
| 06 | Sports Court Line Detector & Top-Down Tactical View | 1 |
| 07 | Smart Parking Occupancy Counter | 2 |
| 10 | Multi-Exposure HDR Fusion for Harsh Desert Lighting | 2 |
| 12 | AR Museum & Campus Exhibit Guide | 2 |
| 17 | Hajj/Umrah Crowd Density Estimator | 3 |

---

## 01 · Automatic Document & ID Scanner

**Problem.** Turn a phone photo of a page or ID card, taken at an angle, into a flat, clean scan.

**How it works**
1. **Edge detection.** The photo is blurred and Canny edges are found on each colour channel
   separately, then combined. This finds a page edge even when the page and the desk are equally
   bright but differ in colour.
2. **Corner finding.** Contours are traced on the edge map, and the largest convex shape that
   simplifies to 4 points (`approxPolyDP`) is taken as the page. If none is found, a Hough-line
   fallback detects the four strongest straight edges and uses their intersections as the
   corners. No clicks are needed.
3. **Homography.** The 4 corners are ordered (top-left, top-right, bottom-right, bottom-left) and
   mapped to a rectangle whose size comes from the measured edge lengths. `warpPerspective`
   removes the perspective tilt.
4. **Scan look.** Adaptive Gaussian thresholding gives black text on white paper even under uneven
   lighting. A median filter removes speckle.
5. **Batch output.** Every photo in a folder is processed and all scans are saved into one PDF.

**Concepts:** Canny edges, contours and polygon approximation, Hough transform, line intersection,
planar homography, perspective warping, adaptive thresholding.

---

## 02 · Ring-Road Lane & Vehicle-Edge Detector

**Problem.** Detect lane markings in dashcam video with an explainable method that can be checked
step by step, unlike a black-box network.

**How it works**
1. **Pre-processing.** Grayscale, then CLAHE (contrast-limited adaptive histogram equalisation)
   to lift faint night markings, then Gaussian blur.
2. **Edges.** Canny thresholds are set from the frame's median brightness, so they adapt to day
   and night.
3. **Region of interest.** A trapezoid mask keeps only the road area in front of the car.
4. **Line segments.** Probabilistic Hough (`HoughLinesP`) finds segments. Near-horizontal ones are
   discarded, and the rest are split into left and right lanes by slope sign and position.
5. **Line fit.** Each side is fitted as `x = m·y + b`, weighted by segment length.
6. **Temporal smoothing.** An exponential moving average across frames stops the lines jittering.
   If one side is missing for a frame, the last estimate is kept.
7. **Lane-departure warning.** The car's offset from the lane centre is converted from pixels to
   metres using a known lane width (3.5 m). A warning is shown above 0.45 m.

**Concepts:** CLAHE, Canny, ROI masking, probabilistic Hough transform, weighted least squares,
exponential moving average, pixel-to-metre scaling.

---

## 03 · Landmark & Campus Panorama Stitcher

**Problem.** Stitch three or more overlapping photos, given in any order, into one wide panorama.

**How it works**
1. **Features.** SIFT (or ORB) keypoints and descriptors are extracted from every image.
2. **Matching.** Descriptors are matched with k-nearest neighbours. Lowe's ratio test keeps a match
   only if its best distance is clearly smaller than the second best.
3. **Geometry.** For every image pair, RANSAC fits a homography and rejects wrong matches. The
   number of inliers measures how strongly two images overlap.
4. **Automatic ordering.** The image with the most total inliers becomes the reference. A
   maximum-spanning tree over the inlier graph links every other image to it, and homographies are
   chained along the tree. The left-to-right order is read from where each image lands.
5. **Warping.** All images are inverse-warped onto one shared canvas.
6. **Blending.** Three methods are compared:
   - *Naive overwrite*: shows the visible seams.
   - *Feathering*: each pixel is weighted by its distance to its image's border.
   - *Multi-band blending* (Burt & Adelson): images are split into Laplacian pyramid bands. Low
     frequencies are blended over a wide area and fine detail over a narrow one. This hides
     exposure differences without blurring edges.

**Concepts:** SIFT/ORB features, ratio test, RANSAC, homography estimation and chaining, spanning
trees, inverse warping, distance transform, Gaussian/Laplacian pyramids.

---

## 04 · Egyptian Currency Coin Counter & Sorter

**Problem.** Count scattered coins in one overhead photo, identify each denomination and give
the total value.

**How it works**
1. **Scale calibration.** A printed black square of known size (50 mm) is found as the largest
   dark 4-corner contour. Its side length in pixels gives pixels per millimetre.
2. **Circle detection.** After blurring, `HoughCircles` finds the coins. The search radius range
   is computed from the known coin sizes and the measured scale.
3. **Size classification.** Each circle's diameter is converted to millimetres and matched to the
   nearest denomination (1 pound, 50 piastres, 25 piastres).
4. **Colour check.** The HSV saturation of the coin's centre and outer ring decides between
   gold, silver and bimetallic. This separates denominations whose sizes are close.
5. **Total.** The values of all detected coins are added up.

**Concepts:** reference-object calibration, contour shape tests, Hough circle transform, HSV
colour analysis, nearest-neighbour classification.

---

## 05 · Automated Bubble-Sheet Exam Grader

**Problem.** Grade photographed multiple-choice answer sheets, analyse how each question
performed, and flag unclear sheets instead of guessing.

**How it works**
1. **Sheet alignment.** Four solid black corner markers are detected with Otsu thresholding and
   contour tests. A homography maps the photo onto the known template layout.
2. **Lighting correction.** The image is divided by a heavily blurred copy of itself to flatten
   shadows, then adaptive thresholding is applied.
3. **Bubble detection.** Contours are filtered by size, aspect ratio and circularity, then sorted
   into a 30 × 5 grid (questions × options A–E).
4. **Fill measurement.** Each bubble gets a fill score from how much darker its inner disc is
   than the paper.
5. **Decision.** One filled bubble is the answer. Two or more filled bubbles are flagged
   **MULTIPLE**, a light mark is flagged **FAINT**, and no mark is BLANK. Flagged questions go
   to a manual-review list.
6. **Item analysis.**
   - *Facility index*: the share of students who answered the question correctly.
   - *Discrimination index*: correct rate in the top 27 % of students minus the bottom 27 %. A low
     value means the question does not separate strong from weak students.

**Concepts:** fiducial markers, homography rectification, illumination normalisation, adaptive
thresholding, contour shape descriptors, grid sorting, classical test theory (facility and
discrimination).

---

## 06 · Sports Court Line Detector & Top-Down Tactical View

**Problem.** Find a basketball court's lines in a photo taken from the stands and convert the view
into a top-down tactical diagram, with player positions in metres.

**How it works**
1. **Line segmentation.** Court paint is isolated in HSV colour space (low saturation, high
   brightness).
2. **Segment detection.** Canny edges and `HoughLinesP` give line segments. These are split by
   angle into near-horizontal (sidelines) and steep (baselines) groups.
3. **Court boundary.** The outermost line in each group is a court edge. Each edge is refitted
   with a robust line fit (`fitLine`), and the four intersections are the court corners.
4. **Template matching.** The corners are matched to a FIBA court model (28 m × 15 m). The
   resulting homography warps the photo into a top-down view.
5. **Player projection.** A player's foot point in the image is mapped through the same
   homography to court coordinates in metres. Players are found by jersey colour or given as
   clicked points.

**Concepts:** HSV colour segmentation, Hough transform, orientation clustering, robust line
fitting, model-to-image homography, ground-plane projection.

---

## 07 · Smart Parking Occupancy Counter

**Problem.** Report which parking bays are occupied from one fixed camera, and log occupancy over
a day.

**How it works**
1. **One-time setup.** Each bay is defined as a polygon, and one photo of the empty lot is stored
   as the reference. Each bay region is shrunk slightly so the painted lines are ignored.
2. **Features per bay**
   - *Edge density*: the share of Canny edge pixels compared with the empty lot. A car adds
     windows, outlines and shadows.
   - *Colour difference*: distance from the empty lot in Lab colour space. Global brightness is
     normalised first so daylight changes and passing clouds are not mistaken for cars.
3. **Classification.** A bay is occupied when either feature passes its threshold.
4. **Temporal smoothing.** A majority vote over recent frames removes short false detections,
   such as a car manoeuvring across a bay. The live view votes over past frames only. The day log
   uses a window centred on each frame, so it has no delay.
5. **Day report.** Occupancy is logged per bay and plotted as an occupancy-rate chart.

**Concepts:** region-of-interest analysis, edge density, Lab colour difference, background
reference, brightness normalisation, majority-vote filtering, time-series logging.

---

## 10 · Multi-Exposure HDR Fusion for Harsh Desert Lighting

**Problem.** Desert scenes combine blinding sun and deep shadow beyond what one photo can record.
Merge an exposure bracket so detail survives at both ends.

**How it works**
1. **Alignment.** Median-threshold bitmaps (`AlignMTB`) correct small hand-held shifts between
   shots.
2. **Linearisation.** The sRGB gamma curve is undone so pixel values are proportional to light.
3. **Radiance merge.** Each exposure estimates scene radiance as `linear value / exposure time`.
   The estimates are averaged with a "hat" weight that trusts mid-range pixels and ignores
   clipped ones. Longer exposures get extra weight because they are less noisy.
4. **Tone mapping.** The Reinhard global operator compresses the very wide radiance range back
   into a displayable 8-bit image while keeping local contrast.
5. **Ghost removal.** Moving objects create transparent "ghosts". Neighbouring exposures are
   compared after correcting for exposure time. Regions that disagree are refilled from the
   single best-exposed shot, so a moving person appears once.
6. **Reference.** Mertens exposure fusion (which needs no radiance map) is produced for
   comparison.

**Concepts:** camera response and gamma, radiance estimation, weighted averaging, dynamic range,
tone mapping, image alignment, ghost detection, exposure fusion.

---

## 12 · AR Museum & Campus Exhibit Guide

**Problem.** Point a camera at a printed marker beside an exhibit and show an information card
that stays fixed to the marker in 3D.

**How it works**
1. **Camera calibration.** Chessboard corners from several photos are used to estimate the
   camera's intrinsic matrix (focal length, principal point) and lens distortion with
   `calibrateCamera`.
2. **Marker detection.** ArUco markers are square binary patterns with unique IDs. OpenCV's
   `ArucoDetector` finds each marker's 4 corners and its ID.
3. **Pose estimation.** `solvePnP` with the IPPE-square method computes the marker's rotation and
   translation relative to the camera, using the known marker size and the calibration.
4. **3D overlay.** The info card is defined as a rectangle in the marker's own 3D coordinates,
   beside the marker and slightly in front of the wall. It is projected into the image with
   `projectPoints` and blended in, so it follows the marker's perspective as the camera moves.
5. **Multiple exhibits.** Each marker ID maps to its own card content.

**Concepts:** pinhole camera model, intrinsic calibration, lens distortion, fiducial markers,
Perspective-n-Point pose estimation, 3D-to-2D projection, augmented reality rendering.

---

## 17 · Hajj/Umrah Crowd Density Estimator

**Problem.** Estimate crowd density (people per m²) from an elevated camera, warn when areas
become dangerous, and warn when density is rising quickly.

**How it works**
1. **Classical baseline: edge density.** More people produce more edges. The edge share in each
   2 m × 2 m cell is converted to a people count with a linear model calibrated on one annotated
   frame.
2. **Head-blob counting.** From above, heads are small dark blobs on lighter clothing.
   Morphological **black-hat** filtering highlights exactly such blobs. After thresholding,
   connected components are counted. Blobs much larger than one head are split with k-means,
   using the expected head size from the ground scale.
3. **Density map.** A Gaussian is placed at every detected head and scaled to people per m²,
   giving a smooth heat map.
4. **Safety levels.** Each cell is marked safe, caution or overcrowded against configurable
   density thresholds.
5. **Rate of increase.** Cell densities are smoothed over time, and a line fitted over recent
   frames gives the growth rate in people/m² per minute. Fast-rising cells are flagged before
   they become overcrowded. The rate is the more actionable safety signal.

**Concepts:** texture/edge density, morphological black-hat transform, connected components,
k-means splitting, kernel density estimation, grid aggregation, temporal trend estimation.
