# CSE5635 Computer Vision: Capstone & Portfolio Projects

Ten computer-vision projects from the CSE5635 Capstone & Portfolio Project Catalog. Each one is a
complete classical pipeline written in Python with OpenCV and NumPy.

| # | Project | Tier | Input data |
|---|---------|------|------------|
| 01 | Automatic Document & ID Scanner | 1 | Real photos (jscanify, pyimgscan, fMeow repos) |
| 02 | Ring-Road Lane & Vehicle-Edge Detector | 1 | Real dashcam video (Udacity CarND) |
| 03 | Landmark & Campus Panorama Stitcher | 1 | Real photos (OpenCV "boat" stitching set) |
| 04 | Egyptian Currency Coin Counter & Sorter | 1 | Own photos |
| 05 | Automated Bubble-Sheet Exam Grader | 1 | Own photos of the printed template |
| 06 | Sports Court Line Detector & Top-Down Tactical View | 1 | Own photo |
| 07 | Smart Parking Occupancy Counter | 2 | Real fixed-camera video (olgarose/ParkingLot) |
| 10 | Multi-Exposure HDR Fusion for Harsh Desert Lighting | 2 | Real bracket (Debevec's Memorial Church) |
| 12 | AR Museum & Campus Exhibit Guide | 2 | Real chessboard photos (OpenCV) + ArUco video (fdcl-gwu) |
| 17 | Hajj/Umrah Crowd Density Estimator | 3 | Own photo or video |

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

**Data:** phone photos of letters, forms, a card, a book and a magazine on desks.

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

**Data:** Udacity highway dashcam clips: a straight daytime road, and a curved road with tree
shadows and light concrete.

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
4. **Cylindrical projection.** The camera's focal length is estimated from the homographies, and
   every image is re-projected onto a cylinder. On a flat plane, a wide panorama taken by
   rotating the camera stretches towards the edges until the canvas is enormous. On a cylinder,
   the rotation becomes an almost pure sideways shift.
5. **Automatic ordering.** Matching is repeated on the cylindrical images. The image with the most
   total inliers becomes the reference, a maximum-spanning tree over the inlier graph links every
   other image to it, and homographies are chained along the tree. The left-to-right order is
   read from where each image lands.
6. **Warping.** All images are inverse-warped onto one shared canvas.
7. **Blending.** Three methods are compared:
   - *Naive overwrite*: shows the visible seams.
   - *Feathering*: each pixel is weighted by its distance to its image's border.
   - *Multi-band blending* (Burt & Adelson): images are split into Laplacian pyramid bands. Low
     frequencies are blended over a wide area and fine detail over a narrow one. This hides
     exposure differences without blurring edges.

**Data:** six overlapping photos of a river panorama, given in shuffled order.

**Concepts:** SIFT/ORB features, ratio test, RANSAC, homography estimation and chaining, focal-length
estimation, cylindrical projection, spanning trees, inverse warping, distance transform,
Gaussian/Laplacian pyramids.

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

**Data:** your own overhead photos of Egyptian coins next to a printed reference square.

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

**Data:** your own photos of filled copies of the project's printed answer-sheet template.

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

**Data:** your own photo of a basketball court from the stands, with all four corners visible.

**Concepts:** HSV colour segmentation, Hough transform, orientation clustering, robust line
fitting, model-to-image homography, ground-plane projection.

---

## 07 · Smart Parking Occupancy Counter

**Problem.** Report which parking bays are occupied from one fixed camera, and log occupancy over
time.

**How it works**
1. **One-time setup.** Each bay is defined as a polygon (read from a JSON or YAML file as plain
   data). Each bay region is shrunk slightly so painted lines at its edge are ignored.
2. **Texture features per bay.** A parked car has windows, outlines, reflections and shadows;
   empty asphalt is smooth. Two features measure this inside each bay:
   - *Edge density*: the share of Canny edge pixels.
   - *Grey-level standard deviation*: how much the brightness varies.
3. **Automatic thresholds.** Without a photo of the empty lot, each feature's threshold is chosen
   with Otsu's method. Otsu treats all bay readings in the clip as two groups (free and occupied)
   and finds the value that separates them best. A bay is occupied if either feature is above
   its threshold.
4. **Empty-lot reference (optional).** If a photo of the empty lot is available, each bay is
   compared with its empty appearance (edge density and Lab colour difference after brightness
   normalisation). This handles dark cars that have little texture.
5. **Temporal smoothing.** A majority vote over the last second of frames removes flicker from
   passing cars and pedestrians.
6. **Report.** Occupancy is logged per bay and plotted as an occupancy-rate chart and a per-bay
   timeline.

**Data:** a 150 s video from a fixed elevated camera over an outdoor car park, with 12 bay polygons.

**Concepts:** region-of-interest analysis, edge density, texture statistics, Otsu thresholding,
background reference, Lab colour difference, majority-vote filtering, time-series logging.

---

## 10 · Multi-Exposure HDR Fusion for Harsh Desert Lighting

**Problem.** Scenes that combine blinding light and deep shadow exceed what one photo can record.
Merge an exposure bracket so detail survives at both ends.

**How it works**
1. **Alignment.** Median-threshold bitmaps (MTB) correct small hand-held shifts between shots. The
   images are histogram-equalised first, and implausibly large shifts are rejected, because MTB
   gives wrong answers on nearly black frames.
2. **Linearisation.** The camera's tone curve is undone, so pixel values become proportional to
   light. Either a standard sRGB curve is assumed, or the real response curve is recovered from
   the bracket itself with Debevec & Malik's method.
3. **Radiance merge.** Each exposure estimates scene radiance as `linear value / exposure time`.
   The estimates are averaged with a "hat" weight that trusts mid-range pixels and ignores
   clipped ones. Longer exposures get extra weight because they are less noisy. One shared
   weight per pixel keeps the three colour channels consistent.
4. **Tone mapping.** The Reinhard global operator compresses the very wide radiance range into a
   displayable 8-bit image. A black point restores contrast.
5. **Ghost removal.** Moving objects create transparent "ghosts". Neighbouring exposures are
   compared after correcting for exposure time. Regions that disagree are refilled from the single
   best-exposed shot, so a moving object appears once.
6. **Reference.** Mertens exposure fusion (which needs no radiance map) is produced for
   comparison.

**Data:** Debevec & Malik's Memorial Church bracket: five shots from 1/128 s to 2 s of a church
interior with a bright skylight and stained-glass windows.

**Concepts:** camera response and gamma, response-curve recovery, radiance estimation, weighted
averaging, dynamic range, tone mapping, image alignment, ghost detection, exposure fusion.

---

## 12 · AR Museum & Campus Exhibit Guide

**Problem.** Point a camera at a printed marker beside an exhibit and show an information card
that stays fixed to the marker in 3D.

**How it works**
1. **Camera calibration.** Chessboard corners from several photos are used to estimate the
   camera's intrinsic matrix (focal length, principal point) and lens distortion with
   `calibrateCamera`. Previously saved intrinsics can also be loaded from a YAML file.
2. **Marker detection.** ArUco markers are square binary patterns with unique IDs. OpenCV's
   `ArucoDetector` finds each marker's 4 corners and its ID.
3. **Pose estimation.** `solvePnP` with the IPPE-square method computes the marker's rotation and
   translation relative to the camera, using the known marker size and the calibration.
4. **3D overlay.** The info card is defined as a rectangle in the marker's own 3D coordinates,
   beside the marker and slightly in front of the wall. It is projected into the image with
   `projectPoints` and blended in, so it follows the marker's perspective as the camera moves.
5. **Multiple exhibits.** Each marker ID maps to its own card content. Markers without content are
   shown with their 3D axes only.
6. **Quality check.** After pose estimation, the marker's corners are re-projected into the image
   and compared with the detected corners (reprojection error).

**Data:** 13 chessboard calibration photos from OpenCV, and a video of an ArUco marker board
filmed with a separately calibrated camera.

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

**Data:** your own elevated crowd photo or video, with the ground scale in pixels per metre.

**Concepts:** texture/edge density, morphological black-hat transform, connected components,
k-means splitting, kernel density estimation, grid aggregation, temporal trend estimation.
