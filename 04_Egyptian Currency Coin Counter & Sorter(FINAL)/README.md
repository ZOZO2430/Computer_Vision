# 04 · Egyptian Currency Coin Counter & Sorter

Counts Egyptian coins in a photo, sorts them by denomination and gives the total value in EGP.

![result](output/coin_cv_annotated.jpg)

## Pipeline
1. **Reference object:** the script finds the largest plausible rectangle in the photo: a convex quadrilateral whose side ratio and corner angles match the reference. The default reference is a Trident 14-stick gum pack, 85.7 × 54.0 mm (3.375 × 2.125 in, as listed by Target). A morphological opening separates a coin that touches the pack, and the polygon fit tolerates the small bump the coin leaves.
2. **Rectification:** a homography maps the pack's 4 corners to an 85.7 × 54.0 mm rectangle at 6 px/mm, and the whole table is warped with it. This removes the camera tilt, so coins are measured in true millimetres (`*_top_down.jpg`).
3. **Circle detection:** the reference is hidden, the image is blurred, and `HoughCircles` searches with a radius range taken from the coin table.
4. **Size:** the diameter in mm is matched to the nearest denomination (1 pound 25 mm, 50 piastres 23 mm, 25 piastres 21 mm).
5. **Colour check (stretch goal):** the HSV saturation of the coin's centre is compared with its outer ring (gold, silver or bimetallic). The 1 pound is the only bimetallic coin, so that colour signature decides within twice the size tolerance.
6. **Total:** the values are summed. If a measured diameter differs from the nominal one, the script prints the implied scale error.

## Run
```bash
python coin_counter.py                         # every photo in input/
python coin_counter.py --input my_coins.jpg
python coin_counter.py --ref-size 85.6x54.0    # a different reference, e.g. a bank card
```

## Input
`input/coin_cv.jpeg`: one Egyptian 1-pound coin next to a Trident gum pack on a dark desk mat, photographed at a slight angle (1280 × 960).

## Result
| Coin | Measured diameter | Colour | Classified as |
|------|-------------------|--------|---------------|
| 1 | 23.0 mm | bimetallic (centre saturation 97, ring 31) | 1 pound, total 1.00 EGP |

The coin is classified correctly by its bimetallic colour. Its measured diameter, 23.0 mm, is 2.0 mm below the 1 pound's nominal 25 mm, so the scale is about 9 % off. There are two likely causes:
- The pack is larger than the 85.7 mm in the retail listing (about 93 mm would give 25 mm).
- `HoughCircles` places the edge slightly inside the coin's bevelled rim.

Measuring the pack with a ruler and passing `--ref-size` would settle it. A photo with several coins of different denominations would also test the size step, which this single coin can't.

## Outputs
`coin_cv_annotated.jpg` (detections drawn on the photo), `coin_cv_top_down.jpg` (rectified table), `coin_cv_coins.csv` (position in mm, diameter, colour values, denomination), `summary.csv`.
