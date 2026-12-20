# 05 · Automated Bubble-Sheet Exam Grader

Reads and grades photographed multiple-choice bubble sheets of any common layout. It needs no printed template or corner markers. A photo can show one sheet, part of a sheet, or a collage of several sheets.

![collage](output/bubble_sheet_07_composite_graded.jpg)

## Pipeline
1. **Bubbles:** adaptive threshold → contours → circular contours (circularity > 0.75) of the dominant size, filled and empty alike.
2. **Layout, built bottom-up from the bubbles:**
   - *question rows:* bubbles at the same height with neighbours less than about 2.6 diameters apart.
   - *column blocks:* rows whose left ends line up, stacked vertically.
   - *sheets:* pairs of blocks side by side in the same horizontal band, so a collage of 10 sheets splits into 10 sheets.
   - *option letters:* the block's column positions give A, B, C, D. A row with bubbles cut off at the photo's edge is still aligned to the right columns.
3. **Fill score:** the share of each bubble's inner disc that is darker than 60 % of the paper brightness. Printed letters are thin strokes (10–50 % of the disc); a pencilled bubble covers 80–100 %.
4. **Automatic threshold:** Otsu's method over all bubbles in the photo separates empty from filled.
5. **Decision per question:** one filled bubble is the answer. The other cases are flagged:
   - **MULTIPLE:** two or more bubbles are filled.
   - **FAINT:** a mark is clearly darker than an empty bubble of the same letter (B and D carry more printed ink than A and C) but below the threshold.
   - **CUT-OFF:** nothing is marked and an option lies beyond the photo's edge.
   - **BLANK:** nothing is marked at all.
6. **Manual review (stretch goal):** every flagged question goes to `manual_review.csv`; none is silently guessed.
7. **Grading and item analysis:** each sheet is scored against the key, with the facility (share correct) and discrimination index (top 27 % minus bottom 27 %) for every question.

## Answer key
Put the key in `input/answer_key.csv` (`question,answer`, e.g. `21,B`). **No key was supplied for these sheets.** The script therefore builds a provisional key from the most common answer to each question in each batch (each collage, plus one batch for the single-sheet photos) and saves it to `provisional_answer_key.csv`. The scores in this demo measure agreement with the group, not real marks.

Question numbers: in each sheet the left block is numbered from 1 and the right block from 21 (`--right-start`). In the close-up photos, the left block's printed numbers are cut off or are 11–20, so their numbers are positions, not the printed labels.

## Run
```bash
python bubble_sheet_grader.py                          # every photo in input/
python bubble_sheet_grader.py --key my_key.csv
python bubble_sheet_grader.py --options 5 --right-start 26
```

## Input
The 10 images in `input/`:
- **7 close-up photos of a real answer sheet**, 4 options per question (`bubble_sheet_01`–`06`, `Bubblesheet10`). The right-hand column is cut off at the D option.
- **3 collages** of 9–10 sheets each (`bubble_sheet_07`–`09_composite`).

## Result
| Item | Value |
|------|-------|
| Bubbles detected | 63–67 per close-up, 760 / 684 / 828 per collage |
| Sheets read | 35 (7 photos + 10 + 9 + 9 collage panels) |
| Questions read | 695 |
| Flagged MULTIPLE | 5 |
| Flagged FAINT | 1 |
| Flagged CUT-OFF | 15 |

All 15 CUT-OFF flags are rows whose mark is on the D bubble beyond the photo's edge; question 25 in sheet 02 shows the half-visible filled D. In the 01 close-up (447 px, the lowest resolution), question 7 reads B and D as filled. On inspection only D is filled, so it is a false MULTIPLE, but it goes to the review list instead of being scored. Spot checks of the collages match the marks, including the blank questions 4 and 26 on sheet 1.

## Outputs
`*_graded.jpg`:
- green ring = key
- green fill = correct mark
- red fill = wrong mark
- orange = flagged

The rest: `scores.csv` (answers read per sheet), `manual_review.csv`, `provisional_answer_key.csv`, `item_analysis.csv` / `.png`, `report.txt`.
