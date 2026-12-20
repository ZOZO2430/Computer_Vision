"""
Project 5 - Automated Bubble-Sheet Exam Grader
=============================================
Grades photographed multiple-choice bubble sheets of ANY common layout: no
printed template or corner markers are needed. A photo may hold one sheet, a
close-up of part of a sheet, or a collage of several sheets.

Pipeline
    grayscale -> adaptive threshold -> contours -> keep circular contours of the
    dominant bubble size (filled and empty bubbles alike)
    -> group bubbles into question rows (horizontal neighbours)
    -> group rows into column blocks (aligned rows stacked vertically)
    -> group blocks into sheets (pairs of blocks side by side)
    -> option letters from the block's column positions (A, B, C, D, ...)
    -> fill score per bubble = share of its inner disc darker than 60 % of paper brightness
    -> per-photo automatic threshold (Otsu) between empty and filled bubbles
    -> answer per question; MULTIPLE / FAINT / BLANK / CUT-OFF are flagged
    -> score against the answer key + item analysis (facility, discrimination)
Stretch goal (implemented)
    Ambiguous questions go to manual_review.csv instead of being guessed.

Usage
    python bubble_sheet_grader.py                       # every image in input/
    python bubble_sheet_grader.py --input photos/ --key answer_key.csv
    python bubble_sheet_grader.py --options 5 --right-start 26

Answer key: input/answer_key.csv with columns question,answer (e.g. 21,B).
Without a key, a PROVISIONAL key is built from the most common answer to each
question within each batch of sheets, and the report says so. Replace it with
the real key for real grading.

Question numbering: in each sheet the left block is numbered from 1 and the
right block from --right-start (default 21), matching the demo sheets.
"""
import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
IN_DIR, OUT_DIR = HERE / "input", HERE / "output"
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
FAINT_MARGIN = 0.20      # a mark this much darker than an empty bubble of the same letter is "faint"


# ----------------------------------------------------------------------------
# 1. Bubble detection
# ----------------------------------------------------------------------------
def find_bubbles(gray):
    """Circular contours of the dominant size -> array of (x, y, r)."""
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    th = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 8)
    cnts, hier = cv2.findContours(th, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    cands = []
    for i, c in enumerate(cnts):
        if hier[0][i][3] != -1:          # outer boundary of each component only
            continue
        a = cv2.contourArea(c)
        if a < 30:
            continue
        per = cv2.arcLength(c, True)
        circ = 4 * np.pi * a / (per * per + 1e-9)
        x, y, w, h = cv2.boundingRect(c)
        if circ > 0.75 and 0.8 < w / h < 1.25:
            cands.append((x + w / 2, y + h / 2, (w + h) / 4))
    if not cands:
        return np.zeros((0, 3))
    B = np.array(cands)
    # dominant bubble size: the most common radius (histogram mode), +-30 %
    hist, edges = np.histogram(B[:, 2], bins=40)
    k = np.argmax(hist)
    r0 = (edges[k] + edges[k + 1]) / 2
    r0 = np.median(B[np.abs(B[:, 2] - r0) < 0.3 * r0, 2])
    return B[np.abs(B[:, 2] - r0) < 0.3 * r0]


def components(n, linked):
    """Union-find over index pairs -> list of index groups."""
    parent = list(range(n))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i
    for i, j in linked:
        parent[find(i)] = find(j)
    groups = defaultdict(list)
    for i in range(n):
        groups[find(i)].append(i)
    return list(groups.values())


# ----------------------------------------------------------------------------
# 2. Layout: rows -> blocks -> sheets
# ----------------------------------------------------------------------------
def build_layout(B, img_w):
    r = np.median(B[:, 2])
    n = len(B)
    # question rows: same height, horizontal neighbours closer than ~2.6 bubble diameters
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)
             if abs(B[i, 1] - B[j, 1]) < 0.6 * r and abs(B[i, 0] - B[j, 0]) < 5.2 * r]
    rows = [sorted(g, key=lambda i: B[i, 0]) for g in components(n, pairs)]
    rows = [g for g in rows if len(g) >= 2]
    # blocks: rows whose left ends line up, stacked vertically
    info = [(B[g, 0].min(), B[g, 0].max(), B[g, 1].mean()) for g in rows]
    m = len(rows)
    dys = sorted(abs(info[i][2] - info[j][2]) for i in range(m) for j in range(i + 1, m)
                 if abs(info[i][0] - info[j][0]) < 1.2 * r) or [4 * r]
    pitch = np.median([d for d in dys if d > r][:max(1, m)]) if any(d > r for d in dys) else 4 * r
    link = [(i, j) for i in range(m) for j in range(i + 1, m)
            if abs(info[i][0] - info[j][0]) < 1.5 * r and abs(info[i][2] - info[j][2]) < 1.8 * pitch]
    blocks = []
    for g in components(m, link):
        g = sorted(g, key=lambda k: info[k][2])
        blocks.append([rows[k] for k in g])
    blocks = [b for b in blocks if len(b) >= 2]
    # sheets: blocks in the same horizontal band, paired left/right in x order
    binfo = [(min(B[q, 0].min() for q in b), max(B[q, 0].max() for q in b),
              min(B[q, 1].min() for q in b), max(B[q, 1].max() for q in b)) for b in blocks]
    overlap = [(i, j) for i in range(len(blocks)) for j in range(i + 1, len(blocks))
               if min(binfo[i][3], binfo[j][3]) - max(binfo[i][2], binfo[j][2]) > 0]
    bands = sorted(components(len(blocks), overlap), key=lambda g: min(binfo[k][2] for k in g))
    sheets = []
    for band in bands:
        band = sorted(band, key=lambda k: binfo[k][0])
        widths = [binfo[k][1] - binfo[k][0] for k in band]
        k = 0
        while k < len(band):
            # pair with the next block if it is closer than the gap to the block after
            if k + 1 < len(band):
                gap = binfo[band[k + 1]][0] - binfo[band[k]][1]
                nxt = (binfo[band[k + 2]][0] - binfo[band[k + 1]][1]) if k + 2 < len(band) else np.inf
                if len(band) % 2 == 0 or gap < nxt:
                    sheets.append([blocks[band[k]], blocks[band[k + 1]]]); k += 2; continue
            sheets.append([blocks[band[k]]]); k += 1
    return sheets, r


def block_columns(B, block, n_opts, r):
    """Column centres (option positions) of a block from all its bubbles."""
    xs = np.sort(np.concatenate([B[q, 0] for q in block]))
    cols, cur = [], [xs[0]]
    for x in xs[1:]:
        if x - cur[-1] > r:
            cols.append(np.mean(cur)); cur = [x]
        else:
            cur.append(x)
    cols.append(np.mean(cur))
    return np.array(cols[:n_opts])


# ----------------------------------------------------------------------------
# 3. Fill scores and decisions
# ----------------------------------------------------------------------------
def fill_score(gray, x, y, r, paper):
    """Share of the bubble's inner disc that is clearly darker than the paper.
    Printed letters inside empty bubbles are thin strokes (10-50 % of the disc);
    a pencilled bubble covers most of it (80-100 %)."""
    rr = max(2, int(r * 0.6))
    x, y = int(round(x)), int(round(y))
    patch = gray[max(0, y - rr):y + rr + 1, max(0, x - rr):x + rr + 1].astype(np.float32)
    yy, xx = np.mgrid[:patch.shape[0], :patch.shape[1]]
    cy, cx = min(rr, y), min(rr, x)
    disc = (yy - cy) ** 2 + (xx - cx) ** 2 <= rr * rr
    return float((patch[disc] < 0.6 * paper).mean())


def otsu_threshold(scores):
    v = (np.clip(np.asarray(scores), 0, 1) * 255).astype(np.uint8).reshape(-1, 1)
    t, _ = cv2.threshold(v, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return max(0.5, t / 255)            # a bubble must be at least half covered to count as filled


def read_image(path, n_opts, right_start):
    img = cv2.imread(str(path))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    paper = float(np.percentile(gray, 90))
    B = find_bubbles(gray)
    if len(B) < 4:
        return None
    sheets, r = build_layout(B, img.shape[1])
    # every bubble's score, then one threshold for the whole photo
    all_scores = [fill_score(gray, x, y, rr, paper) for x, y, rr in B]
    t = otsu_threshold(all_scores)
    score_of = {i: s for i, s in enumerate(all_scores)}
    out, opt_of = [], {}
    for si, sheet in enumerate(sheets):
        qrows = []
        for bi, block in enumerate(sheet):
            cols = block_columns(B, block, n_opts, r)
            start = 1 if bi == 0 else right_start
            block_right = max(B[q, 0].max() for q in block)
            for qi, row in enumerate(block):
                opts = {}
                for i in row:
                    o = int(np.argmin(np.abs(cols - B[i, 0])))
                    if abs(cols[o] - B[i, 0]) < 1.0 * r:
                        opts[o] = i
                        opt_of[i] = o
                cut = len(cols) < n_opts and (img.shape[1] - block_right) < 3 * r
                qrows.append(dict(q=start + qi, opts=opts, cut=cut, ncols=len(cols)))
        out.append(qrows)
    # empty-bubble baseline per option letter: printed letters differ in ink (B, D > A, C)
    base = {}
    for o in set(opt_of.values()):
        v = [score_of[i] for i, oo in opt_of.items() if oo == o and score_of[i] < t]
        base[o] = float(np.median(v)) if v else 0.0
    for qrows in out:
        # decisions
        for qr in qrows:
            sc = {o: score_of[i] for o, i in qr["opts"].items()}
            filled = [o for o, s in sc.items() if s >= t]
            # faint = clearly darker than an empty bubble of that letter, but below the threshold
            faint = [o for o, s in sc.items() if s < t and s >= max(base.get(o, 0) + FAINT_MARGIN, t - 0.35)]
            L = lambda os_: "".join(chr(65 + o) for o in sorted(os_))
            if len(filled) == 1 and not faint:
                ans, flag = L(filled), ""
            elif len(filled) > 1:
                ans, flag = L(filled), "MULTIPLE"
            elif faint:
                ans, flag = L(filled + faint), "FAINT"
            elif qr["cut"]:
                ans, flag = "-", "CUT-OFF"       # the unseen option(s) may hold the mark
            else:
                ans, flag = "-", "BLANK"
            qr.update(ans=ans, flag=flag, scores=sc)
    return dict(img=img, B=B, sheets=out, threshold=t, r=r, paper=paper)


def annotate(res, key, label_of_sheet):
    img = res["img"].copy()
    B, r = res["B"], res["r"]
    th = max(1, int(r / 8))
    for si, qrows in enumerate(res["sheets"]):
        for qr in qrows:
            k = key.get(qr["q"])
            for o, i in qr["opts"].items():
                x, y = int(B[i, 0]), int(B[i, 1])
                letter = chr(65 + o)
                if k and letter == k:
                    cv2.circle(img, (x, y), int(r * 1.25), (0, 170, 0), th)        # key: green ring
                if letter in qr["ans"]:
                    if qr["flag"]:
                        col = (0, 140, 255)                                         # flagged: orange
                    elif k and qr["ans"] == k:
                        col = (0, 200, 0)
                    else:
                        col = (0, 0, 255)
                    cv2.circle(img, (x, y), int(r * 0.95), col, th + 1)
            if qr["opts"]:
                xs = [B[i, 0] for i in qr["opts"].values()]
                y = int(np.mean([B[i, 1] for i in qr["opts"].values()]))
                tag = qr["flag"] or ("OK" if k and qr["ans"] == k else ("X" if k else qr["ans"]))
                col = (0, 140, 255) if qr["flag"] else ((0, 150, 0) if tag == "OK" else (0, 0, 220))
                cv2.putText(img, tag, (int(max(xs) + 1.4 * r), y + int(r / 3)), cv2.FONT_HERSHEY_SIMPLEX,
                            max(0.3, r / 45), col, th)
        # sheet label near its first bubble
        first = [i for qr in qrows for i in qr["opts"].values()]
        if first:
            x0, y0 = B[first, 0].min(), B[first, 1].min()
            cv2.putText(img, label_of_sheet[si], (int(x0), int(max(12, y0 - 1.6 * r))), cv2.FONT_HERSHEY_SIMPLEX,
                        max(0.35, r / 40), (200, 0, 200), th)
    return img


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--input", type=Path, default=IN_DIR)
    ap.add_argument("--key", type=Path, default=None)
    ap.add_argument("--output", type=Path, default=OUT_DIR)
    ap.add_argument("--options", type=int, default=4, help="options per question (default 4: A-D)")
    ap.add_argument("--right-start", type=int, default=21, help="number of the first question in the right block")
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    src = args.input
    files = sorted(p for p in src.iterdir() if p.suffix.lower() in IMG_EXT) if src.is_dir() else [src]

    reads = []        # (file, sheet label, batch, qrows)
    vis = {}
    for f in files:
        res = read_image(f, args.options, args.right_start)
        if res is None or not res["sheets"]:
            print(f"{f.name}: no bubble grid found"); continue
        multi = len(res["sheets"]) > 1
        labels = [f"{f.stem}#{k + 1}" if multi else f.stem for k in range(len(res["sheets"]))]
        batch = f.stem if multi else "single-sheet photos"
        for lab, qrows in zip(labels, res["sheets"]):
            reads.append((f, lab, batch, qrows))
        vis[f] = (res, labels)
        nq = sum(len(q) for q in res["sheets"])
        print(f"{f.name}: {len(res['B'])} bubbles, {len(res['sheets'])} sheet(s), {nq} questions, "
              f"fill threshold {res['threshold']:.2f}")

    # answer key: file, else provisional consensus per batch
    key_path = args.key or (src if src.is_dir() else src.parent) / "answer_key.csv"
    keys, key_note = {}, ""
    if key_path.exists():
        k = {int(row[0]): row[1].strip().upper() for row in list(csv.reader(open(key_path)))[1:] if row}
        keys = defaultdict(lambda: k)
        key_note = f"answer key: {key_path.name}"
    else:
        by_batch = defaultdict(lambda: defaultdict(Counter))
        for f, lab, batch, qrows in reads:
            for qr in qrows:
                if not qr["flag"]:
                    by_batch[batch][qr["q"]][qr["ans"]] += 1
        keys = {b: {q: c.most_common(1)[0][0] for q, c in qs.items()} for b, qs in by_batch.items()}
        key_note = ("answer key: NONE supplied - PROVISIONAL key = most common answer per question in each "
                    "batch (scores below are agreement with the group, not real marks). Add "
                    "input/answer_key.csv for real grading.")
        with open(args.output / "provisional_answer_key.csv", "w", newline="") as fh:
            w = csv.writer(fh); w.writerow(["batch", "question", "answer", "votes", "sheets_answering"])
            for b, qs in sorted(keys.items()):
                for q in sorted(qs):
                    c = by_batch[b][q]
                    w.writerow([b, q, qs[q], c[qs[q]], sum(c.values())])

    # grade
    rows_out, review = [], []
    batch_correct = defaultdict(list)
    for f, lab, batch, qrows in reads:
        key = keys.get(batch, {}) if not isinstance(keys, defaultdict) else keys[batch]
        correct = {qr["q"]: int(not qr["flag"] and key.get(qr["q"]) == qr["ans"]) for qr in qrows if qr["q"] in key}
        score = sum(correct.values())
        rows_out.append([f.name, lab, batch, score, len(correct),
                         sum(1 for qr in qrows if qr["flag"] in ("MULTIPLE", "FAINT")),
                         " ".join(f"{qr['q']}:{qr['ans']}" for qr in sorted(qrows, key=lambda d: d["q"]))])
        for qr in qrows:
            if qr["flag"] in ("MULTIPLE", "FAINT", "CUT-OFF"):
                review.append([f.name, lab, qr["q"], qr["flag"], qr["ans"]])
        batch_correct[batch].append(correct)
    for f, (res, labels) in vis.items():
        batch = f.stem if len(labels) > 1 else "single-sheet photos"
        key = keys[batch] if isinstance(keys, defaultdict) else keys.get(batch, {})
        cv2.imwrite(str(args.output / f"{f.stem}_graded.jpg"), annotate(res, key, labels))

    with open(args.output / "scores.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["image", "sheet", "batch", "score", "questions_scored", "flagged", "answers_read"])
        w.writerows(rows_out)
    with open(args.output / "manual_review.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["image", "sheet", "question", "reason", "detected_marks"]); w.writerows(review)

    # item analysis per batch (facility, discrimination = upper 27 % - lower 27 %)
    ia_rows = []
    fig_n = len(batch_correct)
    fig, axes = plt.subplots(fig_n, 1, figsize=(10, 2.6 * fig_n), squeeze=False)
    for ax, (batch, lst) in zip(axes[:, 0], sorted(batch_correct.items())):
        qs = sorted(set(q for d in lst for q in d))
        C = np.array([[d.get(q, 0) for q in qs] for d in lst])
        tot = C.sum(1)
        order = np.argsort(tot)
        k = max(1, int(round(0.27 * len(lst))))
        fac = C.mean(0)
        dis = C[order[-k:]].mean(0) - C[order[:k]].mean(0) if len(lst) >= 4 else np.full(len(qs), np.nan)
        for q, a, d in zip(qs, fac, dis):
            ia_rows.append([batch, q, f"{a:.2f}", "" if np.isnan(d) else f"{d:.2f}"])
        ax.bar([str(q) for q in qs], fac, color="#3b7dd8")
        ax.set_ylim(0, 1.05); ax.set_ylabel("facility"); ax.set_title(f"{batch} ({len(lst)} sheets)", fontsize=10)
        ax.tick_params(axis="x", labelsize=7)
    fig.tight_layout(); fig.savefig(args.output / "item_analysis.png", dpi=110)
    with open(args.output / "item_analysis.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["batch", "question", "facility", "discrimination"]); w.writerows(ia_rows)

    flags = Counter(r[3] for r in review)
    rep = [key_note,
           f"photos: {len(vis)}, sheets read: {len(reads)}, questions read: "
           f"{sum(len(q) for _, _, _, q in reads)}",
           "flags: " + (", ".join(f"{k} {v}" for k, v in flags.items()) or "none")]
    for batch, lst in sorted(batch_correct.items()):
        sc = [sum(d.values()) for d in lst]
        n = [len(d) for d in lst]
        rep.append(f"batch '{batch}': {len(lst)} sheets, mean {np.mean(sc):.1f}/{np.mean(n):.0f}")
    (args.output / "report.txt").write_text("\n".join(rep) + "\n")
    print("\n".join(rep))


if __name__ == "__main__":
    main()
