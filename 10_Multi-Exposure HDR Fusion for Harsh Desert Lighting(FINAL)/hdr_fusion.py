"""
Project 10 - Multi-Exposure HDR Fusion for Harsh Desert Lighting
===============================================================
Merges a 3-5 shot exposure bracket into a high-dynamic-range radiance map and
tone-maps it back to a displayable 8-bit image that keeps detail in both the
blinding sun and the deep shadow.

Pipeline
    exposure bracket -> MTB alignment (guarded) -> linearise (undo the sRGB gamma, or a camera response
    curve recovered with Debevec & Malik's method) -> hat-weighted merge
    of (linear value / exposure time) -> radiance map (.hdr)
    -> Reinhard global tone mapping -> 8-bit sRGB
    (Mertens exposure fusion is produced as a reference comparison.)
Stretch goal (implemented)
    Simple ghost removal: adjacent exposures are compared after exposure
    compensation; regions that disagree (motion) are filled from the single
    best-exposed frame instead of being averaged into a transparent trail.

Usage
    python hdr_fusion.py                 # demo: downloads Debevec's Memorial Church bracket
    python hdr_fusion.py --input bracket_folder/ --times 1/1000,1/250,1/60
    (or put exposure times in bracket_folder/exposures.csv: file,seconds)
"""
import argparse
import csv
from fractions import Fraction
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
IN_DIR, OUT_DIR = HERE / "input", HERE / "output"
IMG_EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
GHOST_THRESH = 0.7    # |log difference| (about 2x) above which a pixel counts as moved


def srgb_to_linear(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)


# ----------------------------------------------------------------------------
# Demo data: Debevec & Malik's Memorial Church bracket (SIGGRAPH 97), as
# shipped in OpenCV's test data (opencv/opencv_extra). Downloaded at run time,
# not committed. NOTE: OpenCV's list.txt stores 1/t, not t.
# ----------------------------------------------------------------------------
RAW = "https://raw.githubusercontent.com/opencv/opencv_extra/4.x/testdata/cv/hdr/exposures"
DEMO_SHOTS = ["memorial04.png", "memorial06.png", "memorial08.png", "memorial10.png", "memorial12.png"]


def fetch_demo_inputs():
    import urllib.request
    IN_DIR.mkdir(parents=True, exist_ok=True)
    inv = {}
    for line in urllib.request.urlopen(f"{RAW}/list.txt").read().decode().split("\n"):
        parts = line.split()
        if len(parts) == 2:
            inv[parts[0]] = float(parts[1])
    rows = []
    for name in DEMO_SHOTS:
        if not (IN_DIR / name).exists():
            print(f"[demo] downloading {name}")
            urllib.request.urlretrieve(f"{RAW}/{name}", IN_DIR / name)
        t = 1.0 / inv[name]
        rows.append([name, f"{t:.8f}", str(Fraction(t).limit_denominator(10000))])
    with open(IN_DIR / "exposures.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["file", "seconds", "fraction"]); w.writerows(rows)


# ----------------------------------------------------------------------------
# HDR merge
# ----------------------------------------------------------------------------
def hat(z):
    """Triangle weight on [0,1] pixel values, small floor avoids divide-by-zero."""
    return np.clip(1 - np.abs(2 * z - 1), 0, 1) ** 1.0


def calibrate_response(imgs, times):
    """Debevec & Malik camera response: pixel value -> relative linear exposure,
    as a (256, 3) lookup table normalised so that pixel 255 maps to about 1."""
    resp = cv2.createCalibrateDebevec().process(imgs, np.float32(times)).reshape(256, 3)
    return (resp / resp[250:].mean(0)).astype(np.float32)


def linearise(img, response):
    if response is None:                                # assume a standard sRGB camera
        return srgb_to_linear(img.astype(np.float32) / 255)
    return np.stack([response[img[..., c], c] for c in range(3)], -1)


def merge(imgs, times, deghost=False, response=None):
    zs = [im.astype(np.float32) / 255 for im in imgs]
    lins = [linearise(im, response) for im in imgs]
    # hat weight x sqrt(exposure time): longer exposures have better SNR in linear space
    tmax = max(times)
    # one weight per pixel (from its darkest/brightest channel) keeps the colour balance
    # consistent: per-channel weights would mix channels from different exposures
    ws = [(np.minimum(hat(z.max(2)), hat(z.min(2))) * (t / tmax) ** 0.5)[..., None] for z, t in zip(zs, times)]
    num = sum(w * l / t for w, l, t in zip(ws, lins, times))
    den = sum(ws)
    E = num / np.maximum(den, 1e-6)
    # pixels with zero weight everywhere: saturated -> shortest exposure, black -> longest
    s, l = int(np.argmin(times)), int(np.argmax(times))
    none = (den < 1e-6)[..., 0] if den.ndim == 3 else den < 1e-6
    none = np.repeat(none[..., None], 3, 2)
    bright = zs[s] > 0.5
    E = np.where(none & bright, lins[s] / times[s], E)
    E = np.where(none & ~bright, lins[l] / times[l], E)

    ghost = np.zeros(imgs[0].shape[:2], bool)
    if deghost:
        # 1) motion test between adjacent exposures, after exposure compensation,
        #    only where both pixels are well exposed (noise-free comparison)
        sm = lambda a: cv2.GaussianBlur(a, (0, 0), 2)
        lum_hat = [hat(cv2.cvtColor(z, cv2.COLOR_BGR2GRAY)) for z in zs]
        all_hat = [hat(z).min(2) for z in zs]             # every channel well exposed
        for j in range(len(imgs) - 1):
            Ea, Eb = sm(lins[j]) / times[j], sm(lins[j + 1]) / times[j + 1]
            d = np.abs(np.log(Ea + 1e-6) - np.log(Eb + 1e-6)).mean(2)
            valid = (all_hat[j] > 0.3) & (all_hat[j + 1] > 0.3)
            ghost |= valid & (d > GHOST_THRESH)
        g = cv2.morphologyEx(ghost.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        g = cv2.dilate(g, np.ones((15, 15), np.uint8))
        # 2) every ghost region is filled from ONE exposure (the best exposed there),
        #    so a moving object appears once instead of as a semi-transparent trail
        n, lab = cv2.connectedComponents(g)
        for k in range(1, n):
            m = lab == k
            best = int(np.argmax([lh[m].mean() for lh in lum_hat]))
            E[m] = lins[best][m] / times[best]
        ghost = g > 0
    return E.astype(np.float32), ghost


def tonemap_reinhard(E, key=0.18, white_pct=99.5):
    lum = 0.0722 * E[..., 0] + 0.7152 * E[..., 1] + 0.2126 * E[..., 2]          # BGR
    log_avg = np.exp(np.mean(np.log(lum + 1e-6)))
    Ls = key * lum / log_avg
    Lw = np.percentile(Ls, white_pct)
    Ld = Ls * (1 + Ls / Lw ** 2) / (1 + Ls)
    black = np.percentile(Ld, 0.5)                    # black point restores contrast
    Ld = np.clip((Ld - black) / (1 - black), 0, 1)
    out = E * (Ld / np.maximum(lum, 1e-9))[..., None]
    return (linear_to_srgb(out) * 255).astype(np.uint8)


def load_bracket(src, times_arg):
    files = sorted(p for p in src.iterdir() if p.suffix.lower() in IMG_EXT)
    if times_arg:
        times = [float(Fraction(t)) for t in times_arg.split(",")]
    elif (src / "exposures.csv").exists():
        m = {r[0]: float(r[1]) for r in list(csv.reader(open(src / "exposures.csv")))[1:]}
        files = [f for f in files if f.name in m]
        times = [m[f.name] for f in files]
    else:
        raise SystemExit("give --times or exposures.csv with the exposure times")
    order = np.argsort(times)
    files, times = [files[i] for i in order], [times[i] for i in order]
    imgs = [cv2.imread(str(f)) for f in files]
    return files, imgs, times


def align_bracket(imgs, max_frac=0.02):
    """Correct small hand-held shifts with median-threshold bitmaps (MTB), relative to the
    middle exposure. Histograms are equalised first, and shifts larger than max_frac of the
    image size are rejected: MTB is unreliable on nearly black frames."""
    mtb = cv2.createAlignMTB()
    ref = len(imgs) // 2
    g = [cv2.equalizeHist(cv2.cvtColor(i, cv2.COLOR_BGR2GRAY)) for i in imgs]
    limit = max_frac * min(imgs[0].shape[:2])
    out, notes = [], []
    for k, im in enumerate(imgs):
        dx, dy = mtb.calculateShift(g[k], g[ref]) if k != ref else (0, 0)
        if max(abs(dx), abs(dy)) > limit:
            notes.append(f"shot {k}: MTB shift ({dx},{dy}) rejected (> {limit:.0f} px)")
            dx = dy = 0
        elif dx or dy:
            notes.append(f"shot {k}: shifted by ({dx},{dy}) px")
        out.append(mtb.shiftMat(im, (int(dx), int(dy))) if (dx or dy) else im)
    return out, notes


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--input", type=Path, default=None)
    ap.add_argument("--times", type=str, default=None, help="comma-separated seconds, e.g. 1/1000,1/250,1/60")
    ap.add_argument("--output", type=Path, default=OUT_DIR)
    ap.add_argument("--no-align", action="store_true", help="skip MTB alignment (tripod shots)")
    ap.add_argument("--response", choices=["srgb", "calibrated"], default="srgb",
                    help="assume an sRGB camera curve, or recover it from the bracket with Debevec's "
                         "method (needs many shots about 1 stop apart)")
    args = ap.parse_args()
    src = args.input
    if src is None:
        IN_DIR.mkdir(parents=True, exist_ok=True)
        if not any(p.suffix.lower() in IMG_EXT for p in IN_DIR.iterdir()):
            fetch_demo_inputs()
        src = IN_DIR
    files, imgs, times = load_bracket(src, args.times)
    if not args.no_align:
        imgs, notes = align_bracket(imgs)
        for n_ in notes:
            print("align:", n_)
    args.output.mkdir(parents=True, exist_ok=True)
    print("bracket:", ", ".join(f"{f.name} ({Fraction(t).limit_denominator(10000)} s)" for f, t in zip(files, times)))

    response = None
    if args.response == "calibrated":
        response = calibrate_response(imgs, times)
        fig, ax = plt.subplots(figsize=(5, 4))
        for c, col in enumerate("bgr"):
            ax.semilogy(np.arange(256), response[:, c], col, label=f"{'BGR'[c]} channel")
        ax.semilogy(np.arange(256), srgb_to_linear(np.arange(256) / 255.0), "k--", label="sRGB assumption")
        ax.set_xlabel("pixel value"); ax.set_ylabel("relative exposure"); ax.legend(); ax.grid(alpha=0.3)
        ax.set_title("Recovered camera response (Debevec)")
        fig.tight_layout(); fig.savefig(args.output / "camera_response_curve.png", dpi=120)
    E, _ = merge(imgs, times, deghost=False, response=response)
    Eg, ghost = merge(imgs, times, deghost=True, response=response)
    cv2.imwrite(str(args.output / "radiance_map.hdr"), Eg)
    tm = tonemap_reinhard(E)
    tmg = tonemap_reinhard(Eg)
    cv2.imwrite(str(args.output / "hdr_reinhard_no_deghost.jpg"), tm)
    cv2.imwrite(str(args.output / "hdr_reinhard_deghosted.jpg"), tmg)
    cv2.imwrite(str(args.output / "ghost_mask.png"), ghost.astype(np.uint8) * 255)
    mertens = cv2.createMergeMertens().process(imgs)
    cv2.imwrite(str(args.output / "mertens_fusion_reference.jpg"), np.clip(mertens * 255, 0, 255).astype(np.uint8))

    # false-colour log radiance
    lum = 0.0722 * Eg[..., 0] + 0.7152 * Eg[..., 1] + 0.2126 * Eg[..., 2]
    fig, ax = plt.subplots(figsize=(9, 6))
    im = ax.imshow(np.log10(lum + 1e-3), cmap="inferno")
    fig.colorbar(im, ax=ax, label="log10 relative radiance")
    ax.set_title(f"Radiance map - dynamic range {np.percentile(lum, 99.9) / max(np.percentile(lum, 0.5), 1e-6):,.0f}:1")
    ax.axis("off"); fig.tight_layout(); fig.savefig(args.output / "radiance_false_colour.png", dpi=110)

    # comparison sheet: bracket row + results row
    h = 220
    rs = lambda im: cv2.resize(im, (int(im.shape[1] * h / im.shape[0]), h))
    top = np.hstack([rs(i) for i in imgs])
    labs = ["HDR, no deghost", "HDR + deghost", "Mertens"]
    bot = [rs(tm), rs(tmg), rs(np.clip(mertens * 255, 0, 255).astype(np.uint8))]
    for b, t in zip(bot, labs):
        cv2.rectangle(b, (0, 0), (b.shape[1], 30), (0, 0, 0), -1)
        cv2.putText(b, t, (6, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    for k, t in enumerate(times):
        x = k * top.shape[1] // len(imgs)
        cv2.putText(top, f"{Fraction(t).limit_denominator(10000)} s", (x + 6, 24), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 0, 255), 2)
    bot = np.hstack(bot)
    wmax = max(top.shape[1], bot.shape[1])
    pad = lambda a: cv2.copyMakeBorder(a, 0, 0, 0, wmax - a.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255))
    cv2.imwrite(str(args.output / "comparison_sheet.jpg"), np.vstack([pad(top), pad(bot)]))

    # detail check: how many pixels are clipped / crushed in each version
    def clip_stats(im):
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        return (g >= 250).mean() * 100, (g <= 5).mean() * 100
    lines = ["image, % pixels blown (>=250), % pixels crushed (<=5)"]
    for f, im in zip(files, imgs):
        lines.append(f"{f.name}, {clip_stats(im)[0]:.1f}, {clip_stats(im)[1]:.1f}")
    lines.append(f"hdr_reinhard_deghosted, {clip_stats(tmg)[0]:.1f}, {clip_stats(tmg)[1]:.1f}")
    lines.append(f"ghost (motion) region re-filled from one exposure: {ghost.mean() * 100:.2f}% of the frame")
    (args.output / "report.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
