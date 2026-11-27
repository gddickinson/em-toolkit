"""Crystalline lattices: pixel-size calibration from a known spacing, and Fourier peak filtering of 2-D crystals."""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from skimage.feature import peak_local_max

from .. import core_fft, synth_micro
from ..registry import Param, Tool, register
from ..results import Result
from ._common import log_spectrum, unpack

AREA = "Image basics"


def lattice_peaks(img, threshold=8.0, min_r=3, max_n=60):
    """Strong local maxima of the (tapered) power spectrum, as (x, y) offsets from the centre in FFT pixels, with
    sub-pixel parabolic refinement. `threshold` = peak / local median background."""
    a = np.asarray(img, float)
    n = min(a.shape)
    a = a[:n, :n]
    ps = np.fft.fftshift(np.abs(np.fft.fft2((a - a.mean()) * core_fft.taper(a.shape, 0.1))) ** 2)
    bg = ndi.median_filter(ps, 9) + 1e-12
    ratio = ps / bg
    c = n // 2
    yy, xx = np.indices(ps.shape)
    ratio[np.hypot(yy - c, xx - c) < min_r] = 0
    pk = peak_local_max(ratio, min_distance=2, threshold_abs=threshold, num_peaks=max_n, exclude_border=2)
    lp = np.log(ps + 1e-12)
    out = []
    for y, x in pk:
        def para(m1, c0, p1):
            d = m1 - 2 * c0 + p1
            return 0.0 if d == 0 else float(np.clip(0.5 * (m1 - p1) / d, -0.5, 0.5))
        dy = para(lp[y - 1, x], lp[y, x], lp[y + 1, x])
        dx = para(lp[y, x - 1], lp[y, x], lp[y, x + 1])
        out.append((x + dx - c, y + dy - c, ratio[y, x]))
    return np.array(out).reshape(-1, 3), ps, n


def calibrate(img, known_spacing, nominal_pixel, threshold=8.0):
    """Measure the pixel size from the lattice reflection whose spacing (at the nominal pixel size) is closest to
    `known_spacing` A, refined with its higher orders when they are visible. Returns dict."""
    pk, ps, n = lattice_peaks(img, threshold)
    if len(pk) == 0:
        raise ValueError("no lattice reflections found: lower the threshold or check the image")
    r = np.hypot(pk[:, 0], pk[:, 1])
    spacing_nom = n / r * nominal_pixel
    i = int(np.argmin(np.abs(spacing_nom - known_spacing)))
    g = pk[i, :2]
    # higher orders m*g: r_m / m estimates |g|
    ests, orders = [r[i]], [1]
    for m in (2, 3, 4):
        d = np.hypot(pk[:, 0] - m * g[0], pk[:, 1] - m * g[1])
        j = int(np.argmin(d))
        if d[j] < 1.5:
            ests.append(r[j])
            orders.append(m)
    # weight orders by m (position error is the same in px, relative error shrinks as 1/m)
    rg = float(np.sum(ests) / np.sum(orders)) if len(ests) > 1 else float(r[i])
    spacing_px = n / rg
    return {"pixel": known_spacing / spacing_px, "spacing_px": spacing_px, "peaks": pk, "chosen": i,
            "orders": orders, "ps": ps, "n": n, "nominal_spacing": spacing_nom}


def _cal_demo():
    return synth_micro.lattice_image(pixel=2.1, a=68.5, b=87.5, noise=2.0, seed=3)


def _cal_run(data, known_spacing, nominal_pixel, threshold):
    img, truth = unpack(data)
    c = calibrate(img, known_spacing, nominal_pixel, threshold)
    res = Result(title="Pixel-size calibration")
    res.metric("Measured pixel size", c["pixel"], "A/px", "Known lattice spacing / measured spacing in pixels.")
    res.metric("Lattice spacing in the image", c["spacing_px"], "px", "Real-space period of the chosen reflection.")
    res.metric("Magnification error vs nominal", 100 * (c["pixel"] / nominal_pixel - 1), "%",
               "How far the nominal (microscope-reported) pixel size is from the measured one.")
    if truth:
        res.metric("Error vs true pixel size", 100 * (c["pixel"] / truth["pixel"] - 1), "%",
                   f"The demo lattice was simulated at {truth['pixel']} A/px.")
    pk, n = c["peaks"], c["n"]
    ls = log_spectrum(c["ps"])
    h = n // 2
    win = max(64, int(np.abs(pk[:, :2]).max() * 1.3) + 8) if len(pk) else h
    win = min(win, h)
    crop = ls[h - win:h + win, h - win:h + win]
    others = [j for j in range(len(pk)) if j != c["chosen"]]
    ov = [{"x": pk[others, 0] + win, "y": pk[others, 1] + win, "color": "#4f9dff", "r": 3},
          {"x": [pk[c["chosen"], 0] + win], "y": [pk[c["chosen"], 1] + win], "color": "#ffd23f", "r": 6}]
    res.image("Lattice reflections", crop, "Central part of the power spectrum. Yellow: reflection matched to the "
              "known spacing; blue: other lattice spots.", cmap="magma", overlay=ov)
    res.image("Image", img, "Input lattice image.")
    rows = [(round(x, 2), round(y, 2), round(n / np.hypot(x, y), 2), round(n / np.hypot(x, y) * nominal_pixel, 2),
             round(s, 1)) for x, y, s in pk if np.hypot(x, y) > 0]
    res.table("Reflections", ["kx (px)", "ky (px)", "spacing (px)", "spacing at nominal pixel (A)", "peak/background"],
              rows)
    res.note(f"Orders used for the refined spacing: {c['orders']}. Calibrate at the same magnification, energy filter "
             "setting and camera mode used for data collection; a 1% pixel-size error caps the attainable resolution "
             "of a large map and distorts every measured distance by 1%.")
    return res


register(Tool(
    id="pixel_calibration", title="Pixel-size calibration from a lattice", area=AREA, level="routine",
    summary="Measure the true pixel size (magnification) from the Fourier spots of a specimen with a known spacing.",
    help="""**What it does.** Finds the lattice reflections in the power spectrum, picks the one whose spacing matches a
known value (at the nominal pixel size) and returns the pixel size that makes it exact.

**When to use it.** Checking the microscope's magnification calibration: with catalase crystals (spacings 68.5 A and
87.5 A), graphitised carbon (3.4 A), gold (2.35 A) or ice rings (3.7 A), or a well-known map.

**How it works.** A periodic structure with spacing d gives a sharp spot at radius r = N x pixel / d in an N-pixel
spectrum, so pixel = d_known x r / N. Spot positions are refined to sub-pixel accuracy with a parabola through the
log intensities; when the 2nd-4th orders of the same reflection are visible they are averaged in (r_m / m), which
shrinks the error.

**Pitfalls.** The nominal pixel size must be within about 15% of the truth, or a different reflection may be
matched. Lattice distortions, specimen tilt and anisotropic magnification (different scale along two axes) bias the
result: measure several reflections in different directions.

**On the demo data.** A noisy synthetic crystal with cell edges 68.5 A x 87.5 A imaged at 2.1 A/px, analysed with a
nominal pixel size of 2.0 A/px (5% off).""",
    input_kind="image", run=_cal_run, demo=_cal_demo,
    input_help="An image of a crystalline specimen (MRC, TIFF or PNG), square crop preferred.",
    params=[Param("known_spacing", "Known lattice spacing", "float", 68.5, "Real-space spacing of the reflection "
                  "to use, e.g. 68.5 or 87.5 A (catalase), 3.4 A (graphite), 2.35 A (gold 111).", 0.5, 2000, 0.01,
                  unit="A"),
            Param("nominal_pixel", "Nominal pixel size", "float", 2.0, "Pixel size reported by the microscope; used "
                  "only to choose which reflection matches the known spacing.", 0.05, 50, 0.001, unit="A/px"),
            Param("threshold", "Spot threshold", "float", 8.0, "How much brighter than the local spectrum background "
                  "a spot must be (ratio). Lower finds weaker spots and more false ones.", 2, 1000, 0.5)],
    references=["Unwin P.N.T., Henderson R. (1975) Molecular structure determination by electron microscopy of "
                "unstained crystalline specimens. J Mol Biol 94:425-440."],
    tags=["magnification", "calibration", "catalase"],
))


def lattice_filter(img, threshold=20.0, radius=2.0):
    """Keep only small discs around lattice reflections in Fourier space (and DC). Returns (filtered, peaks, mask)."""
    a = np.asarray(img, float)
    n = min(a.shape)
    a = a[:n, :n]
    pk, _, _ = lattice_peaks(a, threshold, min_r=3, max_n=400)
    c = n // 2
    yy, xx = np.indices((n, n))
    mask = np.zeros((n, n))
    for x, y, _ in list(pk) + [(0.0, 0.0, 0.0)]:
        mask += np.hypot(xx - c - x, yy - c - y) <= radius
    mask = np.fft.ifftshift(np.clip(mask, 0, 1))
    out = np.real(np.fft.ifft2(np.fft.fft2(a) * mask))
    return out, pk, mask


def _lf_demo():
    return synth_micro.lattice_image((512, 512), pixel=4.0, a=68.5, b=87.5, noise=3.0, seed=4)


def _lf_run(data, threshold, radius):
    img, truth = unpack(data)
    out, pk, mask = lattice_filter(img, threshold, radius)
    res = Result(title="Fourier filtering of a 2-D crystal")
    res.metric("Lattice spots kept", len(pk), help="Reflections above threshold (each with its Friedel mate).")
    if truth:
        clean = truth["clean"][: out.shape[0], : out.shape[1]]
        res.metric("Correlation with noise-free lattice (before)",
                   core_fft.correlation(img[:out.shape[0], :out.shape[1]], clean),
                   help="Raw image vs the noise-free simulated crystal.")
        res.metric("Correlation with noise-free lattice (after)", core_fft.correlation(out, clean),
                   help="Filtered image vs the noise-free crystal.")
    n = out.shape[0]
    c = n // 2
    res.image("Raw crystal image", img[:128, :128], "Top-left 128 x 128 px: the lattice is buried in noise.")
    res.image("Filtered", out[:128, :128], "Same region after keeping only the lattice reflections.")
    spec = log_spectrum(np.abs(np.fft.fftshift(np.fft.fft2(img[:n, :n] - img.mean()))) ** 2)
    spec = spec[c - 96:c + 96, c - 96:c + 96]
    spec = (spec - spec.min()) / (np.ptp(spec) or 1)
    res.image("Mask on the power spectrum", 0.6 * np.fft.fftshift(mask)[c - 96:c + 96, c - 96:c + 96] + 0.4 * spec,
              "Bright discs: Fourier components kept; everything between them (noise) is removed.", cmap="magma")
    res.note("Fourier peak filtering only shows what repeats: anything that differs between unit cells (defects, "
             "disorder, a ligand bound to a few cells) is averaged away. It is the 2-D-crystal ancestor of "
             "single-particle averaging. Lattice distortions smear the spots; 'unbending' corrects them first.")
    return res


register(Tool(
    id="lattice_filter", title="Fourier filtering of 2-D crystals", area=AREA, level="routine",
    summary="Average all unit cells of a 2-D crystal at once by keeping only the lattice spots in Fourier space.",
    help="""**What it does.** Masks the Fourier transform so that only small discs around the lattice reflections pass,
then transforms back: the noise between the spots is removed and every unit cell shows the average motif.

**When to use it.** Two-dimensional crystals (membrane proteins, S-layers, catalase, tubulin sheets), or any
periodic specimen, to see the repeating motif in a noisy image.

**How it works.** A perfect lattice has all its signal at reciprocal-lattice points g = h a* + k b*; noise is spread
everywhere. Peaks are found as spectrum local maxima `threshold` x above the local median; each disc of `radius`
Fourier pixels (plus the zero frequency) is kept.

**Pitfalls.** Too low a threshold admits noise spikes; too large a radius lets noise back in; a radius below 1 px
discards real signal of a slightly distorted lattice. Results look convincing even when wrong: check the spots
index on one lattice.

**On the demo data.** A synthetic 68.5 x 87.5 A crystal with noise 3x the signal SD; correlation with the noise-free
lattice is reported before and after filtering.""",
    input_kind="image", run=_lf_run, demo=_lf_demo,
    input_help="An image of a 2-D crystal (MRC, TIFF or PNG); a square region is used.",
    params=[Param("threshold", "Spot threshold", "float", 20.0, "Peak / local background ratio a Fourier spot needs "
                  "to be kept. Too low admits noise spikes (the demo keeps 400 spots at 4 and correlates worse).",
                  1.5, 1000, 0.5),
            Param("radius", "Mask radius", "float", 2.0, "Radius of the disc kept around each spot, in Fourier "
                  "pixels. 1-3 is typical.", 0.5, 10, 0.5, unit="px")],
    references=["Unwin P.N.T., Henderson R. (1975) Molecular structure determination by electron microscopy of "
                "unstained crystalline specimens. J Mol Biol 94:425-440.",
                "Amos L.A., Henderson R., Unwin P.N.T. (1982) Three-dimensional structure determination by electron "
                "microscopy of two-dimensional crystals. Prog Biophys Mol Biol 39:183-231."],
    tags=["2-D crystal", "lattice", "Fourier filter"],
))
