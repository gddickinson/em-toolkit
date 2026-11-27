"""Particle picking, matching to ground truth, extraction and normalisation.

- `pick_template()`: normalised cross-correlation (NCC) of the micrograph with a reference image (skimage
  match_template, i.e. Lewis 1995 fast NCC), peaks above a threshold and at least `min_dist` apart.
- `pick_dog()`: reference-free difference-of-Gaussians picker (Voss et al. 2009): band-pass at the particle size,
  peaks above a robust threshold.
- `match_points()`: one-to-one matching of picks to true positions -> precision and recall.
- `extract()`, `normalise()`: box particles out and give each a zero-mean, unit-SD background (RELION convention).
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage.feature import match_template, peak_local_max

from . import core_fft


def prepare(img, pixel, lowpass_A=20.0, invert=True, bin_factor=1):
    """Low-pass (Gaussian, 0.5 at `lowpass_A`) and optionally invert so particles are bright; returns float image."""
    a = np.asarray(img, float)
    if a.ndim != 2:
        raise ValueError("picking needs a single 2-D micrograph")
    if bin_factor > 1:
        a = core_fft.bin_image(a, bin_factor)
        pixel = pixel * bin_factor
    if lowpass_A and lowpass_A > 0:
        a, _ = core_fft.bandpass(a, pixel, low_res=0, high_res=lowpass_A)
    a = (a - a.mean()) / (a.std() or 1.0)
    return -a if invert else a


def disc_template(diameter_px, size=None, edge=2.0, shape="disc"):
    """Reference for template matching: a soft-edged disc (projection of a sphere when shape='sphere')."""
    size = int(size or 2 * int(np.ceil(diameter_px * 0.75)) + 1)
    yy, xx = np.indices((size, size), dtype=float) - (size - 1) / 2
    r = np.hypot(yy, xx)
    rad = diameter_px / 2
    if shape == "sphere":
        t = np.sqrt(np.clip(rad ** 2 - r ** 2, 0, None))
        return ndi.gaussian_filter(t, edge / 2)
    return 1.0 / (1.0 + np.exp((r - rad) / max(edge / 2, 0.1)))


def _peaks(score, threshold, min_dist, border):
    pk = peak_local_max(score, min_distance=max(1, int(min_dist)), threshold_abs=threshold,
                        exclude_border=max(1, int(border)))
    vals = score[pk[:, 0], pk[:, 1]] if len(pk) else np.zeros(0)
    order = np.argsort(-vals)
    return pk[order][:, ::-1].astype(float), vals[order]


def pick_template(img, template, threshold=0.25, min_dist=20, border=None):
    """(xy picks, NCC scores, NCC map). `threshold` is on the normalised cross-correlation (-1..1)."""
    a = np.asarray(img, float)
    t = np.asarray(template, float)
    if t.shape[0] >= a.shape[0] or t.shape[1] >= a.shape[1]:
        raise ValueError("template is larger than the image")
    cc = match_template(a, t, pad_input=True, mode="reflect")
    border = t.shape[0] // 2 if border is None else border
    xy, s = _peaks(cc, threshold, min_dist, border)
    return xy, s, cc


def dog_response(img, diameter_px, ratio=1.6):
    """Difference of Gaussians tuned to blobs of `diameter_px`: G(s1) - G(ratio*s1) with s1 = radius / sqrt(2) /
    sqrt(ratio) so the band-pass peaks at the particle size."""
    a = np.asarray(img, float)
    s1 = diameter_px / 2 / np.sqrt(2) / np.sqrt(ratio)
    return ndi.gaussian_filter(a, s1) - ndi.gaussian_filter(a, s1 * ratio)


def pick_dog(img, diameter_px, threshold=4.0, min_dist=None, ratio=1.6, border=None):
    """(xy picks, scores in robust SDs, response map). `threshold` in multiples of the MAD-estimated SD."""
    r = dog_response(img, diameter_px, ratio)
    mad = np.median(np.abs(r - np.median(r))) * 1.4826 or 1.0
    z = (r - np.median(r)) / mad
    md = diameter_px * 0.8 if min_dist is None else min_dist
    xy, s = _peaks(z, threshold, md, diameter_px / 2 if border is None else border)
    return xy, s, z


def match_points(found, truth, radius):
    """One-to-one nearest matching within `radius`. Returns (tp, fp, fn, matched pairs [(i_found, j_truth)])."""
    found = np.asarray(found, float).reshape(-1, 2)
    truth = np.asarray(truth, float).reshape(-1, 2)
    if len(found) == 0 or len(truth) == 0:
        return 0, len(found), len(truth), []
    d, j = cKDTree(truth).query(found, k=min(3, len(truth)), distance_upper_bound=radius)
    d, j = d.reshape(len(found), -1), j.reshape(len(found), -1)
    cand = sorted((d[i, c], i, j[i, c]) for i in range(len(found)) for c in range(d.shape[1]) if np.isfinite(d[i, c]))
    used_f, used_t, pairs = set(), set(), []
    for _, i, k in cand:
        if i not in used_f and k not in used_t:
            used_f.add(i)
            used_t.add(k)
            pairs.append((i, int(k)))
    tp = len(pairs)
    return tp, len(found) - tp, len(truth) - tp, pairs


def precision_recall_curve(xy, scores, truth, radius):
    """Precision and recall as the score threshold is lowered pick by pick (picks sorted by score)."""
    order = np.argsort(-np.asarray(scores))
    pr = []
    for n in range(1, len(order) + 1):
        tp, fp, fn, _ = match_points(np.asarray(xy)[order[:n]], truth, radius)
        pr.append((float(np.asarray(scores)[order[n - 1]]), tp / n, tp / max(len(truth), 1)))
    return np.array(pr).reshape(-1, 3)


def extract(img, xy, box):
    """Boxes of side `box` centred on each (x, y); picks too close to the edge are skipped. Returns (stack, kept)."""
    a = np.asarray(img, float)
    box = int(box)
    if box < 4:
        raise ValueError("box size must be at least 4 px")
    h = box // 2
    out, kept = [], []
    for x, y in np.asarray(xy, float).reshape(-1, 2):
        xi, yi = int(round(x)), int(round(y))
        if yi - h < 0 or xi - h < 0 or yi - h + box > a.shape[0] or xi - h + box > a.shape[1]:
            continue
        out.append(a[yi - h: yi - h + box, xi - h: xi - h + box])
        kept.append((x, y))
    return np.array(out).reshape(-1, box, box), np.array(kept).reshape(-1, 2)


def normalise(stack, radius=None, invert=False):
    """Zero mean, unit SD of the background (pixels outside `radius`, default 0.45 x box) for each particle."""
    s = np.asarray(stack, float)
    if s.ndim != 3 or len(s) == 0:
        return s.reshape(-1, *s.shape[-2:]) if s.ndim >= 2 else s
    b = s.shape[1]
    radius = radius or 0.45 * b
    yy, xx = np.indices(s.shape[1:]) - (b - 1) / 2
    bg = np.hypot(yy, xx) > radius
    m = s[:, bg].mean(1)[:, None, None]
    sd = s[:, bg].std(1)[:, None, None]
    out = (s - m) / np.where(sd > 0, sd, 1)
    return -out if invert else out


def montage(stack, ncol=8, max_n=48, pad=2):
    """Tile up to `max_n` images into one picture for display (each scaled to its own 1-99 percentile)."""
    s = np.asarray(stack, float)[:max_n]
    if len(s) == 0:
        return np.zeros((8, 8))
    n, h, w = s.shape
    ncol = min(ncol, n)
    nrow = int(np.ceil(n / ncol))
    out = np.full((nrow * (h + pad) + pad, ncol * (w + pad) + pad), np.nan)
    for i, im in enumerate(s):
        lo, hi = np.percentile(im, [1, 99])
        r, c = divmod(i, ncol)
        out[pad + r * (h + pad): pad + r * (h + pad) + h, pad + c * (w + pad): pad + c * (w + pad) + w] = \
            np.clip((im - lo) / (hi - lo or 1), 0, 1)
    return np.nan_to_num(out, nan=0.0)
