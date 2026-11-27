"""Morphometry: segment particles/organelles and measure their size, shape and membrane thickness.

- `segment_particles()`: smooth, Otsu threshold, fill holes, split touching objects by a distance-transform
  watershed, drop objects touching the border or smaller than a minimum size.
- `measure()`: per-object area, equivalent-circle diameter, major/minor axis, circularity in physical units.
- `membrane_profile()`: average intensity across an object's boundary as a function of signed distance from a
  smoothed outline (every boundary pixel contributes a perpendicular profile), then a Gaussian-trough fit whose
  FWHM is the apparent membrane thickness.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import curve_fit
from skimage import filters, measure as skm, morphology, segmentation
from skimage.feature import peak_local_max


def segment_particles(img, sigma=2.0, bright=True, min_diameter_px=6.0, split=True, threshold=None,
                      split_footprint=None):
    """Label image of objects. `bright`: objects brighter than background (negative stain); False: darker."""
    a = ndi.gaussian_filter(np.asarray(img, float), sigma)
    if not bright:
        a = -a
    t = filters.threshold_otsu(a) if threshold is None else threshold
    mask = ndi.binary_fill_holes(a > t)
    mask = ndi.binary_opening(mask, morphology.disk(max(1, int(min_diameter_px / 4))))
    if split:
        dist = ndi.distance_transform_edt(mask)
        fp = split_footprint or max(3, int(min_diameter_px / 2))
        pk = peak_local_max(dist, min_distance=fp, labels=ndi.label(mask)[0], exclude_border=False)
        markers = np.zeros_like(dist, int)
        markers[tuple(pk.T)] = np.arange(1, len(pk) + 1)
        lab = segmentation.watershed(-dist, markers, mask=mask)
    else:
        lab = ndi.label(mask)[0]
    lab = segmentation.clear_border(lab)
    min_area = np.pi * (min_diameter_px / 2) ** 2
    for r in skm.regionprops(lab):
        if r.area < min_area:
            lab[lab == r.label] = 0
    return np.unique(lab, return_inverse=True)[1].reshape(lab.shape)  # relabel 1..n (0 stays background)


def measure(labels, pixel_nm=1.0):
    """List of dicts per object: x, y (px), area_nm2, diameter_nm (equivalent circle), major_nm, minor_nm,
    aspect (major/minor), circularity (4 pi area / perimeter^2, 1 = circle)."""
    out = []
    for r in skm.regionprops(labels):
        per = r.perimeter or 1.0
        out.append({"label": r.label, "x": r.centroid[1], "y": r.centroid[0],
                    "area_nm2": r.area * pixel_nm ** 2, "diameter_nm": r.equivalent_diameter_area * pixel_nm,
                    "major_nm": r.axis_major_length * pixel_nm, "minor_nm": r.axis_minor_length * pixel_nm,
                    "aspect": r.axis_major_length / max(r.axis_minor_length, 1e-9),
                    "circularity": min(1.0, 4 * np.pi * r.area / per ** 2)})
    return out


def _trough(d, c0, c1, step, amp, mu, s):
    """Baseline (with a smooth step at the membrane, for a darker interior) minus a Gaussian trough."""
    return c0 + c1 * d + step * 0.5 * (1 - np.tanh((d - mu) / max(abs(s), 1e-3))) - amp * np.exp(
        -(d - mu) ** 2 / (2 * s ** 2))


def membrane_profile(img, mask, half_width=10.0, bin_px=0.25, smooth_outline=3.0):
    """Mean intensity vs signed distance (px, negative = inside) from the smoothed outline of `mask`."""
    m = ndi.gaussian_filter(mask.astype(float), smooth_outline) > 0.5
    sd = ndi.distance_transform_edt(~m) - ndi.distance_transform_edt(m)
    band = np.abs(sd) <= half_width
    edges = np.arange(-half_width, half_width + bin_px, bin_px)
    idx = np.digitize(sd[band], edges) - 1
    vals = np.asarray(img, float)[band]
    nb = len(edges) - 1
    s = np.bincount(idx, vals, nb + 1)[:nb]
    c = np.bincount(idx, minlength=nb + 1)[:nb]
    ok = c > 0
    return 0.5 * (edges[1:] + edges[:-1])[ok], s[ok] / c[ok]


def fit_membrane(d, prof, dark=True):
    """Fit the trough model; returns dict(fwhm_px, centre_px, depth, curve) or None when the fit fails."""
    p = prof if dark else -prof
    i = int(np.argmin(p))
    lo, hi = np.median(p[d < d[i] - 3]) if (d < d[i] - 3).any() else p[0], np.median(p[d > d[i] + 3]) \
        if (d > d[i] + 3).any() else p[-1]
    p0 = [hi, 0.0, lo - hi, max(min(lo, hi) - p[i], 1e-3), d[i], 1.5]
    try:
        par, _ = curve_fit(_trough, d, p, p0=p0, maxfev=5000)
    except (RuntimeError, ValueError):
        return None
    s = abs(par[5])
    fit = _trough(d, *par)
    return {"fwhm_px": 2.3548 * s, "centre_px": par[4], "depth": par[3], "curve": fit if dark else -fit}
