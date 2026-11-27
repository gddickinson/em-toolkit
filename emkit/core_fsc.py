"""Fourier shell (3-D) / ring (2-D) correlation and resolution criteria.

    FSC(k) = Re sum_shell F1 F2* / sqrt(sum_shell |F1|^2 sum_shell |F2|^2)

Two independent half-maps (or half-set 2-D averages) are compared shell by shell in frequency. The resolution is
where the curve first falls below a threshold:
- 0.143 (Rosenthal & Henderson 2003): for half-maps, equivalent to a correlation of 0.5 between the full map and
  the (unknown) true structure, because C_ref = sqrt(2 FSC / (1 + FSC)).
- 1/2-bit (van Heel & Schatz 2005): a threshold that rises in small shells where few voxels make the FSC noisy:
  T(n) = (0.2071 + 1.9102 / sqrt(n)) / (1.2071 + 0.9102 / sqrt(n)), n = voxels (pixels) in the shell.
"""
from __future__ import annotations

import numpy as np


def _radius(shape):
    grids = np.meshgrid(*[np.fft.fftfreq(n) * n for n in shape], indexing="ij")
    return np.sqrt(sum(g ** 2 for g in grids))


def soft_mask(shape, radius_frac=0.45, edge=3.0):
    """Spherical/circular mask with a cosine edge, radius as a fraction of the box."""
    grids = np.meshgrid(*[np.arange(n) - (n - 1) / 2 for n in shape], indexing="ij")
    r = np.sqrt(sum(g ** 2 for g in grids))
    rad = radius_frac * min(shape)
    return np.clip(0.5 + 0.5 * np.cos(np.pi * np.clip((r - rad) / edge, 0, 1)), 0, 1) * (r <= rad + edge)


def fsc(a, b, pixel=1.0):
    """Returns dict(k (1/A), fsc, n (voxels per shell)) for two maps of the same 2-D or 3-D shape."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != b.shape:
        raise ValueError(f"half-maps differ in shape: {a.shape} vs {b.shape}")
    if a.ndim not in (2, 3) or min(a.shape) < 8:
        raise ValueError("FSC needs two 2-D images or 3-D volumes at least 8 px a side")
    if len(set(a.shape)) != 1:
        raise ValueError("FSC needs a square image or cubic volume")
    n = a.shape[0]
    fa, fb = np.fft.fftn(a), np.fft.fftn(b)
    r = np.rint(_radius(a.shape)).astype(int).ravel()
    nsh = n // 2 + 1
    num = np.bincount(r, np.real(fa * np.conj(fb)).ravel(), minlength=nsh)[:nsh]
    da = np.bincount(r, (np.abs(fa) ** 2).ravel(), minlength=nsh)[:nsh]
    db = np.bincount(r, (np.abs(fb) ** 2).ravel(), minlength=nsh)[:nsh]
    cnt = np.bincount(r, minlength=nsh)[:nsh]
    f = num / np.sqrt(np.maximum(da * db, 1e-30))
    k = np.arange(nsh) / (n * pixel)
    return {"k": k, "fsc": f, "n": cnt}


def half_bit(n_vox):
    n = np.maximum(np.asarray(n_vox, float), 1)
    return (0.2071 + 1.9102 / np.sqrt(n)) / (1.2071 + 0.9102 / np.sqrt(n))


def crossing(k, curve, threshold, start=1):
    """Resolution (A) where `curve` first drops below `threshold` (array or scalar), interpolated linearly.
    Returns (resolution in A, frequency in 1/A); NaN if it never drops below (resolution limited by Nyquist)."""
    curve = np.asarray(curve, float)
    t = np.broadcast_to(np.asarray(threshold, float), curve.shape)
    d = curve - t
    for i in range(max(start, 1), len(curve)):
        if d[i] < 0 <= d[i - 1]:
            kc = k[i - 1] + (k[i] - k[i - 1]) * d[i - 1] / (d[i - 1] - d[i])
            return (1.0 / kc if kc > 0 else float("inf")), float(kc)
    return float("nan"), float("nan")


def c_ref(fsc_half):
    """Expected correlation of the full (two-half) map with the true structure: sqrt(2 FSC / (1 + FSC))."""
    f = np.clip(np.asarray(fsc_half, float), 0, 1)
    return np.sqrt(2 * f / (1 + f))
