"""Beam-induced motion correction and dose weighting of dose-fractionated movies.

- `align_frames()`: whole-frame alignment. Each frame is cross-correlated with the sum of all the *other* aligned
  frames (so a frame's own noise does not pull the reference), the peak is found with sub-pixel accuracy, and the
  loop repeats until the shifts stop changing (the iterative scheme of Li et al. 2013 / MotionCor2).
- `patch_align()`: the same on overlapping patches after global alignment; per frame, the patch shifts are fitted
  with a smooth (bilinear) function of position and every pixel is moved by its own shift (MotionCor2-style).
- `critical_exposure()`, `dose_weights()`, `dose_weighted_sum()`: Grant & Grigorieff (2015) exposure filter.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from . import core_fft


def _check(stack):
    s = np.asarray(stack, float)
    if s.ndim != 3 or s.shape[0] < 2:
        raise ValueError("a movie needs at least 2 frames (frames, y, x)")
    return s


def align_frames(stack, pixel=1.0, bfactor=150.0, iterations=6, max_shift=40.0, tol=0.01):
    """Whole-frame shifts (n, 2) as (dy, dx) in pixels, relative to the mean position (sum of shifts = 0).

    `bfactor` (A^2) low-passes the cross-correlation: exp(-B k^2 / 4)."""
    s = _check(stack)
    s = s - s.mean(axis=(1, 2), keepdims=True)
    f = np.fft.fft2(s)
    n = len(s)
    shifts = np.zeros((n, 2))
    ky, kx, k = core_fft.freq_grid(s.shape[1:])
    filt = np.exp(-(bfactor / pixel ** 2) * k ** 2 / 4)
    for _ in range(iterations):
        ph = np.exp(2j * np.pi * (ky[None] * shifts[:, 0, None, None] + kx[None] * shifts[:, 1, None, None]))
        aligned = f * ph  # frame shifted back by its current shift estimate
        total = aligned.sum(0)
        new = np.zeros_like(shifts)
        for i in range(n):
            ref = (total - aligned[i]) * filt
            new[i] = core_fft.cross_corr_peak(None, None, 0.0, max_shift, fa=ref, fb=f[i] * filt)
        new = -new
        new -= new.mean(0)
        change = np.abs(new - shifts).max()
        shifts = new
        if change < tol:
            break
    return shifts


def apply_shifts(stack, shifts):
    """Frames moved back by their shifts (Fourier shift, periodic edges) and their sum."""
    s = _check(stack)
    out = np.array([core_fft.fourier_shift(fr, -dy, -dx) for fr, (dy, dx) in zip(s, shifts)])
    return out, out.sum(0)


def _poly_terms(x, y):
    return np.column_stack([np.ones_like(x), x, y, x * y])


def patch_align(stack, pixel=1.0, n_patches=3, bfactor=500.0, overlap=0.5, global_shifts=None):
    """Local motion: returns dict(global shifts, patch centres (m,2 x,y), patch shifts (n_frames, m, 2),
    coeffs (n_frames, 2, 4) of the bilinear model, corrected sum).

    The bilinear model shift(x, y) = c0 + c1 x + c2 y + c3 x y (x, y normalised to [-1, 1]) is fitted per frame
    and per axis by least squares to the patch shifts."""
    s = _check(stack)
    g = align_frames(s, pixel) if global_shifts is None else np.asarray(global_shifts)
    gal, _ = apply_shifts(s, g)
    n, h, w = s.shape
    ph, pw = int(h / (n_patches * (1 - overlap) + overlap)), int(w / (n_patches * (1 - overlap) + overlap))
    ys = np.linspace(0, h - ph, n_patches).astype(int)
    xs = np.linspace(0, w - pw, n_patches).astype(int)
    centres, pshifts = [], []
    for y0 in ys:
        for x0 in xs:
            sub = gal[:, y0:y0 + ph, x0:x0 + pw]
            sub = (sub - sub.mean(axis=(1, 2), keepdims=True)) * core_fft.taper(sub.shape[1:], 0.1)
            pshifts.append(align_frames(sub, pixel, bfactor, iterations=4, max_shift=10))
            centres.append((x0 + pw / 2, y0 + ph / 2))
    centres = np.array(centres)
    pshifts = np.transpose(np.array(pshifts), (1, 0, 2))  # (frames, patches, 2)
    nx, ny = (centres[:, 0] - w / 2) / (w / 2), (centres[:, 1] - h / 2) / (h / 2)
    a = _poly_terms(nx, ny)
    coeffs = np.zeros((n, 2, 4))
    for f in range(n):
        for ax in range(2):
            coeffs[f, ax] = np.linalg.lstsq(a, pshifts[f, :, ax], rcond=None)[0]
    yy, xx = np.indices((h, w), dtype=float)
    terms = _poly_terms(((xx - w / 2) / (w / 2)).ravel(), ((yy - h / 2) / (h / 2)).ravel())
    total = np.zeros((h, w))
    for f in range(n):
        dy = (terms @ coeffs[f, 0]).reshape(h, w)
        dx = (terms @ coeffs[f, 1]).reshape(h, w)
        total += ndi.map_coordinates(gal[f], [yy + dy, xx + dx], order=3, mode="wrap")
    return {"global": g, "centres": centres, "patch_shifts": pshifts, "coeffs": coeffs, "sum": total,
            "global_sum": gal.sum(0)}


def local_shift_field(coeffs_frame, shape):
    """(dy, dx) fields for one frame's bilinear coefficients (2, 4) on an image of `shape`."""
    h, w = shape
    yy, xx = np.indices(shape, dtype=float)
    t = _poly_terms(((xx - w / 2) / (w / 2)).ravel(), ((yy - h / 2) / (h / 2)).ravel())
    return (t @ coeffs_frame[0]).reshape(shape), (t @ coeffs_frame[1]).reshape(shape)


def critical_exposure(k, kv=300.0):
    """Grant & Grigorieff (2015) critical exposure Ne(k) = 0.245 k^-1.665 + 2.81 e/A^2 (k in 1/A; fitted at 300 kV,
    scaled by 0.8 at 200 kV): the exposure after which signal at that resolution has faded to 1/e (amplitude
    exp(-N / 2 Ne))."""
    k = np.asarray(k, float)
    ne = 0.245 * np.power(np.maximum(k, 1e-6), -1.665) + 2.81
    return ne * (0.8 if kv <= 200 else 1.0)


def dose_weights(n_frames, dose_per_frame, shape, pixel, kv=300.0, pre_exposure=0.0):
    """Per-frame Fourier weights q_f(k) = exp(-N_f / (2 Ne(k))), N_f = exposure at the middle of frame f."""
    _, _, k = core_fft.freq_grid(shape, pixel)
    ne = critical_exposure(np.maximum(k, 1e-3), kv)
    n = pre_exposure + (np.arange(n_frames) + 0.5) * dose_per_frame
    return np.exp(-n[:, None, None] / (2 * ne[None]))


def dose_weighted_sum(aligned, dose_per_frame, pixel, kv=300.0, pre_exposure=0.0):
    """Sum_f q_f F_f / sqrt(Sum_f q_f^2) * sqrt(n): each frequency is weighted by how much signal it still has;
    the scaling keeps the noise power equal to that of a plain sum, so the two can be compared directly."""
    s = _check(aligned)
    q = dose_weights(len(s), dose_per_frame, s.shape[1:], pixel, kv, pre_exposure)
    f = np.fft.fft2(s - s.mean(axis=(1, 2), keepdims=True))
    num = (q * f).sum(0) / np.sqrt((q ** 2).sum(0)) * np.sqrt(len(s))
    return np.real(np.fft.ifft2(num)), q


def shell_correlation(a, b, pixel, n_shells=40):
    """Correlation of two images in rings of spatial frequency: (k centres in 1/A, correlation per ring)."""
    fa, fb = np.fft.fft2(a - np.mean(a)), np.fft.fft2(b - np.mean(b))
    _, _, k = core_fft.freq_grid(np.shape(a), pixel)
    edges = np.linspace(0, 0.5 / pixel, n_shells + 1)
    idx = np.clip(np.digitize(k.ravel(), edges) - 1, 0, n_shells)
    num = np.bincount(idx, np.real(fa * np.conj(fb)).ravel(), n_shells + 1)[:n_shells]
    da = np.bincount(idx, (np.abs(fa) ** 2).ravel(), n_shells + 1)[:n_shells]
    db = np.bincount(idx, (np.abs(fb) ** 2).ravel(), n_shells + 1)[:n_shells]
    return 0.5 * (edges[1:] + edges[:-1]), num / np.sqrt(np.maximum(da * db, 1e-30))
