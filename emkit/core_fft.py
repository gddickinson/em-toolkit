"""Fourier-space helpers shared by the tools: frequency grids, power spectra, radial averages, filters, shifts.

Conventions: images are (y, x) arrays; spatial frequency k is in cycles per Angstrom (1/A) when a pixel size in A is
given, otherwise in cycles per pixel. "Resolution" d = 1/k in A. Power spectra are returned with the zero frequency in
the centre (fftshift), which is how EM programs display them.
"""
from __future__ import annotations

import numpy as np


def freq_grid(shape, pixel: float = 1.0, shifted: bool = False):
    """(ky, kx, k) spatial-frequency grids in 1/A (or 1/px when pixel=1) for an image of `shape`."""
    ky = np.fft.fftfreq(shape[0], d=pixel)[:, None]
    kx = np.fft.fftfreq(shape[1], d=pixel)[None, :]
    if shifted:
        ky, kx = np.fft.fftshift(ky), np.fft.fftshift(kx)
    ky, kx = np.broadcast_arrays(ky, kx)
    return ky, kx, np.hypot(ky, kx)


def taper(shape, frac: float = 0.1) -> np.ndarray:
    """Separable Tukey window: flat in the middle, cosine roll-off over `frac` of each edge (reduces the FFT
    'cross')."""
    def w(n):
        m = max(int(n * frac), 1)
        v = np.ones(n)
        ramp = 0.5 - 0.5 * np.cos(np.pi * np.arange(m) / m)
        v[:m], v[-m:] = ramp, ramp[::-1]
        return v
    return w(shape[0])[:, None] * w(shape[1])[None, :]


def power_spectrum(img: np.ndarray, tile: int | None = None, overlap: float = 0.5) -> np.ndarray:
    """Centred power spectrum |F|^2, averaged over overlapping square tiles (Welch's method) when `tile` is given.

    Averaging many tiles trades frequency sampling for a much less noisy spectrum: Thon rings become visible.
    """
    a = np.asarray(img, float)
    if a.ndim != 2 or min(a.shape) < 8:
        raise ValueError("power spectrum needs a 2-D image at least 8 px a side")
    if not tile or tile >= min(a.shape):
        tile = min(a.shape)
    tile = int(tile)
    step = max(1, int(tile * (1 - overlap)))
    win = taper((tile, tile), 0.08)
    acc = np.zeros((tile, tile))
    n = 0
    for y in range(0, a.shape[0] - tile + 1, step):
        for x in range(0, a.shape[1] - tile + 1, step):
            t = a[y:y + tile, x:x + tile]
            t = (t - t.mean()) * win
            acc += np.abs(np.fft.fft2(t)) ** 2
            n += 1
    return np.fft.fftshift(acc / max(n, 1))


def radial_index(shape) -> np.ndarray:
    """Integer distance (FFT pixels) of every pixel from the centre of a centred (fftshifted) spectrum."""
    cy, cx = shape[0] // 2, shape[1] // 2
    yy, xx = np.indices(shape)
    return np.rint(np.hypot((yy - cy) * shape[1] / shape[0], xx - cx)).astype(int)


def radial_average(spec2d: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """Mean of a centred 2-D spectrum in 1-px rings; element i is the ring at radius i (out to the edge, n//2)."""
    r = radial_index(spec2d.shape)
    w = np.ones_like(spec2d, float) if mask is None else mask.astype(float)
    nmax = min(spec2d.shape) // 2
    s = np.bincount(r.ravel(), (spec2d * w).ravel(), minlength=nmax + 1)[: nmax + 1]
    c = np.bincount(r.ravel(), w.ravel(), minlength=nmax + 1)[: nmax + 1]
    return s / np.maximum(c, 1)


def radius_to_freq(r, n: int, pixel: float):
    """FFT-pixel radius in a spectrum of side n -> spatial frequency in 1/A."""
    return np.asarray(r, float) / (n * pixel)


def lowpass_filter(k: np.ndarray, res: float, kind: str = "gaussian", order: int = 4) -> np.ndarray:
    """Low-pass transfer function that is 0.5 at k = 1/res (res in A, k in 1/A)."""
    kc = 1.0 / res
    if kind == "butterworth":
        return 1.0 / (1.0 + (k / kc) ** (2 * order))
    sig = kc / np.sqrt(2 * np.log(2))
    return np.exp(-k ** 2 / (2 * sig ** 2))


def bandpass(img: np.ndarray, pixel: float, low_res: float = 0.0, high_res: float = 0.0,
             kind: str = "gaussian") -> tuple[np.ndarray, np.ndarray]:
    """Keep detail between `low_res` (A, removes slower variations; 0 = keep) and `high_res` (A, removes finer
    detail; 0 = keep). Returns (filtered image, transfer function on the FFT grid)."""
    a = np.asarray(img, float)
    _, _, k = freq_grid(a.shape, pixel)
    h = np.ones_like(k)
    if high_res and high_res > 0:
        h *= lowpass_filter(k, high_res, kind)
    if low_res and low_res > 0:
        h *= 1 - lowpass_filter(k, low_res, kind)
        h[0, 0] = 0.0
        out = np.real(np.fft.ifft2(np.fft.fft2(a - a.mean()) * h)) + a.mean()
        return out, h
    return np.real(np.fft.ifft2(np.fft.fft2(a) * h)), h


def fourier_shift(img: np.ndarray, dy: float, dx: float) -> np.ndarray:
    """Shift an image by (dy, dx) pixels (sub-pixel, periodic) with the Fourier shift theorem."""
    ky, kx, _ = freq_grid(img.shape)
    return np.real(np.fft.ifft2(np.fft.fft2(img) * np.exp(-2j * np.pi * (ky * dy + kx * dx))))


def cross_corr_peak(a: np.ndarray, b: np.ndarray, bfactor_px: float = 0.0, max_shift: float | None = None,
                    fa=None, fb=None):
    """Shift (dy, dx) that best aligns `b` onto `a` (i.e. a(x) ~ b(x - shift)), with sub-pixel parabolic refinement.

    `bfactor_px` low-passes the cross-correlation (exp(-B k^2 / 4), k in 1/px) as MotionCor2 does, which stabilises
    the peak in very noisy frames. Precomputed FFTs `fa`, `fb` may be passed to save time.
    """
    fa = np.fft.fft2(a) if fa is None else fa
    fb = np.fft.fft2(b) if fb is None else fb
    shape = fa.shape
    x = fa * np.conj(fb)
    if bfactor_px:
        _, _, k = freq_grid(shape)
        x = x * np.exp(-bfactor_px * k ** 2 / 4)
    cc = np.fft.fftshift(np.real(np.fft.ifft2(x)))
    cy, cx = shape[0] // 2, shape[1] // 2
    if max_shift is not None:
        yy, xx = np.indices(cc.shape)
        cc = np.where(np.hypot(yy - cy, xx - cx) <= max_shift, cc, -np.inf)
    iy, ix = np.unravel_index(np.argmax(cc), cc.shape)

    def para(m1, c0, p1):
        d = m1 - 2 * c0 + p1
        return 0.0 if not np.isfinite(d) or d == 0 else float(np.clip(0.5 * (m1 - p1) / d, -0.5, 0.5))
    dy = para(cc[iy - 1, ix], cc[iy, ix], cc[(iy + 1) % cc.shape[0], ix]) if 0 < iy else 0.0
    dx = para(cc[iy, ix - 1], cc[iy, ix], cc[iy, (ix + 1) % cc.shape[1]]) if 0 < ix else 0.0
    return iy + dy - cy, ix + dx - cx


def correlation(a: np.ndarray, b: np.ndarray) -> float:
    """Pearson correlation of two arrays (a scale-free similarity: 1 = identical up to brightness/contrast)."""
    a = np.asarray(a, float).ravel()
    b = np.asarray(b, float).ravel()
    a, b = a - a.mean(), b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else 0.0


def bin_image(img: np.ndarray, factor: int) -> np.ndarray:
    """Average non-overlapping factor x factor blocks (for display or speed); crops the remainder."""
    f = int(factor)
    if f <= 1:
        return np.asarray(img, float)
    h, w = (img.shape[0] // f) * f, (img.shape[1] // f) * f
    return np.asarray(img[:h, :w], float).reshape(h // f, f, w // f, f).mean(axis=(1, 3))


def display(img: np.ndarray, max_side: int = 512) -> np.ndarray:
    """Bin an image down so neither side exceeds `max_side` (keeps result images small)."""
    f = int(np.ceil(max(img.shape[:2]) / max_side))
    return bin_image(img, f) if f > 1 else np.asarray(img, float)
