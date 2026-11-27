"""Synthetic micrographs with known ground truth (seeded).

- `cryo_micrograph()`: particles (projections of the sphere-built ring complex) in amorphous ice, imaged through a
  CTF (weak-phase approximation: I = 1 + 2 * IFFT(CTF * FFT(phase))) and recorded with Poisson shot noise at a
  chosen electron dose.
- `lattice_image()`: a 2-D crystal synthesised from structure factors (exactly periodic, so calibration has an
  exact answer).
- `negative_stain()`: bright stain-excluding particles/vesicles of known diameters on dark stain.
- `organelles()`: thin-section-like image of membrane-bounded organelles with a known membrane thickness.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from . import core_ctf
from . import synth_phantoms as ph


def _place(rng, shape, n, min_dist, margin):
    """Up to n random (x, y) points at least `min_dist` apart and `margin` from the edge."""
    pts = []
    for _ in range(n * 50):
        p = rng.uniform(margin, np.array(shape[::-1]) - margin)
        if all(np.hypot(*(p - q)) >= min_dist for q in pts):
            pts.append(p)
            if len(pts) == n:
                break
    return np.array(pts).reshape(-1, 2)


def paste(canvas, img, x, y):
    """Add `img` centred at (x, y) into canvas (integer placement, clipped at the edges)."""
    h, w = img.shape
    y0, x0 = int(round(y)) - h // 2, int(round(x)) - w // 2
    ys, xs = slice(max(y0, 0), min(y0 + h, canvas.shape[0])), slice(max(x0, 0), min(x0 + w, canvas.shape[1]))
    canvas[ys, xs] += img[ys.start - y0: ys.stop - y0, xs.start - x0: xs.stop - x0]


def cryo_micrograph(shape=(1024, 1024), pixel=1.5, n_particles=40, particle_scale=1.0, kv=300.0, cs_mm=2.7,
                    df1=15000.0, df2=None, angle=0.0, amp=0.07, bfactor=60.0, dose=40.0, ice=0.04, contrast=0.012,
                    contaminants=0, seed=0) -> dict:
    """Cryo-EM micrograph. Returns dict(image counts, phase object, clean image, xy truth, params...).

    `dose` in e/A^2; `ice` = RMS phase of the amorphous ice per pixel (gives the Thon rings); `contrast` = phase per
    unit projected density of a particle; `particle_scale` scales the 64-px phantom (pixels)."""
    rng = np.random.default_rng(seed)
    size = int(2 * round(32 * particle_scale))
    views, _ = ph.view_library(12, size, scale=particle_scale, seed=seed + 1)
    diam = 36 * particle_scale
    xy = _place(rng, shape, n_particles, diam * 1.1, diam * 0.8)
    phase = rng.normal(0, ice, shape)
    for x, y in xy:
        v = ndi.rotate(views[rng.integers(len(views))], rng.uniform(0, 360), reshape=False, order=1)
        paste(phase, contrast * v, x, y)
    for _ in range(contaminants):  # dense ice/ethane contamination blobs
        x, y = rng.uniform(0, shape[1]), rng.uniform(0, shape[0])
        r = rng.uniform(1.0, 2.0) * diam
        yy, xx = np.ogrid[: shape[0], : shape[1]]
        phase += 0.15 * np.clip(1 - ((xx - x) ** 2 + (yy - y) ** 2) / r ** 2, 0, None) ** 0.5
    c = core_ctf.ctf_2d(shape, pixel, kv, cs_mm, df1, df2, angle, amp, bfactor)
    clean = 1 + 2 * np.real(np.fft.ifft2(np.fft.fft2(phase) * c))
    counts = rng.poisson(np.clip(clean, 0, None) * dose * pixel ** 2).astype(np.float32)
    return {"image": counts, "phase": phase, "clean": clean, "xy": xy, "pixel": pixel, "kv": kv, "cs": cs_mm,
            "df1": df1, "df2": df1 if df2 is None else df2, "angle": angle, "amp": amp, "dose": dose,
            "diameter_px": diam}


def lattice_image(shape=(512, 512), pixel=2.1, a=68.5, b=87.5, gamma=90.0, theta=17.0, max_order=6, noise=1.0,
                  seed=0) -> dict:
    """2-D crystal with cell edges a, b (A) at angle gamma, rotated by theta degrees, plus Gaussian noise
    (`noise` = SD relative to the lattice signal SD). Synthesised from structure factors of a 3-blob motif."""
    rng = np.random.default_rng(seed)
    t, g = np.deg2rad(theta), np.deg2rad(gamma)
    av = a / pixel * np.array([np.cos(t), np.sin(t)])
    bv = b / pixel * np.array([np.cos(t + g), np.sin(t + g)])
    recip = np.linalg.inv(np.column_stack([av, bv]))  # rows: reciprocal vectors (1/px)
    motif = [(0.0, 0.0, 1.0, 0.08), (0.35, 0.2, 0.7, 0.06), (0.6, 0.65, 0.5, 0.07)]  # frac x, frac y, weight, sigma
    yy, xx = np.indices(shape, dtype=float)
    img = np.zeros(shape)
    for h in range(-max_order, max_order + 1):
        for k in range(0, max_order + 1):
            if k == 0 and h <= 0:
                continue
            gvec = h * recip[0] + k * recip[1]
            f = sum(w * np.exp(-2j * np.pi * (h * fx + k * fy)) * np.exp(-2 * np.pi ** 2 * s ** 2 * (h * h + k * k))
                    for fx, fy, w, s in motif)
            img += 2 * np.abs(f) * np.cos(2 * np.pi * (gvec[0] * xx + gvec[1] * yy) - np.angle(f))
    clean = img / img.std()
    noisy = clean + rng.normal(0, noise, shape)
    return {"image": noisy.astype(np.float32), "clean": clean, "pixel": pixel, "a": a, "b": b,
            "spacing_a_px": a / pixel, "spacing_b_px": b / pixel,
            "d10": a * np.sin(g), "d01": b * np.sin(g)}


def negative_stain(shape=(512, 512), pixel=4.0, n=45, mean_d=180.0, cv=0.25, dose=20.0, seed=0) -> dict:
    """Negative-stain image: particles/vesicles (diameter log-normal, mean `mean_d` A) exclude the heavy-metal stain,
    so they appear bright on a dark background, with a dark rim where stain pools. Returns truth diameters (A)."""
    rng = np.random.default_rng(seed)
    sig = np.sqrt(np.log(1 + cv ** 2))
    d = rng.lognormal(np.log(mean_d) - sig ** 2 / 2, sig, n) / pixel  # px
    xy, ds = [], []
    for di in d:
        for _ in range(200):
            p = rng.uniform(di / 2 + 3, np.array(shape[::-1]) - di / 2 - 3)
            if all(np.hypot(*(p - q)) > (di + dq) / 2 + 3 for q, dq in zip(xy, ds)):
                xy.append(p)
                ds.append(di)
                break
    yy, xx = np.indices(shape, dtype=float)
    stain = np.full(shape, 1.0)
    for (x, y), di in zip(xy, ds):
        r = np.hypot(xx - x, yy - y)
        inside = np.clip((di / 2 - r) + 0.5, 0, 1)
        stain -= 0.6 * inside
        stain += 0.35 * np.exp(-((r - di / 2 - 1.0) ** 2) / 2.0)  # stain pooling at the rim
    stain = ndi.gaussian_filter(stain, 1.0)
    signal = np.exp(-1.2 * stain)  # stain scatters electrons out of the aperture: dark where stain is thick
    img = rng.poisson(signal * dose * pixel ** 2 / 4).astype(np.float32)
    return {"image": img, "xy": np.array(xy), "diam_px": np.array(ds), "diam_A": np.array(ds) * pixel,
            "pixel": pixel}


def organelles(shape=(512, 512), pixel=20.0, n=5, membrane_nm=7.0, noise=0.12, seed=0) -> dict:
    """Thin-section-like image of elliptical organelles (mitochondrion-like: dark membrane, slightly darker matrix,
    a few cristae). The membrane is a Gaussian trough whose FWHM is `membrane_nm`. Returns truth areas (nm^2)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.indices(shape, dtype=float)
    img = 1.0 + ndi.gaussian_filter(rng.normal(0, 0.15, shape), 4)
    nm = pixel / 10.0  # nm per pixel
    sig = membrane_nm / 2.3548 / nm
    truth, placed = [], []
    for _ in range(n * 40):
        if len(truth) == n:
            break
        a = rng.uniform(80, 140) / nm
        b = a * rng.uniform(0.45, 0.8)
        x, y = rng.uniform(a + 10, shape[1] - a - 10), rng.uniform(a + 10, shape[0] - a - 10)
        if any(np.hypot(x - px, y - py) < a + pa + 12 for px, py, pa in placed):
            continue
        t = rng.uniform(0, np.pi)
        u = ((xx - x) * np.cos(t) + (yy - y) * np.sin(t)) / a
        v = (-(xx - x) * np.sin(t) + (yy - y) * np.cos(t)) / b
        rho = np.hypot(u, v)
        dist = (rho - 1) * (a * b) / np.sqrt((b * u) ** 2 + (a * v) ** 2 + 1e-9) * rho  # ~ signed px from edge
        img -= 0.25 * (rho < 1)  # matrix
        img -= 0.55 * np.exp(-dist ** 2 / (2 * sig ** 2))  # membrane
        for c in rng.uniform(-0.7, 0.7, 3):  # cristae: short dark lines across the short axis
            cr = np.exp(-((u - c) * a) ** 2 / (2 * sig ** 2)) * (np.abs(v) < 0.75) * (rho < 0.92)
            img -= 0.35 * cr
        placed.append((x, y, a))
        truth.append({"x": x, "y": y, "area_nm2": np.pi * a * b * nm ** 2,
                      "major_nm": 2 * a * nm, "minor_nm": 2 * b * nm})
    img = img + rng.normal(0, noise, shape)
    return {"image": img.astype(np.float32), "truth": truth, "pixel": pixel, "membrane_nm": membrane_nm}
