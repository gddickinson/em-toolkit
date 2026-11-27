"""Dose-fractionated movies with known beam-induced motion and radiation damage (seeded).

A clean cryo-EM image (from synth_micro.cryo_micrograph, no noise) is shifted frame by frame along a drift
trajectory (fast at first, then slower, as stage/beam-induced motion typically is), optionally with a rotation of the
whole field so motion differs across the image (local motion). Radiation damage fades each frame's signal at spatial
frequency k by exp(-N / (2 Ne(k))) with the Grant & Grigorieff (2015) critical exposure Ne. Each frame is then
recorded with Poisson noise at `dose_per_frame` e/A^2.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from . import core_fft, core_motion, synth_micro


def trajectory(n_frames=24, total=(6.0, -4.0), fast=0.5, tau=2.5, jitter=0.15, seed=0):
    """(n, 2) true (dy, dx) shifts in pixels: a fraction `fast` of the total happens early (time constant `tau`
    frames), the rest as a steady drift, plus small random jitter."""
    rng = np.random.default_rng(seed)
    t = np.arange(n_frames, dtype=float)
    shape = fast * (1 - np.exp(-t / tau)) + (1 - fast) * t / max(n_frames - 1, 1)
    sh = np.outer(shape, total) + rng.normal(0, jitter, (n_frames, 2))
    return sh - sh[0]


def movie(shape=(512, 512), n_frames=24, pixel=1.5, dose_per_frame=1.5, total=(6.0, -4.0), rotation_deg=0.0,
          damage=True, kv=300.0, seed=0, df=15000.0, n_particles=None) -> dict:
    """Movie frames (n, y, x) as electron counts. `rotation_deg`: field rotation reached by the last frame (makes
    the motion local: the edges move more than the centre). Returns truth: shifts (n,2 dy,dx), clean sum etc."""
    n_particles = n_particles if n_particles is not None else int(shape[0] * shape[1] / 6500)
    m = synth_micro.cryo_micrograph(shape, pixel, n_particles, df1=df, dose=1.0, ice=0.05, contrast=0.02,
                                    kv=kv, seed=seed)
    clean = m["clean"] - 1.0  # modulation around 1
    sh = trajectory(n_frames, total, seed=seed + 7)
    rng = np.random.default_rng(seed + 11)
    _, _, k = core_fft.freq_grid(shape, pixel)
    ne = core_motion.critical_exposure(np.maximum(k, 1e-3), kv)
    fc = np.fft.fft2(clean)
    cy, cx = (shape[0] - 1) / 2, (shape[1] - 1) / 2
    yy, xx = np.indices(shape, dtype=float)
    frames, fields = [], []
    for f in range(n_frames):
        nmid = (f + 0.5) * dose_per_frame
        att = np.exp(-nmid / (2 * ne)) if damage else 1.0
        img = np.real(np.fft.ifft2(fc * att))
        th = np.deg2rad(rotation_deg) * f / max(n_frames - 1, 1)
        dy = sh[f, 0] + (np.cos(th) - 1) * (yy - cy) + np.sin(th) * (xx - cx)
        dx = sh[f, 1] + (np.cos(th) - 1) * (xx - cx) - np.sin(th) * (yy - cy)
        if rotation_deg:
            img = ndi.map_coordinates(img, [yy - dy, xx - dx], order=3, mode="wrap")
            fields.append((dy, dx))
        else:
            img = core_fft.fourier_shift(img, sh[f, 0], sh[f, 1])
        lam = np.clip(1.0 + img, 0, None) * dose_per_frame * pixel ** 2
        frames.append(rng.poisson(lam).astype(np.float32))
    return {"stack": np.array(frames), "shifts": sh, "clean": clean, "pixel": pixel, "kv": kv,
            "dose_per_frame": dose_per_frame, "rotation_deg": rotation_deg, "fields": fields, "xy": m["xy"]}
