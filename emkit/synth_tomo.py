"""Tomography phantoms and tilt series with known answers (seeded).

`cell_slab()` builds a thin (z, y, x) slab of 'cellular' density: membrane vesicles (hollow shells), a filament,
ribosome-sized dense blobs and gold fiducial beads. `tilt_series()` projects it over a tilt range with the
core_tomo projector, optionally adds random per-tilt shifts (what fiducial alignment must recover) and records
electron counts I = dose * exp(-c * projected density) with Poisson noise (dense = dark, as in a real tilt image).
"""
from __future__ import annotations

import numpy as np

from . import core_tomo


def _ball(shape, centre, r, shell=None):
    zz, yy, xx = np.ogrid[: shape[0], : shape[1], : shape[2]]
    d = np.sqrt((zz - centre[2]) ** 2 + (yy - centre[1]) ** 2 + (xx - centre[0]) ** 2)
    if shell:
        return np.clip(shell / 2 + 0.5 - np.abs(d - r), 0, 1)
    return np.clip(r + 0.5 - d, 0, 1)


def cell_slab(shape=(40, 64, 128), n_vesicles=3, n_blobs=14, n_beads=8, seed=0) -> dict:
    """Returns dict(volume, beads (n, 3) x, y, z voxel positions, blobs (n, 3))."""
    rng = np.random.default_rng(seed)
    nz, ny, nx = shape
    vol = np.zeros(shape, np.float32)
    for _ in range(n_vesicles):
        r = rng.uniform(8, 13)
        c = (rng.uniform(r + 2, nx - r - 2), rng.uniform(r + 2, ny - r - 2), rng.uniform(r + 1, nz - r - 1)
             if nz > 2 * r + 2 else nz / 2)
        vol += 0.8 * _ball(shape, c, r, shell=2.0)
    # filament: a rod running diagonally in x-y at mid-depth
    zz, yy, xx = np.indices(shape, dtype=float)
    p0, d = np.array([5.0, 8.0, nz / 2 + 3]), np.array([1.0, 0.45, 0.0])
    d /= np.linalg.norm(d)
    rel = np.stack([xx - p0[0], yy - p0[1], zz - p0[2]], -1)
    along = rel @ d
    perp = np.linalg.norm(rel - along[..., None] * d, axis=-1)
    vol += 0.6 * np.clip(2.5 - perp, 0, 1) * (along > 0) * (along < nx)
    blobs = np.column_stack([rng.uniform(6, nx - 6, n_blobs), rng.uniform(6, ny - 6, n_blobs),
                             rng.uniform(6, nz - 6, n_blobs)])
    for c in blobs:
        vol += 1.0 * _ball(shape, c, 3.0)
    beads = np.column_stack([rng.uniform(10, nx - 10, n_beads), rng.uniform(8, ny - 8, n_beads),
                             rng.choice([3.0, nz - 4.0], n_beads)])  # gold on the two slab surfaces
    for c in beads:
        vol += 4.0 * _ball(shape, c, 2.0)
    return {"volume": vol, "beads": beads, "blobs": blobs}


def tilt_series(vol, angles_deg, dose_per_tilt=60.0, contrast=0.06, shift_sd=0.0, seed=0) -> dict:
    """Projections of `vol` at `angles_deg` as electron counts (or exact density when dose_per_tilt <= 0).
    `shift_sd` (px) adds random per-tilt shifts (dx, dy), zero at the zero tilt. Returns dict(tilts, density,
    shifts, angles)."""
    rng = np.random.default_rng(seed)
    dens = core_tomo.project_volume(vol, angles_deg)
    shifts = rng.normal(0, shift_sd, (len(angles_deg), 2)) if shift_sd else np.zeros((len(angles_deg), 2))
    shifts[int(np.argmin(np.abs(angles_deg)))] = 0.0
    if shift_sd:
        from scipy import ndimage as ndi
        dens_s = np.array([ndi.shift(p, (dy, dx), order=1, mode="nearest") for p, (dx, dy) in zip(dens, shifts)])
    else:
        dens_s = dens
    if dose_per_tilt and dose_per_tilt > 0:
        tilts = rng.poisson(dose_per_tilt * np.exp(-contrast * dens_s)).astype(np.float32)
    else:
        tilts = dens_s.astype(np.float32)
    return {"tilts": tilts, "density": dens, "shifts": shifts, "angles": np.asarray(angles_deg, float)}
