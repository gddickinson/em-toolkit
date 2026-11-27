"""Electron tomography: tilt-series projection, weighted back-projection (WBP), SIRT and fiducial alignment.

Geometry: single-axis tilt about the y axis. A volume (z, y, x) splits into independent x-z slices, one per y, and
a tilt image at angle theta records, for every slice, the line integrals along the tilted beam:
    u = x cos(theta) + z sin(theta)        (u = detector coordinate; x, z relative to the slice centre)
`projector()` builds that as a sparse matrix A (pixel-driven, linear interpolation), so projection is A @ slices,
back-projection is A.T @ projections, and all y slices are reconstructed at once as matrix columns.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse
from skimage.feature import peak_local_max
from scipy import ndimage as ndi


def projector(nx, nz, angles_deg, n_det=None):
    """Sparse (n_angles * n_det, nz * nx) projection matrix for x-z slices of size (nz, nx)."""
    n_det = n_det or nx
    zz, xx = np.indices((nz, nx), dtype=float)
    xc, zc = xx.ravel() - (nx - 1) / 2, zz.ravel() - (nz - 1) / 2
    rows, cols, vals = [], [], []
    pix = np.arange(nz * nx)
    for i, a in enumerate(np.deg2rad(angles_deg)):
        u = xc * np.cos(a) + zc * np.sin(a) + (n_det - 1) / 2
        u0 = np.floor(u).astype(int)
        f = u - u0
        for off, w in ((0, 1 - f), (1, f)):
            j = u0 + off
            ok = (j >= 0) & (j < n_det) & (w > 0)
            rows.append(i * n_det + j[ok])
            cols.append(pix[ok])
            vals.append(w[ok])
    return sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                             shape=(len(angles_deg) * n_det, nz * nx))


def _slices(vol):
    nz, ny, nx = vol.shape
    return vol.transpose(0, 2, 1).reshape(nz * nx, ny)


def _volume(cols, nz, nx):
    return cols.reshape(nz, nx, -1).transpose(0, 2, 1)


def project_volume(vol, angles_deg, A=None):
    """Tilt series (n_angles, y, x) of a (z, y, x) volume (line integrals of density)."""
    nz, ny, nx = vol.shape
    A = projector(nx, nz, angles_deg) if A is None else A
    p = A @ _slices(np.asarray(vol, float))
    return p.reshape(len(angles_deg), nx, ny).transpose(0, 2, 1)


def ramp_filter(tilts, cutoff=0.5, apodise="hamming"):
    """R-weighting along x for every tilt image: |k| up to `cutoff` (cycles/px, 0.5 = Nyquist) with an apodisation
    so the sharp edge does not ring."""
    t = np.asarray(tilts, float)
    nx = t.shape[-1]
    pad = 2 * nx
    k = np.abs(np.fft.fftfreq(pad))
    h = k.copy()
    h[0] = 0.25 / pad  # small DC term keeps the mean level
    if apodise == "hamming":
        h *= np.where(k <= cutoff, 0.54 + 0.46 * np.cos(np.pi * k / max(cutoff, 1e-6)), 0)
    else:
        h *= k <= cutoff
    f = np.fft.fft(t - t.mean(axis=-1, keepdims=True), n=pad, axis=-1) * h
    return np.real(np.fft.ifft(f, axis=-1))[..., :nx]


def wbp(tilts, angles_deg, nz, cutoff=0.5, A=None):
    """Weighted back-projection: ramp-filter each tilt along x, then smear back along the beam directions."""
    t = np.asarray(tilts, float)
    na, ny, nx = t.shape
    A = projector(nx, nz, angles_deg) if A is None else A
    filt = ramp_filter(t, cutoff)
    rec = A.T @ filt.transpose(0, 2, 1).reshape(na * nx, ny)
    step = np.deg2rad(np.abs(np.diff(angles_deg)).mean()) if na > 1 else 1.0
    return _volume(rec * step, nz, nx)


def sirt(tilts, angles_deg, nz, iterations=30, relax=1.0, nonneg=False, A=None):
    """Simultaneous iterative reconstruction: x <- x + relax * C A^T R (b - A x), with R, C the inverse row and
    column sums of A. Converges towards a least-squares solution; stopping early acts as a regulariser."""
    t = np.asarray(tilts, float)
    na, ny, nx = t.shape
    A = projector(nx, nz, angles_deg) if A is None else A
    b = t.transpose(0, 2, 1).reshape(na * nx, ny)
    rinv = 1.0 / np.maximum(np.asarray(A.sum(1)).ravel(), 1e-9)
    cinv = 1.0 / np.maximum(np.asarray(A.sum(0)).ravel(), 1e-9)
    x = np.zeros((A.shape[1], ny))
    for _ in range(iterations):
        x += relax * cinv[:, None] * (A.T @ (rinv[:, None] * (b - A @ x)))
        if nonneg:
            np.maximum(x, 0, out=x)
    return _volume(x, nz, nx)


def to_density(counts, smooth=2.0, q=95.0):
    """Electron counts (dense = dark) -> projected density ln(I0 / I), per tilt image. I0 (the unscattered beam)
    is estimated as the `q`th percentile of the smoothed image, so empty areas come out near zero."""
    c = np.maximum(np.asarray(counts, float), 0.5)
    i0 = np.array([np.percentile(ndi.gaussian_filter(im, smooth), q) for im in c])[:, None, None]
    return np.log(i0) - np.log(c)


def elongation_factor(max_tilt_deg):
    """Radermacher (1988) elongation along z for a +-alpha single-axis tilt range:
    e = sqrt((a + sin a cos a) / (a - sin a cos a))."""
    a = np.deg2rad(max_tilt_deg)
    return float(np.sqrt((a + np.sin(a) * np.cos(a)) / (a - np.sin(a) * np.cos(a))))


def detect_beads(img, sigma=1.5, n_max=30, min_dist=6, threshold=None):
    """Bright (dense) blobs in a projected-density image: smoothed local maxima, strongest first. (n, 2) x, y."""
    s = ndi.gaussian_filter(np.asarray(img, float), sigma)
    s = s - ndi.uniform_filter(s, 6 * sigma + 1)
    if threshold is None:
        threshold = np.median(s) + 6 * 1.4826 * np.median(np.abs(s - np.median(s)))
    pk = peak_local_max(s, min_distance=int(min_dist), threshold_abs=threshold, num_peaks=n_max, exclude_border=3)
    return pk[:, ::-1].astype(float)


def track_beads(tilts, angles_deg, search=12.0, sigma=1.5, n_max=30):
    """Follow beads from the zero-tilt image outwards. Returns (n_tilts, n_beads, 2) x, y with NaN where lost."""
    t = np.asarray(tilts, float)
    i0 = int(np.argmin(np.abs(angles_deg)))
    det = [detect_beads(im, sigma, n_max) for im in t]
    nb = len(det[i0])
    track = np.full((len(t), nb, 2), np.nan)
    track[i0] = det[i0]
    for order in (range(i0 + 1, len(t)), range(i0 - 1, -1, -1)):
        last = det[i0].copy()  # predicted position of every bead (last seen, moved with the global offset)
        for i in order:
            d = det[i]
            if len(d) == 0:
                continue
            # global offset between neighbouring tilts: median displacement to the nearest detection
            dist = np.linalg.norm(last[:, None] - d[None], axis=2)
            nn = dist.argmin(1)
            close = dist[np.arange(nb), nn] < search
            off = np.median(d[nn[close]] - last[close], axis=0) if close.any() else np.zeros(2)
            q = last + off
            dist = np.linalg.norm(q[:, None] - d[None], axis=2)
            for bead in range(nb):
                j = int(dist[bead].argmin())
                if dist[bead, j] < search / 3 and int(dist[:, j].argmin()) == bead:  # mutual nearest neighbours
                    track[i, bead] = d[j]
                    last[bead] = d[j]
                else:
                    last[bead] = q[bead]
    return track


def _solve_once(track, angles_deg, shape):
    """Least-squares fit of bead 3-D positions and per-tilt shifts to the tracked positions:
        u_ij = X_j cos(t_i) + Z_j sin(t_i) + dx_i,   v_ij = Y_j + dy_i   (dx = dy = 0 at the zero tilt).
    Returns dict(shifts (n_tilts, 2) dx, dy; beads (n, 3) X, Y, Z; residual RMS px; n_obs)."""
    nt, nb, _ = track.shape
    h, w = shape
    th = np.deg2rad(angles_deg)
    i0 = int(np.argmin(np.abs(angles_deg)))
    # unknowns: X(nb) Z(nb) dx(nt) for u; Y(nb) dy(nt) for v (two independent linear problems)
    rows_u, rows_v, bu, bv, obs = [], [], [], [], []
    for i in range(nt):
        for j in range(nb):
            if not np.isfinite(track[i, j, 0]):
                continue
            ru = np.zeros(2 * nb + nt)
            ru[j], ru[nb + j], ru[2 * nb + i] = np.cos(th[i]), np.sin(th[i]), 1.0
            obs.append((i, j))
            rows_u.append(ru)
            bu.append(track[i, j, 0] - (w - 1) / 2)
            rv = np.zeros(nb + nt)
            rv[j], rv[nb + i] = 1.0, 1.0
            rows_v.append(rv)
            bv.append(track[i, j, 1] - (h - 1) / 2)
    if len(bu) < 2 * nb + nt:
        raise ValueError("too few tracked bead positions to solve the alignment")
    gu = np.zeros(2 * nb + nt)
    gu[2 * nb + i0] = 1.0
    gv = np.zeros(nb + nt)
    gv[nb + i0] = 1.0
    au, av = np.vstack(rows_u + [gu * 100]), np.vstack(rows_v + [gv * 100])
    xu = np.linalg.lstsq(au, np.array(bu + [0.0]), rcond=None)[0]
    xv = np.linalg.lstsq(av, np.array(bv + [0.0]), rcond=None)[0]
    ru, rv = au[:-1] @ xu - bu, av[:-1] @ xv - bv
    res = np.concatenate([ru, rv])
    return {"obs_resid": np.hypot(ru, rv), "obs_index": obs, "shifts": np.column_stack([xu[2 * nb:], xv[nb:]]),
            "beads": np.column_stack([xu[:nb], xv[:nb], xu[nb:2 * nb]]),
            "rms": float(np.sqrt(np.mean(res ** 2) * 2)), "n_obs": len(bu)}


def solve_alignment(track, angles_deg, shape, rounds=3, cut=3.0):
    """Least-squares fit of bead 3-D positions and per-tilt shifts to the tracked positions:
        u_ij = X_j cos(t_i) + Z_j sin(t_i) + dx_i,   v_ij = Y_j + dy_i   (dx = dy = 0 at the zero tilt).
    Mis-tracked points are removed (residual > `cut` x the median residual, at least 1.5 px) and the fit repeated.
    Returns dict(shifts (n_tilts, 2) dx, dy; beads (n, 3) X, Y, Z; residual RMS px; n_obs; n_rejected)."""
    tr = np.array(track, float)
    rejected = 0
    for _ in range(rounds):
        sol = _solve_once(tr, angles_deg, shape)
        lim = max(cut * np.median(sol["obs_resid"]), 1.5)
        bad = sol["obs_resid"] > lim
        if not bad.any():
            break
        for (i, j) in np.array(sol["obs_index"])[bad]:
            tr[i, j] = np.nan
        rejected += int(bad.sum())
    sol = _solve_once(tr, angles_deg, shape)
    sol["n_rejected"] = rejected
    sol["track"] = tr
    return sol


def apply_alignment(tilts, shifts):
    """Undo per-tilt shifts (dx, dy) with sub-pixel interpolation."""
    return np.array([ndi.shift(im, (-dy, -dx), order=1, mode="nearest") for im, (dx, dy) in zip(tilts, shifts)])


def remove_gauge(shift_err, angles_deg):
    """Remove the part of a dx error that only moves the reconstructed volume (a sin t + b (cos t - 1)), which
    fiducial alignment cannot (and need not) determine. Returns the residual dx error."""
    th = np.deg2rad(angles_deg)
    g = np.column_stack([np.sin(th), np.cos(th) - 1])
    coef = np.linalg.lstsq(g, shift_err, rcond=None)[0]
    return shift_err - g @ coef


def shifted_correlation(rec, truth, max_shift=8):
    """Correlation with the truth after the best integer 3-D translation (within `max_shift` voxels)."""
    a = np.asarray(rec, float) - np.mean(rec)
    b = np.asarray(truth, float) - np.mean(truth)
    cc = np.real(np.fft.ifftn(np.fft.fftn(a) * np.conj(np.fft.fftn(b))))
    grids = np.meshgrid(*[np.minimum(np.arange(n), n - np.arange(n)) for n in a.shape], indexing="ij")
    cc[np.sqrt(sum(g ** 2 for g in grids)) > max_shift] = -np.inf
    sh = np.unravel_index(np.argmax(cc), cc.shape)
    a2 = np.roll(a, [-s for s in sh], axis=tuple(range(a.ndim)))
    return float((a2 * b).sum() / np.sqrt((a2 ** 2).sum() * (b ** 2).sum()))


def predict_tracks(sol, angles_deg, shape):
    """Where each fitted bead should appear in every tilt: (n_tilts, n_beads, 2) x, y."""
    h, w = shape
    th = np.deg2rad(angles_deg)[:, None]
    X, Y, Z = sol["beads"].T
    u = X[None] * np.cos(th) + Z[None] * np.sin(th) + sol["shifts"][:, :1] + (w - 1) / 2
    v = np.broadcast_to(Y[None] + sol["shifts"][:, 1:] + (h - 1) / 2, u.shape)
    return np.stack([u, v], -1)


def align_tilt_series(dens, angles_deg, search=12.0, sigma=1.5, n_max=30, min_obs=3, radius=2.5):
    """Track beads, fit the alignment, then use the fitted 3-D bead model to re-find beads in every tilt (fills gaps
    and fixes tilts the first tracking lost) and fit again. Tilts still seen by fewer than `min_obs` beads get
    shifts interpolated from their neighbours (flagged in `poor`)."""
    d = np.asarray(dens, float)
    ang = np.asarray(angles_deg, float)
    sol = solve_alignment(track_beads(d, ang, search, sigma, n_max), ang, d.shape[1:])
    det = [detect_beads(im, sigma, n_max) for im in d]
    for _ in range(2):
        nobs = np.isfinite(sol["track"][..., 0]).sum(1)
        good = nobs >= min_obs
        if good.sum() >= 2:
            for ax in range(2):
                sol["shifts"][~good, ax] = np.interp(ang[~good], ang[good], sol["shifts"][good, ax])
        pred = predict_tracks(sol, ang, d.shape[1:])
        tr = np.full_like(pred, np.nan)
        for i, dd in enumerate(det):
            if len(dd) == 0:
                continue
            dist = np.linalg.norm(pred[i][:, None] - dd[None], axis=2)
            for b in range(len(pred[i])):
                j = int(dist[b].argmin())
                if dist[b, j] < radius and int(dist[:, j].argmin()) == b:
                    tr[i, b] = dd[j]
        sol = solve_alignment(tr, ang, d.shape[1:])
    nobs = np.isfinite(sol["track"][..., 0]).sum(1)
    poor = nobs < min_obs
    if poor.any() and (~poor).sum() >= 2:
        for ax in range(2):
            sol["shifts"][poor, ax] = np.interp(ang[poor], ang[~poor], sol["shifts"][~poor, ax])
    sol["poor"] = poor
    sol["n_per_tilt"] = nobs
    return sol
