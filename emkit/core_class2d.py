"""Reference-free 2-D classification of particle images.

1. Normalise and mask each particle; centre it by cross-correlation with the rotationally averaged total average.
2. Rotation-invariant features: polar resampling (radius x angle) and the magnitudes of the Fourier coefficients
   along the angle (a rotation only changes their phases), reduced by PCA and grouped with k-means
   (invariant classification, Schatz & van Heel 1990).
3. Multi-reference alignment (MRA): each class average becomes a reference; every particle is compared with every
   reference at all in-plane angles (fast polar cross-correlation), assigned to the best one, rotated into register
   and averaged. A few rounds sharpen the averages (Penczek et al. 1992; the hard-assignment cousin of RELION's
   maximum-likelihood 2-D classification).
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

from . import core_fft
from .core_particles import normalise


def circular_mask(size, radius, soft=2.0):
    yy, xx = np.indices((size, size)) - (size - 1) / 2
    r = np.hypot(yy, xx)
    return np.clip((radius - r) / soft + 0.5, 0, 1)


def to_polar(stack, n_r=None, n_theta=72):
    """(n, n_r, n_theta) polar resampling about the box centre (radius 1..n_r px)."""
    s = np.asarray(stack, float)
    b = s.shape[-1]
    n_r = n_r or b // 2 - 1
    r = np.arange(1, n_r + 1, dtype=float)
    th = np.arange(n_theta) * 2 * np.pi / n_theta
    c = (b - 1) / 2
    yy = c + r[:, None] * np.sin(th)[None]
    xx = c + r[:, None] * np.cos(th)[None]
    return np.array([ndi.map_coordinates(im, [yy, xx], order=1, mode="nearest") for im in s])


def invariant_features(polar, n_orders=12):
    """|FFT along angle| for angular orders 0..n_orders-1, weighted by sqrt(radius): rotation-invariant."""
    f = np.abs(np.fft.rfft(polar, axis=2))[:, :, :n_orders]
    w = np.sqrt(np.arange(1, polar.shape[1] + 1))[None, :, None]
    return (f * w).reshape(len(polar), -1)


def best_rotations(polar_p, polar_r):
    """Correlation of every particle with every reference at every angle. Returns (scores (n,K), angle index (n,K))."""
    r_w = np.arange(1, polar_p.shape[1] + 1)[None, :, None]
    pp = polar_p - polar_p.mean(axis=(1, 2), keepdims=True)
    rr = polar_r - polar_r.mean(axis=(1, 2), keepdims=True)
    fp = np.fft.fft(pp * r_w, axis=2)
    fr = np.fft.fft(rr, axis=2)
    cc = np.real(np.fft.ifft(np.einsum("nrt,krt->nkt", fp, np.conj(fr)), axis=2))
    norm = np.sqrt((pp ** 2 * r_w).sum((1, 2)))[:, None] * np.sqrt((rr ** 2 * r_w).sum((1, 2)))[None]
    idx = cc.argmax(2)
    return np.take_along_axis(cc, idx[..., None], 2)[..., 0] / np.maximum(norm, 1e-12), idx


def centre(stack, mask, max_shift=4, rounds=2):
    """Translate each particle onto the rotational average of the stack average (iterated)."""
    s = np.array(stack, float)
    for _ in range(rounds):
        avg = (s * mask).mean(0)
        ref = rot_average(avg)
        for i in range(len(s)):
            dy, dx = core_fft.cross_corr_peak(ref, s[i] * mask, max_shift=max_shift)
            s[i] = core_fft.fourier_shift(s[i], dy, dx)
    return s


def rot_average(img):
    """Rotational average of an image about its centre (a radial profile spun round)."""
    b = img.shape[0]
    yy, xx = np.indices(img.shape) - (b - 1) / 2
    r = np.rint(np.hypot(yy, xx)).astype(int)
    prof = np.bincount(r.ravel(), img.ravel()) / np.maximum(np.bincount(r.ravel()), 1)
    return prof[r]


def rotate_stack(stack, angles_deg):
    return np.array([ndi.rotate(im, a, reshape=False, order=1, mode="constant") for im, a in zip(stack, angles_deg)])


def classify(stack, n_classes=4, iterations=5, mask_radius=None, n_theta=72, n_pca=10, seed=0):
    """Returns dict(labels, averages (K, b, b), scores, angles (deg applied to each particle), features PCA (n, 2),
    history of class sizes)."""
    s = np.asarray(stack, float)
    if s.ndim != 3 or len(s) < n_classes * 2:
        raise ValueError(f"need a stack of at least {2 * n_classes} particle images (n, y, x)")
    b = s.shape[1]
    mask = circular_mask(b, mask_radius or 0.42 * b)
    s = normalise(s) * mask
    s = centre(s, mask)
    pol = to_polar(s, n_theta=n_theta)
    feats = invariant_features(pol)
    feats = (feats - feats.mean(0)) / (feats.std(0) + 1e-9)
    pcs = PCA(n_components=min(n_pca, len(s) - 1, feats.shape[1]), random_state=seed).fit_transform(feats)
    labels = KMeans(n_classes, n_init=10, random_state=seed).fit_predict(pcs)
    step = 360.0 / n_theta
    # seed references: align each class's members to its most typical member, then average
    refs = []
    for k in range(n_classes):
        idx = np.nonzero(labels == k)[0]
        if len(idx) == 0:
            idx = np.array([np.random.default_rng(seed + k).integers(len(s))])
        cen = idx[np.argmin(((pcs[idx] - pcs[idx].mean(0)) ** 2).sum(1))]
        _, ai = best_rotations(pol[idx], pol[cen][None])
        refs.append(rotate_stack(s[idx], ai[:, 0] * step).mean(0))
    refs = np.array(refs)
    history = [np.bincount(labels, minlength=n_classes).tolist()]
    angles = np.zeros(len(s))
    scores = np.zeros(len(s))
    for _ in range(iterations):
        pref = to_polar(ndi.gaussian_filter(refs, (0, 1.2, 1.2)), n_theta=n_theta)  # low-passed references
        sc, ai = best_rotations(pol, pref)
        labels = sc.argmax(1)
        scores = sc.max(1)
        angles = ai[np.arange(len(s)), labels] * step
        rot = rotate_stack(s, angles)
        new = []
        for k in range(n_classes):
            m = labels == k
            new.append(rot[m].mean(0) * mask if m.any() else refs[k])
        refs = np.array(new)
        history.append(np.bincount(labels, minlength=n_classes).tolist())
    return {"labels": labels, "averages": refs, "scores": scores, "angles": angles, "pcs": pcs[:, :2],
            "history": history, "aligned": rotate_stack(s, angles)}


def best_match_cc(avg, truth_img, n_theta=72):
    """Highest correlation of a class average with a true view over in-plane rotations (and +-2 px shifts)."""
    best = -1.0
    for a in np.arange(n_theta) * 360.0 / n_theta:
        r = ndi.rotate(truth_img, a, reshape=False, order=1)
        dy, dx = core_fft.cross_corr_peak(avg, r, max_shift=3)
        best = max(best, core_fft.correlation(avg, core_fft.fourier_shift(r, dy, dx)))
    return best
