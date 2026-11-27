"""Shared bits for tool modules: unpacking demo vs uploaded input, common parameters, display helpers."""
from __future__ import annotations

import numpy as np

from ..registry import Param


def unpack(data, key="image"):
    """(array, truth dict). Demo inputs are dicts holding the array under `key` plus ground truth; uploads are
    plain arrays (truth = {})."""
    if isinstance(data, dict):
        return np.asarray(data[key], float), data
    return np.asarray(data, float), {}


def pixel_param(default=1.5, label="Pixel size", name="pixel"):
    return Param(name, label, "float", default,
                 "Size of one image pixel at the specimen, in Angstrom (A). From the microscope magnification "
                 "(or the MRC header); every frequency and resolution below depends on it.", 0.1, 50, 0.01, unit="A/px")


def kv_param(default="300"):
    return Param("kv", "Voltage", "choice", default,
                 "Accelerating voltage. Higher voltage = shorter electron wavelength (300 kV: 0.0197 A), which "
                 "spaces the Thon rings differently.", choices=["80", "100", "120", "200", "300"], unit="kV")


def cs_param(default=2.7):
    return Param("cs", "Spherical aberration (Cs)", "float", default,
                 "Spherical aberration constant of the objective lens (2.7 mm on many Titan Krios/Glacios "
                 "microscopes, 0.01 mm with a Cs corrector).", 0.0, 10.0, 0.01, unit="mm")


def amp_param(default=0.07):
    return Param("amp", "Amplitude contrast", "float", default,
                 "Fraction of contrast from electrons scattered out of the aperture rather than phase shifts: "
                 "about 0.07-0.1 for frozen-hydrated samples, 0.15-0.3 for negative stain.", 0.0, 0.5, 0.01)


def crop_center(img, n):
    """Central n x n crop (or the whole image if smaller)."""
    h, w = img.shape[:2]
    n = min(n, h, w)
    y0, x0 = (h - n) // 2, (w - n) // 2
    return img[y0:y0 + n, x0:x0 + n]


def log_spectrum(ps):
    """log10 of a power spectrum with the DC peak suppressed, for display."""
    p = np.array(ps, float)
    c = (p.shape[0] // 2, p.shape[1] // 2)
    p[c] = np.median(p)
    return np.log10(p + p[p > 0].min() if (p > 0).any() else p + 1)


def split_view(left, right):
    """Left half of one centred spectrum next to the right half of another (CTFFIND-style data | model view)."""
    a, b = np.asarray(left, float), np.asarray(right, float)
    za = (a - a.mean()) / (a.std() or 1)
    zb = (b - b.mean()) / (b.std() or 1)
    out = za.copy()
    out[:, a.shape[1] // 2:] = zb[:, a.shape[1] // 2:]
    return out


def stats_row(x):
    x = np.asarray(x, float)
    return (len(x), float(np.mean(x)) if len(x) else float("nan"), float(np.std(x)) if len(x) else float("nan"))
