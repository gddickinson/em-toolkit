"""Contrast transfer function (CTF): the model, its zeros, defocus/astigmatism fitting and correction.

Units: defocus in A (positive = underfocus, as in RELION/CTFFIND), Cs in mm, voltage in kV, B-factor in A^2,
spatial frequency k in 1/A.

    lambda = 12.2643 / sqrt(V (1 + 0.978466e-6 V))            relativistic electron wavelength (A, V in volts)
    chi(k) = pi lambda df k^2 - (pi/2) Cs lambda^3 k^4 + asin(A) + phase_shift
    CTF(k) = -sin(chi(k)) * exp(-B k^2 / 4)

A is the amplitude-contrast fraction (about 0.07-0.1 for cryo-EM in ice, 0.15-0.3 for negative stain). With this sign
convention the CTF is negative at low frequency, so protein (positive potential) appears dark in an underfocused
cryo-EM image.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import minimize, minimize_scalar

from . import core_fft


def wavelength(kv: float) -> float:
    """Relativistic electron wavelength in A for an accelerating voltage in kV (300 kV -> 0.01969 A)."""
    v = float(kv) * 1e3
    if v <= 0:
        raise ValueError("voltage must be positive")
    return 12.2643247 / np.sqrt(v * (1 + 0.978466e-6 * v))


def chi(k, kv=300.0, cs_mm=2.7, df=15000.0, amp=0.07, phase_shift=0.0):
    """Phase aberration (radians) including the amplitude-contrast phase asin(amp)."""
    lam = wavelength(kv)
    k = np.asarray(k, float)
    return (np.pi * lam * df * k ** 2 - 0.5 * np.pi * cs_mm * 1e7 * lam ** 3 * k ** 4
            + np.arcsin(np.clip(amp, 0, 1)) + phase_shift)


def ctf_1d(k, kv=300.0, cs_mm=2.7, df=15000.0, amp=0.07, bfactor=0.0, phase_shift=0.0):
    """CTF(k) along one direction (no astigmatism); includes the B-factor envelope exp(-B k^2/4)."""
    k = np.asarray(k, float)
    return -np.sin(chi(k, kv, cs_mm, df, amp, phase_shift)) * np.exp(-bfactor * k ** 2 / 4)


def ctf_2d(shape, pixel, kv=300.0, cs_mm=2.7, df1=15000.0, df2=None, angle_deg=0.0, amp=0.07, bfactor=0.0,
           phase_shift=0.0, shifted=False):
    """CTF on the FFT grid of an image. Astigmatism: defocus df1 along `angle_deg` (from x), df2 at 90 degrees."""
    ky, kx, k = core_fft.freq_grid(shape, pixel, shifted)
    df2 = df1 if df2 is None else df2
    th = np.arctan2(ky, kx)
    dfk = 0.5 * (df1 + df2) + 0.5 * (df1 - df2) * np.cos(2 * (th - np.deg2rad(angle_deg)))
    return -np.sin(chi(k, kv, cs_mm, dfk, amp, phase_shift)) * np.exp(-bfactor * k ** 2 / 4)


def ctf_zeros(kv=300.0, cs_mm=2.7, df=15000.0, amp=0.07, kmax=0.5, n=20000):
    """Spatial frequencies (1/A) where CTF = 0, found on a fine grid up to `kmax`."""
    k = np.linspace(kmax / n, kmax, n)  # start just above 0 (sin(chi) = 0 at k = 0 when amp = 0)
    c = np.sin(chi(k, kv, cs_mm, df, amp))
    i = np.nonzero(np.sign(c[1:]) != np.sign(c[:-1]))[0]
    # linear interpolation of each sign change
    return k[i] - c[i] * (k[i + 1] - k[i]) / (c[i + 1] - c[i])


def first_zero(kv=300.0, cs_mm=2.7, df=15000.0, amp=0.07) -> float:
    z = ctf_zeros(kv, cs_mm, df, amp)
    return float(z[0]) if len(z) else float("nan")


def subtract_background(profile: np.ndarray, window: int) -> np.ndarray:
    """Remove the smooth fall-off of a 1-D amplitude spectrum and equalise ring contrast.

    background = running mean over `window` px; the residual is divided by its running RMS so weak high-frequency
    rings count as much as strong low-frequency ones in the fit (similar in spirit to CTFFIND's box filter)."""
    p = np.asarray(profile, float)
    w = max(3, int(window))
    bg = ndi.uniform_filter1d(p, w, mode="nearest")
    s = p - bg
    rms = np.sqrt(ndi.uniform_filter1d(s ** 2, w, mode="nearest")) + 1e-12
    return s / rms


def _cc(a, b):
    a = a - a.mean()
    b = b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else 0.0


def spectrum_profile(img, pixel, tile=512):
    """(k in 1/A, background-free amplitude profile, 2-D power spectrum) from a micrograph."""
    ps = core_fft.power_spectrum(img, tile)
    amp = np.sqrt(core_fft.radial_average(ps))
    n = ps.shape[0]
    k = core_fft.radius_to_freq(np.arange(len(amp)), n, pixel)
    return k, amp, ps


def fit_defocus_1d(img, pixel, kv=300.0, cs_mm=2.7, amp=0.07, df_min=5000.0, df_max=50000.0, res_low=30.0,
                   res_high=5.0, tile=512, bg_window=None) -> dict:
    """Estimate defocus by matching the rotationally averaged Thon rings to CTF^2 (exhaustive search + refinement).

    Returns df (A), cc (correlation of data and model over the fitted band), the 1-D curves and a fit-resolution
    estimate (highest frequency up to which the local correlation stays above 0.3)."""
    k, amp_prof, ps = spectrum_profile(img, pixel, tile)
    n = ps.shape[0]
    bg_window = bg_window or max(5, n // 40)
    s = subtract_background(amp_prof, bg_window)
    lo, hi = 1.0 / res_low, 1.0 / max(res_high, 2.0 * pixel)
    band = (k >= lo) & (k <= hi)
    if band.sum() < 10:
        raise ValueError("fitting band too narrow: check pixel size and the resolution limits")

    def score(df):
        return _cc(s[band], ctf_1d(k[band], kv, cs_mm, df, amp) ** 2)
    step = 100.0
    grid = np.arange(df_min, df_max + step, step)
    sc = np.array([score(d) for d in grid])
    d0 = grid[int(np.argmax(sc))]
    r = minimize_scalar(lambda d: -score(d), bounds=(d0 - step, d0 + step), method="bounded",
                        options={"xatol": 1.0})
    df = float(r.x)
    model = ctf_1d(k, kv, cs_mm, df, amp) ** 2
    # local agreement in sliding windows: where do the rings stop matching?
    win = max(8, n // 32)
    fit_res = float("nan")
    for i in range(int(np.argmax(k >= lo)), len(k) - win, max(1, win // 4)):
        if _cc(s[i:i + win], model[i:i + win]) < 0.3:
            break
        fit_res = 1.0 / k[i + win - 1]
    return {"df": df, "cc": -float(r.fun), "k": k, "data": s, "model": model, "band": band, "ps": ps,
            "grid": grid, "grid_cc": sc, "fit_res": fit_res, "amp_profile": amp_prof}


def fit_astigmatism(img, pixel, kv=300.0, cs_mm=2.7, amp=0.07, df_start=None, df_min=5000.0, df_max=50000.0,
                    res_low=30.0, res_high=5.0, tile=256, max_astig=3000.0) -> dict:
    """Fit df1, df2 and the astigmatism angle to the 2-D Thon rings (CTFFIND-style 2-D search, then simplex).

    Starts from the 1-D estimate (the mean defocus), searches a coarse grid of astigmatism amount and angle, then
    refines all three with Nelder-Mead. Returns df1 >= df2 (A) and angle (degrees, direction of df1 from x)."""
    if df_start is None:
        df_start = fit_defocus_1d(img, pixel, kv, cs_mm, amp, df_min, df_max, res_low, res_high, tile * 2)["df"]
    ps = core_fft.power_spectrum(img, tile)
    n = ps.shape[0]
    amp2 = np.sqrt(ps)
    prof = core_fft.radial_average(amp2)
    w = max(5, n // 20)
    bg = ndi.uniform_filter1d(prof, w, mode="nearest")
    r = core_fft.radial_index(ps.shape)
    r = np.minimum(r, len(bg) - 1)
    s2 = amp2 - bg[r]
    rms = np.sqrt(ndi.uniform_filter1d(core_fft.radial_average(s2 ** 2), w, mode="nearest"))[r] + 1e-12
    s2 = s2 / rms
    ky, kx, k = core_fft.freq_grid(ps.shape, pixel, shifted=True)
    m = (k >= 1.0 / res_low) & (k <= 1.0 / max(res_high, 2.0 * pixel))
    kk, th, data = k[m], np.arctan2(ky[m], kx[m]), s2[m]
    lam = wavelength(kv)
    cs = cs_mm * 1e7
    a0 = np.arcsin(amp)

    def score(dfm, dfd, ang):
        dfk = dfm + 0.5 * dfd * np.cos(2 * (th - ang))
        c = np.sin(np.pi * lam * dfk * kk ** 2 - 0.5 * np.pi * cs * lam ** 3 * kk ** 4 + a0)
        return _cc(data, c * c)
    best = (-2.0, df_start, 0.0, 0.0)
    for dfm in df_start + np.arange(-750, 751, 250):
        for dfd in np.arange(0, max_astig + 1, 250):
            for ang in np.deg2rad(np.arange(0, 180, 10 if dfd else 180)):
                c = score(dfm, dfd, ang)
                if c > best[0]:
                    best = (c, dfm, dfd, ang)
    x0 = np.array([best[1], best[2], best[3]])
    res = minimize(lambda x: -score(x[0], x[1], x[2]), x0, method="Nelder-Mead",
                   options={"xatol": 1.0, "fatol": 1e-6,
                            "initial_simplex": np.vstack([x0, x0 + [150, 0, 0], x0 + [0, 150, 0], x0 + [0, 0, 0.15]])})
    dfm, dfd, ang = res.x
    if dfd < 0:  # df1 must be the larger defocus: swap axes
        dfd, ang = -dfd, ang + np.pi / 2
    ang = np.rad2deg(ang) % 180
    return {"df1": float(dfm + dfd / 2), "df2": float(dfm - dfd / 2), "angle": float(ang), "cc": -float(res.fun),
            "df_mean": float(dfm), "ps": ps, "data2d": np.where(m, s2, 0.0), "mask": m}


def angle_diff(a, b) -> float:
    """Smallest difference between two axis directions in degrees (axes repeat every 180)."""
    d = (a - b) % 180
    return float(min(d, 180 - d))


def correct(img, pixel, kv=300.0, cs_mm=2.7, df=15000.0, amp=0.07, method="phase_flip", snr=0.1,
            df2=None, angle_deg=0.0) -> tuple[np.ndarray, np.ndarray]:
    """CTF correction. phase_flip: F * sign(CTF); wiener: F * CTF / (CTF^2 + 1/SNR). Returns (image, filter)."""
    a = np.asarray(img, float)
    c = ctf_2d(a.shape, pixel, kv, cs_mm, df, df2, angle_deg, amp)
    if method == "phase_flip":
        h = np.sign(c)
    elif method == "wiener":
        if snr <= 0:
            raise ValueError("Wiener SNR must be positive")
        h = c / (c * c + 1.0 / snr)
    else:
        raise ValueError(f"unknown CTF correction method {method!r}")
    f = np.fft.fft2(a - a.mean())
    return np.real(np.fft.ifft2(f * h)), h
