"""Image basics: power spectrum with radial average, band-pass filtering, denoising (Gaussian / Wiener / NLM)."""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from skimage.restoration import denoise_nl_means

from .. import core_ctf, core_fft, synth_micro
from ..registry import Param, Tool, register
from ..results import Result
from ._common import crop_center, log_spectrum, pixel_param, unpack

AREA = "Image basics"


# ---------------------------------------------------------------- power spectrum
def thon_minima(k, profile, bg_window, kmin):
    """Spatial frequencies of local minima of the background-subtracted amplitude profile (beyond kmin)."""
    s = ndi.gaussian_filter1d(core_ctf.subtract_background(profile, bg_window), 1.0)
    i = np.nonzero((s[1:-1] < s[:-2]) & (s[1:-1] < s[2:]) & (s[1:-1] < -1.0) & (k[1:-1] > kmin))[0] + 1
    return k[i]


def _ps_demo():
    return synth_micro.cryo_micrograph((1024, 1024), 1.5, 40, df1=15000.0, dose=40.0, seed=2)


def _ps_run(data, pixel, tile):
    img, truth = unpack(data)
    if truth:
        pixel = truth["pixel"]
    tile = int(tile)
    ps = core_fft.power_spectrum(img, tile)
    amp = np.sqrt(core_fft.radial_average(ps))
    n = ps.shape[0]
    k = core_fft.radius_to_freq(np.arange(len(amp)), n, pixel)
    res = Result(title="Power spectrum")
    res.metric("Nyquist resolution", 2 * pixel, "A", "Finest detail the pixel size can record: 2 x pixel size.")
    n_tiles = max(1, ((img.shape[0] - tile) // (tile // 2) + 1) * ((img.shape[1] - tile) // (tile // 2) + 1))
    res.metric("Tiles averaged", n_tiles,
               help="Overlapping tiles whose spectra were averaged (Welch's method): more tiles = less noisy rings.")
    mins = thon_minima(k, amp, max(5, n // 40), 1 / 40)
    if len(mins):
        res.metric("First Thon ring minimum", 1 / mins[0], "A", "Resolution of the first dark ring in the "
                   "rotational average: where the CTF first crosses zero.")
    series = [{"name": "log amplitude (rotational average)", "x": k[1:], "y": np.log10(amp[1:] + 1e-12),
               "kind": "line"}]
    if truth:
        z = core_ctf.ctf_zeros(truth["kv"], truth["cs"], truth["df1"], truth["amp"], kmax=k[-1])
        m = min(4, len(z), len(mins))
        if m:
            err = [np.min(np.abs(mins - zz)) / zz for zz in z[:m]]
            res.metric("Ring minima vs true CTF zeros", 100 * float(np.mean(err)), "%",
                       f"Mean relative position error of the first {m} measured minima against the CTF zeros of the "
                       "simulated microscope (defocus {:.2f} um).".format(truth["df1"] / 1e4))
        lo = np.log10(amp[1:] + 1e-12)
        model = core_ctf.ctf_1d(k[1:], truth["kv"], truth["cs"], truth["df1"], truth["amp"]) ** 2
        series.append({"name": "true CTF^2 (scaled, offset)", "x": k[1:], "kind": "line",
                       "y": lo.min() - 0.3 + 0.25 * (lo.max() - lo.min()) * model})
    res.image("Power spectrum (log)", crop_center(log_spectrum(ps), 512), "Centre = zero frequency; edge = Nyquist. "
              "The concentric Thon rings come from the CTF.", cmap="gray")
    res.image("Micrograph", core_fft.display(img), "Input image (binned for display).")
    res.plot("Rotational average", series, "spatial frequency (1/A)", "log10 amplitude",
             "Dips are the Thon ring minima (CTF zeros); the overall fall-off is the envelope plus detector MTF.")
    res.table("Thon ring minima", ["k (1/A)", "resolution (A)"], [(round(x, 5), round(1 / x, 2)) for x in mins[:12]])
    res.note("Read a power spectrum from the centre out: rings visible to the edge mean the image holds detail to "
             "high resolution; rings that fade early or are elliptical point to drift, thick ice or astigmatism.")
    return res


register(Tool(
    id="power_spectrum", title="Power spectrum and rotational average", area=AREA, level="routine",
    summary="Fourier power spectrum of a micrograph (tile-averaged) with its rotational average and Thon ring minima.",
    help="""**What it does.** Computes the power spectrum |FFT|^2 of the image, averaged over overlapping tiles,
shows it on a log scale and plots its rotational average against spatial frequency (1/A). Local minima of the
background-subtracted average are listed as Thon ring zeros.

**When to use it.** The first look at any micrograph: are there Thon rings, how far out do they go, are they round
(no astigmatism) and are they sharp (no drift)? Also to check the pixel size (lattice spots) and the Nyquist limit.

**How it works.** Each tile is mean-subtracted, edge-tapered (to suppress the bright 'cross' from image edges) and
Fourier transformed; the squared magnitudes are averaged (Welch's method). Spatial frequency k = r / (N x pixel)
for radius r pixels in an N-pixel spectrum; resolution d = 1/k. Nyquist = 1 / (2 x pixel).

**Pitfalls.** Small tiles give smooth but coarsely sampled spectra: at high defocus the rings get closer together
than the sampling and vanish (aliasing). Large tiles show fine rings but are noisy. Ice crystals give sharp spots or
rings at 3.7 A that are not Thon rings.

**On the demo data.** A simulated 300 kV cryo-EM micrograph (1.5 A/px, 1.5 um underfocus); the measured ring minima
are compared with the zeros of the CTF used to make it.""",
    input_kind="image", run=_ps_run, demo=_ps_demo,
    input_help="One micrograph: MRC (.mrc), TIFF or PNG. A motion-corrected sum works best.",
    params=[pixel_param(1.5),
            Param("tile", "Tile size", "choice", "512", "Side of the square tiles whose spectra are averaged. "
                  "Smaller = smoother but coarser; must not exceed the image.", choices=["128", "256", "512", "1024"],
                  unit="px")],
    references=["Thon F. (1966) Zur Defokussierungsabhaengigkeit des Phasenkontrastes bei der "
                "elektronenmikroskopischen Abbildung. Z Naturforsch A 21:476-478.",
                "Welch P.D. (1967) The use of fast Fourier transform for the estimation of power spectra. IEEE Trans "
                "Audio Electroacoust 15:70-73."],
    tags=["FFT", "Thon rings", "Nyquist"],
))


# ---------------------------------------------------------------- band-pass
def _bp_demo():
    return synth_micro.cryo_micrograph((512, 512), 1.5, 14, df1=20000.0, dose=25.0, seed=5)


def _bp_run(data, pixel, low_res, high_res, kind):
    img, truth = unpack(data)
    if truth:
        pixel = truth["pixel"]
    if high_res and high_res < 2 * pixel:
        raise ValueError(f"high-resolution cut-off {high_res} A is finer than Nyquist ({2 * pixel:.2f} A)")
    out, h = core_fft.bandpass(img, pixel, low_res, high_res, kind)
    res = Result(title="Band-pass filter")
    _, _, k = core_fft.freq_grid(img.shape, pixel)
    kk = np.linspace(0, 0.5 / pixel, 200)
    curve = np.ones_like(kk)
    if high_res:
        curve *= core_fft.lowpass_filter(kk, high_res, kind)
    if low_res:
        curve *= 1 - core_fft.lowpass_filter(kk, low_res, kind)
    if truth:
        ref = truth["clean"]
        res.metric("Correlation with noise-free image (before)", core_fft.correlation(img, ref),
                   help="Pearson correlation between the input and the noise-free simulated image.")
        res.metric("Correlation with noise-free image (after)", core_fft.correlation(out, ref),
                   help="The same after filtering: higher means the filter removed more noise than signal.")
    res.image("Input", img, "Raw micrograph.")
    res.image("Filtered", out, f"Kept detail between {low_res or 'inf'} A and {high_res or 2 * pixel:.1f} A.")
    res.plot("Filter transfer function", [{"name": "gain", "x": kk, "y": curve, "kind": "line"}],
             "spatial frequency (1/A)", "gain",
             "1 = passed unchanged, 0 = removed; the cut-offs are where the gain is 0.5.")
    res.note("Low-pass filtering to 15-20 A makes particles easy to see by eye and is what most pickers do first; it "
             "also removes the high-resolution signal, so never refine or measure resolution on filtered images.")
    return res


register(Tool(
    id="bandpass", title="Band-pass / low-pass filter", area=AREA, level="routine",
    summary="Remove fine noise (low-pass) and slow gradients (high-pass) with smooth Fourier filters set in Angstrom.",
    help="""**What it does.** Multiplies the image's Fourier transform by a smooth filter that keeps detail between two
resolutions and transforms back.

**When to use it.** Seeing particles in a noisy micrograph, preparing images for picking, removing uneven
illumination or ice-thickness gradients (high-pass).

**How it works.** Gaussian low-pass: H(k) = exp(-k^2 / (2 s^2)) with s chosen so H = 0.5 at k = 1/high_res.
The high-pass is 1 minus a low-pass at 1/low_res. Butterworth: H = 1 / (1 + (k/kc)^(2n)), sharper but rings more.

**Pitfalls.** Filters change what you see, not what is in the data: a 20 A low-pass hides the high-resolution
information. Sharp cut-offs produce ripples (ringing) around edges.

**On the demo data.** A low-dose simulated micrograph; the filtered image correlates much better with the
noise-free image because most of the high-frequency content was shot noise.""",
    input_kind="image", run=_bp_run, demo=_bp_demo,
    input_help="One micrograph or image: MRC, TIFF or PNG.",
    params=[pixel_param(1.5),
            Param("low_res", "Remove slower than", "float", 300.0, "High-pass cut-off: variations broader than this "
                  "(uneven illumination, ice gradients) are removed. 0 = keep everything slow.", 0, 10000, 10,
                  unit="A"),
            Param("high_res", "Remove finer than", "float", 15.0, "Low-pass cut-off: detail finer than this (mostly "
                  "noise in a raw micrograph) is removed. 0 = keep up to Nyquist.", 0, 1000, 0.5, unit="A"),
            Param("kind", "Filter shape", "choice", "gaussian", "Gaussian: smooth, no ringing. Butterworth: sharper "
                  "edge in frequency, slight ringing.", choices=["gaussian", "butterworth"])],
    references=["Frank J. (2006) Three-Dimensional Electron Microscopy of Macromolecular Assemblies, 2nd ed. Oxford "
                "University Press (ch. 2-3: image processing basics)."],
    tags=["low-pass", "high-pass", "filter"],
))


# ---------------------------------------------------------------- denoising
def wiener_denoise(img):
    """Radially symmetric Wiener filter W = S / (S + N): noise power N from the flat high-frequency plateau
    (white shot noise), signal S = measured power - N. Returns (image, k_px, W profile)."""
    a = np.asarray(img, float)
    f = np.fft.fft2(a - a.mean())
    ps = np.fft.fftshift(np.abs(f) ** 2)
    prof = core_fft.radial_average(ps)
    r = np.arange(len(prof))
    noise = np.median(prof[int(0.8 * len(prof)):])
    sig = ndi.uniform_filter1d(np.clip(prof - noise, 0, None), 3)
    w = sig / (sig + noise)
    ri = np.minimum(core_fft.radial_index(a.shape), len(w) - 1)
    wm = np.fft.ifftshift(w[ri])
    return np.real(np.fft.ifft2(f * wm)) + a.mean(), r / a.shape[0], w


def denoise(img, method, sigma=1.5):
    a = np.asarray(img, float)
    if method == "gaussian":
        return ndi.gaussian_filter(a, sigma)
    if method == "wiener":
        return wiener_denoise(a)[0]
    if method == "nl_means":
        z = (a - a.mean()) / (a.std() or 1)
        d = (z[:, 1:] - z[:, :-1]).ravel()  # neighbour differences: mostly noise in a low-dose image
        s = float(1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2))
        out = denoise_nl_means(z, h=0.8 * s, sigma=s, patch_size=5, patch_distance=6, fast_mode=True)
        return out * a.std() + a.mean()
    raise ValueError(f"unknown method {method!r}")


def _dn_demo():
    return synth_micro.cryo_micrograph((384, 384), 2.0, 9, df1=25000.0, dose=12.0, contrast=0.02, seed=8)


def _dn_run(data, method, sigma):
    img, truth = unpack(data)
    res = Result(title="Denoising")
    rows = []
    shown = None
    for m in ("gaussian", "wiener", "nl_means"):
        out = denoise(img, m, sigma)
        if m == method:
            shown = out
        rows.append([m, round(core_fft.correlation(out, truth["clean"]), 4) if truth else None])
    if truth:
        res.metric("Correlation with truth (raw)", core_fft.correlation(img, truth["clean"]),
                   help="Correlation between the noisy input and the noise-free simulated image.")
        res.metric(f"Correlation with truth ({method})", rows[[r[0] for r in rows].index(method)][1],
                   help="The same after denoising with the chosen method.")
    _, kpx, w = wiener_denoise(img)
    res.image("Input", img, "Noisy low-dose image.")
    res.image(f"Denoised ({method})", shown, "Same contrast scaling rules (0.5-99.5 percentile).")
    res.table("All methods", ["method", "correlation with noise-free image"], rows,
              "Measured on this input; without ground truth the column is empty.")
    res.plot("Wiener filter estimated from the image", [{"name": "W(k)", "x": kpx, "y": w, "kind": "line"}],
             "spatial frequency (cycles/px)", "gain",
             "W = S/(S+N): near 1 where signal dominates, near 0 where noise does.")
    res.note("Denoised images are for looking and picking. Use the raw (or only CTF-corrected) data for 2-D "
             "classification and reconstruction: denoisers can invent texture and bias the statistics.")
    return res


register(Tool(
    id="denoise", title="Denoising (Gaussian, Wiener, non-local means)", area=AREA, level="routine",
    summary="Reduce shot noise in low-dose images and compare three classic denoisers against the noise-free truth.",
    help="""**What it does.** Applies a Gaussian blur, a Wiener filter estimated from the image's own spectrum, or
non-local means (NLM), and reports how close each result is to the noise-free image (demo).

**When to use it.** Making low-dose micrographs or tomograms readable for picking, annotation and figures.

**How it works.** Gaussian: weighted local average (sigma in pixels). Wiener: per spatial frequency,
W(k) = S(k) / (S(k) + N(k)); the noise power N is the flat high-frequency floor (shot noise is white) and
S = measured power - N. NLM: each pixel becomes an average of pixels whose surrounding 5 x 5 patches look alike.

**Pitfalls.** All three blur fine detail; NLM can create patchy textures at very low dose. The Wiener noise estimate
assumes the highest frequencies hold only noise, which is wrong for over-sampled, high-SNR images. Modern
learned denoisers (Noise2Noise-style, e.g. Topaz-Denoise, cryo-CARE) do better but need training.

**On the demo data.** A 12 e/A^2 simulated micrograph; the table lists the correlation of each method's output
with the noise-free image.""",
    input_kind="image", run=_dn_run, demo=_dn_demo,
    input_help="One image: MRC, TIFF or PNG (micrograph or a tomogram slice).",
    params=[Param("method", "Method shown", "choice", "wiener", "Which denoiser's output to display (all three are "
                  "scored in the table).", choices=["gaussian", "wiener", "nl_means"]),
            Param("sigma", "Gaussian sigma", "float", 1.5, "Width of the Gaussian blur in pixels (only for the "
                  "gaussian method). About the size of the smallest feature you care about / 2.", 0.3, 20, 0.1,
                  unit="px")],
    references=["Wiener N. (1949) Extrapolation, Interpolation, and Smoothing of Stationary Time Series. MIT Press.",
                "Buades A., Coll B., Morel J.-M. (2005) A non-local algorithm for image denoising. CVPR 2:60-65.",
                "Bepler T., Kelley K., Noble A.J., Berger B. (2020) Topaz-Denoise: general deep denoising models for "
                "cryoEM and cryoET. Nat Commun 11:5208."],
    tags=["noise", "Wiener", "NLM"],
))
