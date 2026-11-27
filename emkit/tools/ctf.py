"""CTF: simulate the contrast transfer function, estimate defocus (1-D) and astigmatism (2-D), correct the CTF."""
from __future__ import annotations

import numpy as np

from .. import core_ctf, core_fft, synth_micro
from ..registry import Param, Tool, register
from ..results import Result
from ._common import amp_param, cs_param, kv_param, log_spectrum, pixel_param, split_view, unpack

AREA = "CTF"
CTF_PHYSICS = """The objective lens does not record the specimen faithfully. A thin biological specimen mostly shifts
the phase of the electron wave, which is invisible in a perfectly focused image; defocusing (and the lens's
spherical aberration Cs) converts phase shifts into intensity, but by an amount that oscillates with spatial
frequency k: CTF(k) = -sin(chi(k)), chi = pi lambda df k^2 - (pi/2) Cs lambda^3 k^4 + asin(A)."""

TABULATED_LAMBDA = {80: 0.04176, 100: 0.03701, 120: 0.03349, 200: 0.02508, 300: 0.01969}


def _df_um(name, label, default, tip):
    return Param(name, label, "float", default, tip, 0.05, 20.0, 0.01, unit="um")


# ---------------------------------------------------------------- simulate
def _sim_demo():
    return None


def _sim_run(data, kv, cs, defocus, amp, bfactor, phase_shift, pixel):
    kv = float(kv)
    df = defocus * 1e4
    lam = core_ctf.wavelength(kv)
    kmax = 0.5 / pixel
    k = np.linspace(0, kmax, 600)
    c = core_ctf.ctf_1d(k, kv, cs, df, amp, 0.0, np.deg2rad(phase_shift))
    ce = core_ctf.ctf_1d(k, kv, cs, df, amp, bfactor, np.deg2rad(phase_shift))
    z = core_ctf.ctf_zeros(kv, cs, df, amp, kmax)
    res = Result(title="CTF simulation")
    res.metric("Electron wavelength", lam, "A", "Relativistic de Broglie wavelength at this voltage.")
    if int(kv) in TABULATED_LAMBDA:
        res.metric("Tabulated wavelength", TABULATED_LAMBDA[int(kv)], "A",
                   "Standard textbook value, as a check on the formula.")
    if len(z):
        res.metric("First zero", 1 / z[0], "A", "Resolution of the first CTF zero: information near here is lost "
                   "unless other images with different defocus fill it in.")
    res.metric("Envelope at Nyquist", float(np.exp(-bfactor * kmax ** 2 / 4)), "",
               "Fraction of contrast left at the Nyquist frequency after the B-factor envelope exp(-B k^2/4).")
    res.plot("CTF vs spatial frequency", [
        {"name": "CTF (no envelope)", "x": k, "y": c, "kind": "line"},
        {"name": f"CTF x envelope (B = {bfactor:g} A^2)", "x": k, "y": ce, "kind": "line"},
        {"name": "envelope", "x": k, "y": np.exp(-bfactor * k ** 2 / 4), "kind": "line"}],
        "spatial frequency (1/A)", "contrast transfer",
        "Negative = protein dark; positive = protein bright. Zeros are frequencies the image does not record.")
    c2 = core_ctf.ctf_2d((256, 256), pixel, kv, cs, df, None, 0, amp, bfactor, np.deg2rad(phase_shift), shifted=True)
    res.image("CTF^2 in 2-D (what the power spectrum shows)", c2 ** 2, "Centre = zero frequency, edge = Nyquist.",
              cmap="gray")
    res.table("CTF zeros", ["#", "k (1/A)", "resolution (A)"],
              [(i + 1, round(x, 5), round(1 / x, 2)) for i, x in enumerate(z[:15])])
    res.note("Try it: more defocus pushes the first zero to lower resolution and packs the rings closer (more "
             "low-resolution contrast, easier to see particles); a phase plate (phase shift 90 deg) gives strong "
             "contrast at low k even in focus. The B-factor envelope (drift, charging, partial coherence, detector) "
             "is what really limits high-resolution contrast.")
    return res


register(Tool(
    id="ctf_simulate", title="CTF simulator", area=AREA, level="routine",
    summary="Plot the contrast transfer function for any voltage, Cs, defocus, amplitude contrast and B-factor.",
    help=f"""**What it does.** Draws the CTF in 1-D and 2-D, lists its zeros and reports the electron wavelength.

**When to use it.** Learning what defocus does; planning data collection (choosing a defocus range so the zeros of
different micrographs do not coincide); checking what a CTF estimate implies.

**How it works.** {CTF_PHYSICS} lambda = 12.2643 / sqrt(V (1 + 0.978466e-6 V)) A. A is the amplitude contrast and
the envelope exp(-B k^2 / 4) summarises everything that fades high-resolution contrast.

**Pitfalls.** Sign conventions differ between programs (here: positive defocus = underfocus, CTF negative at low
k). Real envelopes are not exactly Gaussian.

**On the demo data.** No input: the default is a 300 kV microscope, Cs 2.7 mm, 1.5 um underfocus.""",
    input_kind="none", run=_sim_run, demo=_sim_demo,
    params=[kv_param(), cs_param(),
            _df_um("defocus", "Defocus (underfocus)", 1.5, "How far below focus the image is taken, in micrometres. "
                   "Cryo-EM typically 0.8-2.5 um; negative stain 1-3 um."),
            amp_param(),
            Param("bfactor", "B-factor (envelope)", "float", 80.0, "Overall fading of high-resolution contrast, in "
                  "A^2. 0 = perfect; 50-150 typical for good cryo-EM images.", 0, 2000, 5, unit="A^2"),
            Param("phase_shift", "Phase-plate shift", "float", 0.0, "Extra phase shift from a phase plate, degrees "
                  "(90 = ideal Volta/laser phase plate). 0 without one.", 0, 180, 1, unit="deg"),
            pixel_param(1.0, "Pixel size (sets Nyquist)")],
    references=["Erickson H.P., Klug A. (1971) Measurement and compensation of defocusing and aberrations by Fourier "
                "processing of electron micrographs. Phil Trans R Soc Lond B 261:105-118.",
                "Wade R.H. (1992) A brief look at imaging and contrast transfer. Ultramicroscopy 46:145-156."],
    tags=["defocus", "Thon rings", "wavelength"],
))


# ---------------------------------------------------------------- estimate (1-D)
def _est_demo():
    return synth_micro.cryo_micrograph((1024, 1024), 1.5, 40, df1=18000.0, dose=30.0, bfactor=80.0, seed=11)


def _est_run(data, pixel, kv, cs, amp, df_min, df_max, res_low, res_high, tile):
    img, truth = unpack(data)
    if truth:
        pixel = truth["pixel"]
    if df_max <= df_min:
        raise ValueError("maximum defocus must be larger than the minimum")
    r = core_ctf.fit_defocus_1d(img, pixel, float(kv), cs, amp, df_min * 1e4, df_max * 1e4, res_low, res_high,
                                int(tile))
    res = Result(title="CTF estimation (1-D)")
    res.metric("Defocus", r["df"] / 1e4, "um", "Estimated underfocus.")
    if truth:
        tdf = 0.5 * (truth["df1"] + truth["df2"])
        res.metric("Error vs true defocus", r["df"] - tdf, "A", f"True (simulated) defocus: {tdf / 1e4:.3f} um.")
    res.metric("Fit correlation", r["cc"], "", "Correlation between the background-subtracted rings and CTF^2 over "
               "the fitting band (1 = perfect).")
    res.metric("Fit resolution", r["fit_res"], "A", "Finest resolution up to which the model still matches the rings "
               "(local correlation > 0.3). A proxy for micrograph quality.")
    k, b = r["k"], r["band"]
    res.plot("Rotational average and fitted CTF^2", [
        {"name": "data (background-subtracted)", "x": k[b], "y": r["data"][b], "kind": "line"},
        {"name": "CTF^2 model (scaled)", "x": k[b], "y": 3 * r["model"][b] - 1.5, "kind": "line"}],
        "spatial frequency (1/A)", "normalised amplitude",
        "The peaks and dips of the data should line up with the model.")
    res.plot("Search: score vs defocus",
             [{"name": "correlation", "x": r["grid"] / 1e4, "y": r["grid_cc"], "kind": "line"}], "defocus (um)",
             "correlation", "One clear maximum = a confident estimate; several similar peaks = ambiguous.")
    ps = r["ps"]
    model = core_ctf.ctf_2d(ps.shape, pixel, float(kv), cs, r["df"], None, 0, amp, shifted=True) ** 2
    res.image("Data | model", split_view(log_spectrum(ps), model), "Left: measured power spectrum. Right: fitted "
              "CTF^2. Rings should continue smoothly across the middle.", cmap="gray")
    res.note("Typical acceptance in a cryo-EM pipeline: fit resolution better than ~5-6 A and defocus inside the "
             "collection range; micrographs that fail are usually drifted, thick, cracked or empty.")
    return res


register(Tool(
    id="ctf_estimate", title="CTF estimation (defocus)", area=AREA, level="routine",
    summary="Estimate the defocus of a micrograph by fitting CTF^2 to its Thon rings (CTFFIND-style 1-D fit).",
    help=f"""**What it does.** Measures the defocus of a micrograph and how far out (in resolution) its Thon rings
can be trusted.

**When to use it.** Every cryo-EM micrograph, right after motion correction: the defocus is needed to correct the
CTF, and the fit resolution is the main quality filter.

**How it works.** {CTF_PHYSICS} The tile-averaged power spectrum is rotationally averaged; its smooth background is
removed with a running mean and the ring contrast equalised by the running RMS. Every defocus on a 100 A grid is
scored by the correlation of this profile with CTF(k)^2 between `res_low` and `res_high`, and the best is refined.

**Pitfalls.** Astigmatism blurs a rotational average (use the astigmatism tool). The voltage, Cs and pixel size must
be right: a 2% pixel error shifts the defocus by ~4%. Ice rings (3.7 A) and crystalline ice spots can mislead the
fit; set `res_high` lower than 3.7 A only if the ice is vitreous.

**On the demo data.** A 300 kV micrograph simulated at 1.8 um underfocus, 30 e/A^2.""",
    input_kind="image", run=_est_run, demo=_est_demo,
    input_help="One (motion-corrected) micrograph: MRC, TIFF or PNG, ideally at least 1024 px.",
    params=[pixel_param(1.5), kv_param(), cs_param(), amp_param(),
            _df_um("df_min", "Search from", 0.5, "Lowest defocus tried, micrometres."),
            _df_um("df_max", "Search to", 5.0, "Highest defocus tried, micrometres."),
            Param("res_low", "Fit from (low resolution)", "float", 30.0, "Low-resolution end of the fitting band; "
                  "below it, particle signal and the background dominate.", 8, 200, 1, unit="A"),
            Param("res_high", "Fit to (high resolution)", "float", 5.0, "High-resolution end of the band (limited "
                  "to Nyquist).", 2, 30, 0.1, unit="A"),
            Param("tile", "Tile size", "choice", "512", "Tile size for the averaged spectrum.",
                  choices=["256", "512", "1024"], unit="px")],
    references=["Mindell J.A., Grigorieff N. (2003) Accurate determination of local defocus and specimen tilt in "
                "electron microscopy. J Struct Biol 142:334-347.",
                "Rohou A., Grigorieff N. (2015) CTFFIND4: fast and accurate defocus estimation from electron "
                "micrographs. J Struct Biol 192:216-221."],
    tags=["defocus", "CTFFIND", "Thon rings"],
))


# ---------------------------------------------------------------- astigmatism (2-D)
def _ast_demo():
    return synth_micro.cryo_micrograph((1024, 1024), 1.5, 40, df1=21000.0, df2=18500.0, angle=35.0, dose=30.0,
                                       bfactor=80.0, seed=12)


def _ast_run(data, pixel, kv, cs, amp, res_low, res_high, max_astig):
    img, truth = unpack(data)
    if truth:
        pixel = truth["pixel"]
    r = core_ctf.fit_astigmatism(img, pixel, float(kv), cs, amp, None, 5000, 50000, res_low, res_high, 256,
                                 max_astig)
    res = Result(title="CTF estimation with astigmatism (2-D)")
    res.metric("Defocus 1 (max)", r["df1"] / 1e4, "um", "Defocus along the most underfocused direction.")
    res.metric("Defocus 2 (min)", r["df2"] / 1e4, "um", "Defocus at 90 degrees to it.")
    res.metric("Astigmatism", r["df1"] - r["df2"], "A", "df1 - df2. Over ~1000 A usually needs correcting at the "
               "microscope (stigmators).")
    res.metric("Astigmatism angle", r["angle"], "deg", "Direction of df1, from the x axis.")
    if truth:
        res.metric("Defocus 1 error", r["df1"] - truth["df1"], "A", f"True df1 {truth['df1']:.0f} A.")
        res.metric("Defocus 2 error", r["df2"] - truth["df2"], "A", f"True df2 {truth['df2']:.0f} A.")
        res.metric("Angle error", core_ctf.angle_diff(r["angle"], truth["angle"]), "deg",
                   f"True angle {truth['angle']:.0f} deg (axes repeat every 180).")
    res.metric("2-D fit correlation", r["cc"], "", "Correlation of the 2-D spectrum and the fitted CTF^2 in the band.")
    ps = r["ps"]
    model = core_ctf.ctf_2d(ps.shape, pixel, float(kv), cs, r["df1"], r["df2"], r["angle"], amp, shifted=True) ** 2
    res.image("Data | model (2-D)", split_view(r["data2d"], np.where(r["mask"], model, 0)),
              "Left: background-subtracted spectrum in the fitting band; right: fitted astigmatic CTF^2. The rings are "
              "ellipses whose long axis points along the smaller defocus.", cmap="gray")
    res.image("Power spectrum", log_spectrum(ps), "Raw tile-averaged power spectrum (log).")
    res.note("A rotational average of an astigmatic spectrum smears the rings; that is why this tool fits in 2-D. "
             "Astigmatism below ~500 A is harmless for most work once it is modelled.")
    return res


register(Tool(
    id="ctf_astig", title="Astigmatism estimation (2-D CTF fit)", area=AREA, level="advanced",
    summary="Fit both defocus values and the astigmatism direction to the elliptical Thon rings in 2-D.",
    help=f"""**What it does.** Estimates df1, df2 and the astigmatism angle by matching an elliptical CTF^2 to the full
2-D power spectrum.

**When to use it.** High-resolution single-particle work (astigmatism must be corrected per micrograph) and as a
microscope check: large astigmatism means the objective stigmator needs adjusting.

**How it works.** {CTF_PHYSICS} With astigmatism the defocus depends on direction theta:
df(theta) = (df1 + df2)/2 + (df1 - df2)/2 cos(2 (theta - angle)). Starting from the 1-D defocus, a coarse grid over
mean defocus, astigmatism (0 to `max_astig`) and angle is scored by the 2-D correlation, and the best is refined
with a Nelder-Mead simplex (as CTFFIND does).

**Pitfalls.** Below ~200 A the angle is poorly determined (and does not matter). Strongly drifted images have
anisotropic rings that can look like astigmatism.

**On the demo data.** Simulated with df1 = 2.10 um, df2 = 1.85 um, angle 35 deg.""",
    input_kind="image", run=_ast_run, demo=_ast_demo,
    input_help="One (motion-corrected) micrograph: MRC, TIFF or PNG, ideally at least 1024 px.",
    params=[pixel_param(1.5), kv_param(), cs_param(), amp_param(),
            Param("res_low", "Fit from", "float", 30.0, "Low-resolution end of the fitting band.", 8, 200, 1, unit="A"),
            Param("res_high", "Fit to", "float", 5.0, "High-resolution end of the fitting band.", 2, 30, 0.1, unit="A"),
            Param("max_astig", "Largest astigmatism searched", "float", 3000.0, "Upper limit of df1 - df2 tried in "
                  "the grid search, in A.", 250, 20000, 250, unit="A")],
    references=["Rohou A., Grigorieff N. (2015) CTFFIND4: fast and accurate defocus estimation from electron "
                "micrographs. J Struct Biol 192:216-221.",
                "Zhang K. (2016) Gctf: real-time CTF determination and correction. J Struct Biol 193:1-12."],
    tags=["astigmatism", "CTFFIND", "2-D fit"],
))


# ---------------------------------------------------------------- correction
def _cor_demo():
    return synth_micro.cryo_micrograph((512, 512), 1.5, 14, df1=25000.0, dose=200.0, ice=0.01, contrast=0.03,
                                       bfactor=40.0, seed=13)


def _cor_run(data, pixel, kv, cs, amp, defocus, method, snr, compare_res):
    img, truth = unpack(data)
    if truth:
        pixel, defocus = truth["pixel"], truth["df1"] / 1e4
    df = defocus * 1e4
    pf, _ = core_ctf.correct(img, pixel, float(kv), cs, df, amp, "phase_flip")
    wi, _ = core_ctf.correct(img, pixel, float(kv), cs, df, amp, "wiener", snr)
    out = pf if method == "phase_flip" else wi
    res = Result(title="CTF correction")
    if truth:
        def score(x):
            return core_fft.correlation(core_fft.bandpass(x, pixel, 0, compare_res)[0],
                                        core_fft.bandpass(truth["phase"], pixel, 0, compare_res)[0])
        res.metric("Correlation with true object (raw, inverted)", score(-img),
                   help="Raw image (contrast inverted) vs the true projected potential, both low-passed to "
                   f"{compare_res} A.")
        res.metric("Correlation (phase flipped)", score(pf), help="After flipping the phase of negative CTF regions.")
        res.metric("Correlation (Wiener)", score(wi), help="After Wiener CTF correction with the given SNR.")
        scan = [(s_, round(score(core_ctf.correct(img, pixel, float(kv), cs, df, amp, "wiener", s_)[0]), 4))
                for s_ in (0.1, 0.3, 1, 3, 10, 30)]
        res.table("Wiener SNR scan (demo)", ["assumed SNR", "correlation with true object"], scan,
                  "The best SNR depends on the dose and ice: this demo is a high-dose, thin-ice image, so a high SNR "
                  "wins; on typical low-dose data a lower value is safer.")
    k = np.linspace(0, 0.5 / pixel, 500)
    c = core_ctf.ctf_1d(k, float(kv), cs, df, amp)
    w = c / (c * c + 1 / snr)
    res.plot("CTF and correction filters", [
        {"name": "CTF", "x": k, "y": c, "kind": "line"},
        {"name": "phase flip = sign(CTF)", "x": k, "y": np.sign(c), "kind": "line"},
        {"name": f"Wiener CTF/(CTF^2+1/{snr:g})", "x": k, "y": w / np.abs(w).max(), "kind": "line"}],
        "spatial frequency (1/A)", "gain",
        "Wiener gain is scaled to a maximum of 1 for display; it boosts weak transfer and avoids dividing by zero.")
    res.image("Input (CTF-affected)", -img, "Contrast inverted so protein is bright. Fringes surround each particle.")
    res.image(f"Corrected ({method})", out, "Fringes are reduced and particles look more compact.")
    if truth:
        res.image("True projected potential", truth["phase"], "What a perfect microscope would show.")
    res.note("Phase flipping fixes the sign of every frequency but leaves the amplitude modulation; Wiener filtering "
             "also restores amplitudes where the SNR allows. Refinement programs apply the full CTF inside the "
             "reconstruction instead, so pre-correction is mainly for picking, 2-D views and tomograms.")
    return res


register(Tool(
    id="ctf_correct", title="CTF correction (phase flip / Wiener)", area=AREA, level="routine",
    summary="Undo the CTF's contrast reversals by phase flipping or Wiener filtering, given the defocus.",
    help=f"""**What it does.** Corrects a micrograph (or particle/tomogram image) for the CTF so that all spatial
frequencies have the right sign, and optionally the right strength.

**When to use it.** Before particle extraction in older pipelines, before viewing or segmenting tomograms, or to see
what the specimen really looks like.

**How it works.** {CTF_PHYSICS} Phase flipping multiplies the Fourier transform by sign(CTF). Wiener filtering
multiplies by CTF / (CTF^2 + 1/SNR): near CTF zeros it does almost nothing (no information to restore), where
transfer is strong it divides the CTF out.

**Pitfalls.** The defocus must be accurate: a wrong value flips the wrong bands and makes things worse. Choosing
the SNR too high amplifies noise near the zeros. Astigmatic or tilted images need a direction- or
position-dependent correction.

**On the demo data.** A high-dose, thin-ice simulated micrograph at 2.5 um underfocus with its true projected
potential; correlations are measured after low-passing both to `compare_res`.""",
    input_kind="image", run=_cor_run, demo=_cor_demo,
    input_help="One micrograph (MRC, TIFF or PNG) whose defocus you know (from ctf_estimate).",
    params=[pixel_param(1.5), kv_param(), cs_param(), amp_param(),
            _df_um("defocus", "Defocus", 2.5, "Defocus of this image from CTF estimation, micrometres."),
            Param("method", "Method shown", "choice", "wiener", "Which corrected image to display (both are scored).",
                  choices=["phase_flip", "wiener"]),
            Param("snr", "Wiener SNR", "float", 1.0, "Assumed signal-to-noise ratio; larger = stronger amplitude "
                  "restoration (and more noise).", 0.001, 100, 0.01),
            Param("compare_res", "Compare to resolution", "float", 10.0, "Demo only: images are low-passed to this "
                  "resolution before comparing with the truth.", 3, 50, 0.5, unit="A")],
    references=["Erickson H.P., Klug A. (1971) Measurement and compensation of defocusing and aberrations by Fourier "
                "processing of electron micrographs. Phil Trans R Soc Lond B 261:105-118.",
                "Penczek P.A. (2010) Image restoration in cryo-electron microscopy. Methods Enzymol 482:35-72."],
    tags=["phase flip", "Wiener", "defocus"],
))
