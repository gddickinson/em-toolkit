"""Tomography: tilt-series reconstruction (WBP, SIRT), the missing wedge, and fiducial-based alignment."""
from __future__ import annotations

import numpy as np

from .. import core_fft, core_tomo, synth_tomo
from ..registry import Param, Tool, register
from ..results import Result
from ._common import unpack

AREA = "Tomography"
TILT_HELP = "A tilt series as a multi-page TIFF or MRC stack (.st/.mrc), one image per tilt, ordered from the most " \
            "negative to the most positive tilt, equally spaced, tilt axis along y (vertical)."
MISSING_WEDGE = """A tilt series cannot cover the full +-90 deg: the grid and holder block the beam beyond about
+-60-70 deg, and the specimen gets too thick. The unrecorded directions form a 'missing wedge' in Fourier space, so
the tomogram is elongated and smeared along the beam direction (z), and features perpendicular to z (membranes seen
face-on) can vanish."""


def _angles(n, lo, hi):
    if n < 2:
        raise ValueError("a tilt series needs at least 2 images")
    if hi <= lo:
        raise ValueError("the maximum tilt must be larger than the minimum")
    return np.linspace(lo, hi, n)


def _density(tilts, counts):
    return core_tomo.to_density(tilts) if counts else np.asarray(tilts, float)


def _slices(res, vol, label, truth_note=""):
    nz, ny, nx = vol.shape
    res.image(f"{label}: x-y slice (middle z)", vol[nz // 2], f"Section through the middle of the slab{truth_note}.")
    res.image(f"{label}: x-z slice (middle y)", np.repeat(vol[:, ny // 2, :], 2, axis=0),
              "Side view (z stretched 2x for visibility): the missing wedge smears objects along z (vertical).")


# ---------------------------------------------------------------- reconstruction
def _rec_demo():
    ph = synth_tomo.cell_slab(seed=1)
    ang = np.arange(-60, 61, 3.0)
    ts = synth_tomo.tilt_series(ph["volume"], ang, dose_per_tilt=60.0, seed=2)
    return {"stack": ts["tilts"], "volume": ph["volume"], "angles": ang}


def _rec_run(data, min_tilt, max_tilt, thickness, method, iterations, counts):
    tilts, truth = unpack(data, "stack")
    if tilts.ndim != 3:
        raise ValueError("expected a tilt series (n_tilts, y, x)")
    ang = truth["angles"] if truth else _angles(len(tilts), min_tilt, max_tilt)
    nz = truth["volume"].shape[0] if truth else int(thickness)
    dens = _density(tilts, counts)
    A = core_tomo.projector(dens.shape[2], nz, ang)
    res = Result(title="Tomogram reconstruction")
    res.metric("Tilts", len(ang), help=f"{ang[0]:.0f} to {ang[-1]:.0f} deg, step {np.diff(ang).mean():.1f} deg.")
    out = {}
    if method in ("wbp", "both"):
        out["WBP"] = core_tomo.wbp(dens, ang, nz, A=A)
    if method in ("sirt", "both"):
        out["SIRT"] = core_tomo.sirt(dens, ang, nz, int(iterations), nonneg=True, A=A)
    if truth:
        for k, v in out.items():
            res.metric(f"Correlation with truth ({k})", core_fft.correlation(v, truth["volume"]),
                       help=f"Voxel-wise correlation of the {k} tomogram with the phantom.")
    res.image("Zero-tilt image", tilts[int(np.argmin(np.abs(ang)))], "The 0 deg projection (dense = dark).")
    for k, v in out.items():
        _slices(res, v, k)
    if truth:
        _slices(res, truth["volume"], "Truth", " (phantom)")
    res.note("WBP is fast and linear (quantitative densities, used for subtomogram averaging); SIRT gives "
             "smoother, higher-contrast tomograms for viewing and segmentation (here with non-negativity). Both "
             "share the missing-wedge elongation along z.")
    return res


register(Tool(
    id="tomo_reconstruct", title="Tomogram reconstruction (WBP and SIRT)", area=AREA, level="advanced",
    summary="Reconstruct a 3-D tomogram from a single-axis tilt series by weighted back-projection or SIRT.",
    help=f"""**What it does.** Turns a series of projections recorded at different tilt angles into a 3-D volume
(tomogram) of the specimen.

**When to use it.** Cryo-electron tomography of cells, organelles and pleomorphic samples that cannot be averaged as
single particles; also resin-section tomography.

**How it works.** Counts are converted to projected density, ln(I0/I). For tilt about y, each x-z slice is
independent: a tilt image records line integrals along u = x cos(t) + z sin(t). Back-projection smears each
projection back along its beam direction; because low frequencies are over-sampled, each projection is first
weighted by the ramp |k| (R-weighting, apodised by a Hamming window): this is WBP. SIRT instead starts from zero and
repeatedly corrects the volume by the back-projected difference between measured and re-projected tilts:
x <- x + C A^T R (b - A x).

**Pitfalls.** The tilt angles and the tilt-axis position must be right (align the series first). {MISSING_WEDGE}
SIRT's iteration number acts as a smoothing knob; too many iterations amplify noise.

**On the demo data.** A 128 x 64 x 40 voxel 'cell slab' with vesicles, a filament, ribosome-sized blobs and gold
beads, tilted -60..+60 deg in 3 deg steps at 60 electrons/pixel per tilt.""",
    input_kind="stack", run=_rec_run, demo=_rec_demo, input_help=TILT_HELP,
    params=[Param("min_tilt", "Minimum tilt", "float", -60.0, "Tilt angle of the first image, degrees.", -90, 0, 0.5,
                  unit="deg"),
            Param("max_tilt", "Maximum tilt", "float", 60.0, "Tilt angle of the last image, degrees.", 0, 90, 0.5,
                  unit="deg"),
            Param("thickness", "Tomogram thickness", "int", 40, "Number of z slices to reconstruct (pixels); a bit "
                  "more than the specimen thickness.", 4, 1000, 1, unit="px"),
            Param("method", "Method", "choice", "both", "Weighted back-projection, SIRT or both.",
                  choices=["wbp", "sirt", "both"]),
            Param("iterations", "SIRT iterations", "int", 20, "More = sharper but noisier.", 1, 300, 1),
            Param("counts", "Input is electron counts", "bool", True, "Tick for raw tilt images (dense = dark); "
                  "untick if the input is already projected density (dense = bright).")],
    references=["Radermacher M. (1992) Weighted back-projection methods. In: Frank J. (ed.) Electron Tomography, "
                "Plenum Press, 91-115.",
                "Gilbert P. (1972) Iterative methods for the three-dimensional reconstruction of an object from "
                "projections. J Theor Biol 36:105-117.",
                "Kremer J.R., Mastronarde D.N., McIntosh J.R. (1996) Computer visualization of three-dimensional image "
                "data using IMOD. J Struct Biol 116:71-76."],
    tags=["cryo-ET", "back-projection", "SIRT"],
))


# ---------------------------------------------------------------- missing wedge
def _fwhm(p):
    p = np.asarray(p, float)
    i = int(np.argmax(p))
    half = p[i] / 2
    lo = i
    while lo > 0 and p[lo] > half:
        lo -= 1
    hi = i
    while hi < len(p) - 1 and p[hi] > half:
        hi += 1
    fl = lo + (half - p[lo]) / (p[lo + 1] - p[lo]) if p[lo + 1] != p[lo] else lo
    fr = hi - 1 + (p[hi - 1] - half) / (p[hi - 1] - p[hi]) if p[hi - 1] != p[hi] else hi
    return fr - fl


def wedge_elongation(max_tilt, step=1.0, n=96, sigma=1.5):
    """Measured z/x FWHM ratio of reconstructed point-like Gaussians for a +-max_tilt series, plus the x-z slice."""
    zz, xx = np.indices((n, n), dtype=float)
    pts = [(48, 48), (30, 30), (66, 62), (30, 70), (68, 28)]
    sl = sum(np.exp(-((xx - x) ** 2 + (zz - z) ** 2) / (2 * sigma ** 2)) for x, z in pts)
    ang = np.arange(-max_tilt, max_tilt + 1e-6, step) if max_tilt < 90 else np.arange(-90, 90, step)
    t = core_tomo.project_volume(sl[:, None, :], ang)
    rec = core_tomo.wbp(t, ang, n)[:, 0, :]
    ratios = [_fwhm(rec[:, x]) / _fwhm(rec[z, :]) for x, z in pts]
    return float(np.mean(ratios)), rec, sl


def _mw_run(data, max_tilt, step):
    if step <= 0:
        raise ValueError("tilt step must be positive")
    res = Result(title="The missing wedge")
    e_meas, rec, sl = wedge_elongation(max_tilt, step)
    e_full, rec_full, _ = wedge_elongation(90, step)
    res.metric("Elongation along z (measured)", e_meas, "x", "FWHM along z / FWHM along x of reconstructed point "
               "objects (WBP).")
    res.metric("Elongation (Radermacher formula)", core_tomo.elongation_factor(max_tilt) if max_tilt < 90 else 1.0, "x",
               "e = sqrt((a + sin a cos a) / (a - sin a cos a)) for a +-a tilt range.")
    rows = []
    for a in (40, 50, 60, 70, 80):
        m, _, _ = wedge_elongation(a, 2.0)
        rows.append((a, round(core_tomo.elongation_factor(a), 3), round(m, 3)))
    res.table("Elongation vs tilt range", ["max tilt (deg)", "theory", "measured (WBP, 2 deg steps)"], rows,
              "The measured value is a few % above theory because the objects have finite size and WBP adds "
              "streaks.")
    res.plot("Elongation vs tilt range", [
        {"name": "theory", "x": [r[0] for r in rows], "y": [r[1] for r in rows], "kind": "line"},
        {"name": "measured", "x": [r[0] for r in rows], "y": [r[2] for r in rows], "kind": "scatter"}],
        "maximum tilt (deg)", "z / x elongation")
    res.image(f"x-z slice, +-{max_tilt:g} deg", rec, "Point objects become elongated along z (vertical) with X-shaped "
              "streaks at the edges of the wedge.", cmap="magma")
    res.image("x-z slice, full +-90 deg", rec_full, "Complete angular coverage: round points.", cmap="magma")
    k = np.fft.fftshift(np.abs(np.fft.fft2(rec)))
    res.image("Fourier transform of the limited-tilt slice", np.log10(k + 1e-6), "The empty double wedge along kz "
              "(vertical) is the missing wedge itself.", cmap="gray")
    res.note("Remedies: dual-axis tilting (a missing pyramid instead of a wedge), subtomogram averaging of particles "
             "in many orientations (each fills the others' wedge), and newer learned in-painting methods. Always "
             "interpret z-extended features with care.")
    return res


register(Tool(
    id="missing_wedge", title="Missing-wedge demonstration", area=AREA, level="advanced",
    summary="See and measure how a limited tilt range elongates objects along the beam (z) in a tomogram.",
    help=f"""**What it does.** Simulates tilt series of small point-like objects for a chosen tilt range, reconstructs
them by WBP and measures how much longer they are along z than along x, next to the textbook prediction.

**When to use it.** Learning to read tomograms; planning the tilt range (each extra 10 deg of tilt reduces the
artefact); explaining why membranes parallel to the grid look faint.

**How it works.** {MISSING_WEDGE} For a single-axis +-a series the point-spread function is stretched along z by
e = sqrt((a + sin a cos a) / (a - sin a cos a)) (a in radians; 1.55 at +-60 deg).

**Pitfalls.** The formula describes the main lobe of an idealised point; real objects also show streaks and
direction-dependent contrast.

**On the demo data.** No input: Gaussian 'points' (sigma 1.5 px) in a 96 x 96 x-z slice.""",
    input_kind="none", run=_mw_run, demo=lambda: None,
    params=[Param("max_tilt", "Tilt range +-", "float", 60.0, "Largest tilt angle reached on both sides, degrees.",
                  20, 90, 1, unit="deg"),
            Param("step", "Tilt step", "float", 2.0, "Angular increment between tilt images, degrees.", 0.5, 10, 0.5,
                  unit="deg")],
    references=["Radermacher M. (1988) Three-dimensional reconstruction of single particles from random and nonrandom "
                "tilt series. J Electron Microsc Tech 9:359-394.",
                "Mastronarde D.N. (1997) Dual-axis tomography: an approach with alignment methods that preserve "
                "resolution. J Struct Biol 120:343-352."],
    tags=["missing wedge", "cryo-ET", "artefact"],
))


# ---------------------------------------------------------------- fiducial alignment
def _al_demo():
    ph = synth_tomo.cell_slab(seed=2)
    ang = np.arange(-60, 61, 3.0)
    ts = synth_tomo.tilt_series(ph["volume"], ang, dose_per_tilt=60.0, shift_sd=3.0, seed=5)
    return {"stack": ts["tilts"], "volume": ph["volume"], "angles": ang, "shifts": ts["shifts"]}


def _al_run(data, min_tilt, max_tilt, thickness, bead_sigma, counts):
    tilts, truth = unpack(data, "stack")
    if tilts.ndim != 3:
        raise ValueError("expected a tilt series (n_tilts, y, x)")
    ang = truth["angles"] if truth else _angles(len(tilts), min_tilt, max_tilt)
    nz = truth["volume"].shape[0] if truth else int(thickness)
    dens = _density(tilts, counts)
    sol = core_tomo.align_tilt_series(dens, ang, sigma=bead_sigma)
    sh = sol["shifts"]
    al = core_tomo.apply_alignment(dens, sh)
    A = core_tomo.projector(dens.shape[2], nz, ang)
    before = core_tomo.wbp(dens, ang, nz, A=A)
    after = core_tomo.wbp(al, ang, nz, A=A)
    res = Result(title="Fiducial-based tilt-series alignment")
    res.metric("Beads modelled", int(sol["beads"].shape[0]), help="Bright markers tracked from the "
               "zero tilt outwards and fitted in 3-D.")
    res.metric("Residual error (mean)", sol["rms"], "px", "RMS distance between tracked bead positions and the "
               "fitted 3-D model's projections. Below ~1 px is good.")
    res.metric("Tilts with < 3 beads", int(sol["poor"].sum()), help="Their shifts were interpolated from neighbours.")
    t = ang
    series = [{"name": "fitted dx", "x": t, "y": sh[:, 0], "kind": "line", "color": "var(--accent)"},
              {"name": "fitted dy", "x": t, "y": sh[:, 1], "kind": "line", "color": "var(--accent2)"}]
    if truth:
        err = sh - truth["shifts"]
        ex = core_tomo.remove_gauge(err[:, 0], ang)
        good = ~sol["poor"]
        res.metric("Shift error x (RMS, well-tracked tilts)", float(np.sqrt(np.mean(ex[good] ** 2))), "px",
                   "Error of the fitted x shifts vs the true ones, after removing the part that only moves the volume "
                   "(a sin t + b(cos t - 1)), which alignment cannot and need not determine.")
        res.metric("Shift error y (RMS, well-tracked tilts)", float(np.sqrt(np.mean(err[good, 1] ** 2))), "px",
                   "Error of the fitted y shifts vs the true ones.")
        res.metric("Correlation with truth: before", core_tomo.shifted_correlation(before, truth["volume"]),
                   help="WBP of the unaligned series vs the phantom (best 3-D translation).")
        res.metric("Correlation with truth: after", core_tomo.shifted_correlation(after, truth["volume"]),
                   help="WBP of the aligned series vs the phantom.")
        # show dx without the volume-origin term so it can be compared with the truth
        series[0] = {"name": "fitted dx (origin term removed)", "x": t, "y": truth["shifts"][:, 0] + ex,
                     "kind": "line", "color": "var(--accent)"}
        series += [{"name": "true dx (dots)", "x": t, "y": truth["shifts"][:, 0], "kind": "scatter",
                    "color": "var(--accent)"},
                   {"name": "true dy (dots)", "x": t, "y": truth["shifts"][:, 1], "kind": "scatter",
                    "color": "var(--accent2)"}]
    res.plot("Per-tilt shifts", series, "tilt angle (deg)", "shift (px)")
    i0 = int(np.argmin(np.abs(ang)))
    tr = sol["track"][i0]
    ok = np.isfinite(tr[:, 0])
    res.image("Zero-tilt image with tracked beads", dens[i0], "Circles: beads used for the alignment.",
              overlay=[{"x": tr[ok, 0], "y": tr[ok, 1], "color": "#ffd23f", "r": 4}])
    res.image("x-y slice before alignment", before[nz // 2], "Unaligned: objects smeared and doubled.")
    res.image("x-y slice after alignment", after[nz // 2], "Aligned: compact objects, sharp beads.")
    res.table("Shifts", ["tilt (deg)", "dx (px)", "dy (px)", "beads seen"],
              [(round(a, 1), round(x, 2), round(y, 2), int(n)) for a, (x, y), n in zip(ang, sh, sol["n_per_tilt"])])
    res.note("Real alignment (IMOD tiltalign, AreTomo) also fits tilt-axis rotation, magnification changes and "
             "specimen deformation; this simple version fits only translations, which is the largest error in most "
             "tilt series.")
    return res


register(Tool(
    id="tilt_align", title="Fiducial-based tilt-series alignment", area=AREA, level="advanced",
    summary="Track gold beads through a tilt series, fit their 3-D positions and per-tilt shifts, and realign.",
    help="""**What it does.** Finds dense markers (gold beads) in each tilt image, follows them through the series,
solves for where each bead sits in 3-D and how much each tilt image was shifted, then undoes the shifts.

**When to use it.** Before reconstructing any tilt series: the stage moves by tens of nanometres between tilts, and
an unaligned series reconstructs into a blur.

**How it works.** Beads are bright peaks in the projected-density image after a Gaussian blur and background
subtraction. Starting from the zero tilt, each bead is matched to the nearest detection in the next tilt after
removing the median offset (mutual nearest neighbours only). For tilt t_i and bead j:
u_ij = X_j cos(t_i) + Z_j sin(t_i) + dx_i and v_ij = Y_j + dy_i, a linear least-squares problem (dx = dy = 0 at
zero tilt). Outliers (> 3 x median residual) are dropped and the fit repeated; the fitted model then predicts every
bead in every tilt to fill gaps.

**Pitfalls.** Too few beads, beads clustered on one side, or overlapping beads at high tilt make the fit unreliable;
tilts seen by < 3 beads get interpolated shifts (not measured). Fiducial-less (patch-tracking) alignment is needed
when there are no beads.

**On the demo data.** The cell slab with 8 gold beads (plus ribosome-sized blobs that also serve as markers), with a
random 3 px (SD) shift added to every tilt.""",
    input_kind="stack", run=_al_run, demo=_al_demo, input_help=TILT_HELP,
    params=[Param("min_tilt", "Minimum tilt", "float", -60.0, "Tilt angle of the first image, degrees.", -90, 0, 0.5,
                  unit="deg"),
            Param("max_tilt", "Maximum tilt", "float", 60.0, "Tilt angle of the last image, degrees.", 0, 90, 0.5,
                  unit="deg"),
            Param("thickness", "Tomogram thickness", "int", 40, "z slices for the before/after reconstructions.", 4,
                  1000, 1, unit="px"),
            Param("bead_sigma", "Bead size (sigma)", "float", 1.5, "Gaussian blur matched to the bead radius, pixels "
                  "(about radius / 1.4).", 0.5, 10, 0.1, unit="px"),
            Param("counts", "Input is electron counts", "bool", True, "Tick for raw tilt images (beads dark).")],
    references=["Mastronarde D.N., Held S.R. (2017) Automated tilt series alignment and tomographic reconstruction in "
                "IMOD. J Struct Biol 197:102-113.",
                "Kremer J.R., Mastronarde D.N., McIntosh J.R. (1996) Computer visualization of three-dimensional image "
                "data using IMOD. J Struct Biol 116:71-76."],
    tags=["fiducials", "gold beads", "alignment"],
))
