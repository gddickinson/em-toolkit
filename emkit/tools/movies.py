"""Movies: whole-frame and patch-based motion correction, and dose weighting of dose-fractionated exposures."""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from .. import core_fft, core_motion, synth_movie
from ..registry import Param, Tool, register
from ..results import Result
from ._common import kv_param, pixel_param, unpack

AREA = "Movies"
MOVIE_HELP = "A dose-fractionated movie: multi-frame TIFF or MRC stack (.mrcs / .tif), frames x height x width, " \
             "gain-corrected counts."


def _rmse(a, b):
    return float(np.sqrt(((np.asarray(a) - np.asarray(b)) ** 2).sum(1).mean()))


def _truth_ref(truth):
    """Noise-free image at the mean position of the movie (what an ideal aligned sum looks like)."""
    if truth.get("fields"):
        mdy = np.mean([f[0] for f in truth["fields"]], 0)
        mdx = np.mean([f[1] for f in truth["fields"]], 0)
        yy, xx = np.indices(mdy.shape, dtype=float)
        return ndi.map_coordinates(truth["clean"], [yy - mdy, xx - mdx], order=3, mode="wrap")
    m = truth["shifts"].mean(0)
    return core_fft.fourier_shift(truth["clean"], m[0], m[1])


# ---------------------------------------------------------------- whole-frame
def _mc_demo():
    return synth_movie.movie((512, 512), 24, 1.5, 1.2, total=(7.0, -5.0), seed=1)


def _mc_run(data, pixel, bfactor, iterations, max_shift):
    stack, truth = unpack(data, "stack")
    if truth:
        pixel = truth["pixel"]
    if stack.ndim != 3 or len(stack) < 2:
        raise ValueError("motion correction needs a movie with at least 2 frames")
    sh = core_motion.align_frames(stack, pixel, bfactor, iterations, max_shift)
    _, total = core_motion.apply_shifts(stack, sh)
    raw = stack.sum(0)
    res = Result(title="Motion correction (whole frame)")
    path = np.hypot(*np.diff(sh, axis=0).T).sum()
    res.metric("Total drift (path length)", path * pixel, "A", "Sum of frame-to-frame displacements.")
    res.metric("Frames", len(stack), help="Number of movie frames aligned.")
    t = np.arange(len(sh))
    series = [{"name": "estimated x", "x": t, "y": sh[:, 1] * pixel, "kind": "line", "color": "var(--accent)"},
              {"name": "estimated y", "x": t, "y": sh[:, 0] * pixel, "kind": "line", "color": "var(--accent2)"}]
    if truth:
        tr = truth["shifts"] - truth["shifts"].mean(0)
        res.metric("Trajectory error (RMS)", _rmse(sh, tr), "px", "Root-mean-square distance between estimated and "
                   "true frame positions (both relative to their mean).")
        ref = _truth_ref(truth)
        res.metric("Correlation with truth: raw sum", core_fft.correlation(raw, ref),
                   help="Sum of the unaligned frames vs the noise-free image.")
        res.metric("Correlation with truth: aligned sum", core_fft.correlation(total, ref),
                   help="Sum after motion correction vs the noise-free image.")
        series += [{"name": "true x (dots)", "x": t, "y": tr[:, 1] * pixel, "kind": "scatter",
                    "color": "var(--accent)"},
                   {"name": "true y (dots)", "x": t, "y": tr[:, 0] * pixel, "kind": "scatter",
                    "color": "var(--accent2)"}]
        k, c0 = core_motion.shell_correlation(raw, ref, pixel)
        _, c1 = core_motion.shell_correlation(total, ref, pixel)
        res.plot("Correlation with truth by resolution", [
            {"name": "raw sum", "x": k, "y": c0, "kind": "line"},
            {"name": "aligned sum", "x": k, "y": c1, "kind": "line"}],
            "spatial frequency (1/A)", "correlation", "Motion blurs high frequencies first: alignment recovers them.")
    res.plot("Trajectory", series, "frame", "shift (A)",
             "Typical beam-induced motion: fast in the first frames, then slower.")
    res.image("Raw sum (no alignment)", core_fft.bandpass(raw, pixel, 0, 8)[0],
              "Low-passed to 8 A for display: blurred.")
    res.image("Aligned sum", core_fft.bandpass(total, pixel, 0, 8)[0], "The same after alignment: sharper particles.")
    res.table("Frame shifts", ["frame", "dx (px)", "dy (px)"],
              [(i, round(x, 3), round(y, 3)) for i, (y, x) in enumerate(sh)])
    return res


register(Tool(
    id="motion_correct", title="Beam-induced motion correction", area=AREA, level="routine",
    summary="Align the frames of a dose-fractionated movie to each other and sum them (MotionCor-style).",
    help="""**What it does.** Measures how far each movie frame has moved and adds the frames back in register, so the
summed micrograph is sharp.

**When to use it.** The first step for every cryo-EM movie. The electron beam makes the ice move by several
Angstrom during an exposure (beam-induced motion) and the stage drifts; without correction the high-resolution
signal is blurred away.

**How it works.** Frames are Fourier transformed once. Each frame is cross-correlated with the sum of all other
(current-shift) frames, the correlation is low-passed by exp(-B k^2/4) to suppress noise, the peak is located with
sub-pixel parabolic interpolation, and the loop repeats until shifts change by < 0.01 px. Frames are shifted with
the Fourier shift theorem (no interpolation blur) and summed.

**Pitfalls.** Very low dose per frame gives noisy shifts (increase B or group frames). A strong fixed pattern from an
un-gain-corrected detector pulls every shift to zero. Motion that differs across the image needs patch alignment.

**On the demo data.** 24 frames at 1.2 e/A^2 each, with a known trajectory (8.6 px net drift); estimated vs true
frame positions are plotted and scored.""",
    input_kind="stack", run=_mc_run, demo=_mc_demo, input_help=MOVIE_HELP,
    params=[pixel_param(1.5),
            Param("bfactor", "B-factor for alignment", "float", 150.0, "Low-pass applied to the cross-correlation "
                  "(A^2). Larger = smoother, more robust at very low dose but less precise.", 0, 5000, 10, unit="A^2"),
            Param("iterations", "Iterations", "int", 6, "Maximum refinement rounds (stops early once converged).",
                  1, 30, 1),
            Param("max_shift", "Maximum shift", "float", 40.0, "Largest frame displacement searched, pixels.",
                  1, 500, 1,
                  unit="px")],
    references=["Li X., Mooney P., Zheng S., et al. (2013) Electron counting and beam-induced motion correction "
                "enable near-atomic-resolution single-particle cryo-EM. Nat Methods 10:584-590.",
                "Zheng S.Q., Palovcak E., Armache J.-P., et al. (2017) MotionCor2: anisotropic correction of "
                "beam-induced motion for improved cryo-electron microscopy. Nat Methods 14:331-332."],
    tags=["drift", "MotionCor2", "alignment"],
))


# ---------------------------------------------------------------- patch-based
def _mp_demo():
    return synth_movie.movie((384, 384), 16, 1.5, 2.0, total=(5.0, -3.0), rotation_deg=2.0, seed=4)


def _mp_run(data, pixel, n_patches, bfactor):
    stack, truth = unpack(data, "stack")
    if truth:
        pixel = truth["pixel"]
    if stack.ndim != 3 or len(stack) < 2:
        raise ValueError("motion correction needs a movie with at least 2 frames")
    if min(stack.shape[1:]) / n_patches < 48:
        raise ValueError("patches would be smaller than 48 px: use fewer patches")
    r = core_motion.patch_align(stack, pixel, int(n_patches), bfactor)
    res = Result(title="Patch-based (local) motion correction")
    ps = r["patch_shifts"]
    local_range = float(np.abs(ps[-1] - ps[0]).max())
    res.metric("Largest local deviation", local_range * pixel, "A", "Largest residual motion of any patch after "
               "whole-frame alignment (last vs first frame).")
    if truth:
        ref = _truth_ref(truth)
        res.metric("Correlation with truth: global only", core_fft.correlation(r["global_sum"], ref),
                   help="Whole-frame alignment only.")
        res.metric("Correlation with truth: global + local", core_fft.correlation(r["sum"], ref),
                   help="After the bilinear local-motion model is applied.")
        k, c0 = core_motion.shell_correlation(r["global_sum"], ref, pixel)
        _, c1 = core_motion.shell_correlation(r["sum"], ref, pixel)
        res.plot("Correlation with truth by resolution", [
            {"name": "global only", "x": k, "y": c0, "kind": "line"},
            {"name": "global + local", "x": k, "y": c1, "kind": "line"}], "spatial frequency (1/A)", "correlation",
            "Local correction helps most at high resolution, where a few pixels of residual motion matter.")
    scale = 10.0
    series = []
    for j, (cx, cy) in enumerate(r["centres"]):
        series.append({"name": "patch track" if j == 0 else "", "x": cx + scale * ps[:, j, 1],
                       "y": -(cy + scale * ps[:, j, 0]), "kind": "line", "color": "var(--accent2)"})
        series.append({"name": "", "x": [cx + scale * ps[-1, j, 1]], "y": [-(cy + scale * ps[-1, j, 0])],
                       "kind": "scatter",
                       "color": "var(--accent)"})
    res.plot("Residual motion per patch (x10)", series, "x (px)", "-y (px)",
             "Each track starts at its patch centre and shows the residual drift magnified 10x; dots = last frame. "
             "A swirl pattern = the field is rotating.")
    res.image("Aligned sum (global + local)", core_fft.bandpass(r["sum"], pixel, 0, 8)[0], "Low-passed to 8 A.")
    res.table("Bilinear model per frame", ["frame", "dy c0", "dy cx", "dy cy", "dx c0", "dx cx", "dx cy"],
              [(f, *np.round(r["coeffs"][f, 0, :3], 3), *np.round(r["coeffs"][f, 1, :3], 3))
               for f in range(len(stack))],
              "shift(x, y) = c0 + cx x + cy y + cxy x y with x, y in [-1, 1] across the image (cxy not shown).")
    return res


register(Tool(
    id="motion_patch", title="Patch-based (local) motion correction", area=AREA, level="advanced",
    summary="Correct motion that differs across the image by aligning patches and fitting a smooth shift field.",
    help="""**What it does.** After whole-frame alignment, divides the movie into overlapping patches, aligns each
patch's frames, fits a smooth function of position to the patch shifts in every frame and moves every pixel by its
own shift.

**When to use it.** High-resolution single-particle data: beam-induced motion is not uniform (the ice 'doming',
rotating or wrinkling), so one shift per frame leaves residual blur, worst at the edges of the image.

**How it works.** Patch trajectories come from the same iterative cross-correlation as whole-frame alignment (with a
stronger B-factor, as patches hold less signal). Per frame and axis, the shifts are fitted with
shift(x, y) = c0 + c1 x + c2 y + c3 x y (MotionCor2 uses a polynomial in x, y and time); each frame is then
resampled with cubic interpolation and summed.

**Pitfalls.** Small patches at low dose give noisy shifts that the smooth model only partly tames; very few
particles in a patch (empty ice) give no signal at all. Do not use more patches than the signal supports.

**On the demo data.** A 16-frame movie whose field rotates by 2 deg during the exposure (edge pixels move ~5 px more
than the centre) on top of a global drift.""",
    input_kind="stack", run=_mp_run, demo=_mp_demo, input_help=MOVIE_HELP,
    params=[pixel_param(1.5),
            Param("n_patches", "Patches per side", "int", 3, "The image is split into n x n overlapping patches.",
                  2, 7, 1),
            Param("bfactor", "B-factor for patch alignment", "float", 500.0, "Low-pass of the patch "
                  "cross-correlations (A^2); larger than for whole frames because patches are noisier.", 0, 5000, 10,
                  unit="A^2")],
    references=["Zheng S.Q., Palovcak E., Armache J.-P., et al. (2017) MotionCor2: anisotropic correction of "
                "beam-induced motion for improved cryo-electron microscopy. Nat Methods 14:331-332.",
                "Rubinstein J.L., Brubaker M.A. (2015) Alignment of cryo-EM movies of individual particles by "
                "optimization of image translations. J Struct Biol 192:188-195."],
    tags=["local motion", "MotionCor2", "patches"],
))


# ---------------------------------------------------------------- dose weighting
def _dw_demo():
    return synth_movie.movie((512, 512), 30, 1.0, 1.5, total=(0.0, 0.0), seed=6)


def _dw_run(data, pixel, dose_per_frame, kv, pre_exposure):
    stack, truth = unpack(data, "stack")
    if truth:
        pixel, dose_per_frame = truth["pixel"], truth["dose_per_frame"]
    w, q = core_motion.dose_weighted_sum(stack, dose_per_frame, pixel, float(kv), pre_exposure)
    plain = stack.sum(0)
    plain = plain - plain.mean()
    res = Result(title="Dose weighting")
    res.metric("Total exposure", pre_exposure + len(stack) * dose_per_frame, "e/A^2", "Electrons per square Angstrom "
               "over the whole movie.")
    kk = np.linspace(0.01, 0.5 / pixel, 300)
    ne = core_motion.critical_exposure(kk, float(kv))
    res.plot("Critical exposure (Grant & Grigorieff 2015)", [{"name": "Ne(k)", "x": 1 / kk, "y": ne, "kind": "line"}],
             "resolution (A)", "critical exposure (e/A^2)",
             "After Ne electrons/A^2 the signal at that resolution has faded to 1/e: 3 A detail is gone after "
             "~10 e/A^2, "
             "20 A detail survives > 100 e/A^2.", logx=True)
    nf = len(stack)
    sel = sorted({0, nf // 4, nf // 2, nf - 1})
    wcurves = [{"name": f"frame {f + 1} ({pre_exposure + (f + 0.5) * dose_per_frame:.0f} e/A^2)", "x": kk,
                "y": np.exp(-(pre_exposure + (f + 0.5) * dose_per_frame) / (2 * ne)), "kind": "line"} for f in sel]
    res.plot("Frame weights", wcurves, "spatial frequency (1/A)", "weight",
             "Early frames keep their high-resolution content; late frames contribute only low resolution.")
    if truth:
        k, c0 = core_motion.shell_correlation(plain, truth["clean"], pixel)
        _, c1 = core_motion.shell_correlation(w, truth["clean"], pixel)
        band = (k > 1 / 8) & (k < 1 / 3)
        res.metric("High-resolution correlation (8-3 A): plain sum", float(np.mean(c0[band])),
                   help="Mean correlation with the undamaged noise-free image between 8 and 3 A.")
        res.metric("High-resolution correlation (8-3 A): dose-weighted", float(np.mean(c1[band])),
                   help="The same for the dose-weighted sum.")
        res.plot("Correlation with truth by resolution", [
            {"name": "plain sum", "x": k, "y": c0, "kind": "line"},
            {"name": "dose-weighted", "x": k, "y": c1, "kind": "line"}], "spatial frequency (1/A)", "correlation",
            "Weighting stops damaged late frames from diluting high-resolution signal.")
    res.image("Dose-weighted sum", core_fft.display(w),
              "Looks slightly softer by eye (late frames' fine noise removed).")
    res.note("Dose weighting does not remove frames; it gives each spatial frequency of each frame a weight matched "
             "to how much undamaged signal it still holds, so a long exposure keeps its low-resolution contrast "
             "(good for picking and alignment) without losing high-resolution signal.")
    return res


register(Tool(
    id="dose_weight", title="Dose weighting (exposure filter)", area=AREA, level="advanced",
    summary="Weight each frame's spatial frequencies by how much radiation damage they have suffered.",
    help="""**What it does.** Sums an aligned movie with frequency-dependent frame weights so that early, undamaged
frames supply the high-resolution information and all frames supply low resolution.

**When to use it.** After motion correction of every cryo-EM movie used for high-resolution work (MotionCor2,
RELION and cryoSPARC do it by default).

**How it works.** Radiation damage destroys fine detail first. Grant & Grigorieff (2015) measured the critical
exposure Ne(k) = 0.245 k^-1.665 + 2.81 e/A^2 (300 kV; x0.8 at 200 kV); a frame recorded after N e/A^2 keeps
amplitude q = exp(-N / (2 Ne(k))). The weighted sum is Sum q_f F_f / sqrt(Sum q_f^2) (x sqrt(n) here, to keep the
noise power equal to a plain sum for comparison).

**Pitfalls.** The dose per frame must be correct (e/A^2, not e/px): too high a value throws away good signal.
Frames must already be aligned. The Ne curve was measured on one specimen; others differ somewhat.

**On the demo data.** 30 aligned frames at 1.5 e/A^2 (45 e/A^2 total) simulated with radiation damage following
the same Ne(k) model (so the demo tests the implementation, not the damage model).""",
    input_kind="stack", run=_dw_run, demo=_dw_demo, input_help="An aligned movie (frames x height x width) as "
    "multi-frame TIFF or MRC stack.",
    params=[pixel_param(1.0),
            Param("dose_per_frame", "Dose per frame", "float", 1.5, "Electron exposure per frame in e/A^2 "
                  "(total dose / number of frames).", 0.01, 50, 0.01, unit="e/A^2"),
            kv_param(),
            Param("pre_exposure", "Pre-exposure", "float", 0.0, "Dose received before the first frame (e.g. from "
                  "focusing on the area), e/A^2.", 0, 200, 0.5, unit="e/A^2")],
    references=["Grant T., Grigorieff N. (2015) Measuring the optimal exposure for single particle cryo-EM using a "
                "2.6 A reconstruction of rotavirus VP6. eLife 4:e06980."],
    tags=["radiation damage", "exposure filter", "dose"],
))
