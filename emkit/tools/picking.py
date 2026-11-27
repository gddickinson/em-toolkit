"""Single particle: particle picking (template matching, DoG) and particle extraction with normalisation."""
from __future__ import annotations

import numpy as np

from .. import core_particles as cp, synth_micro
from ..registry import Param, Tool, register
from ..results import Result
from ._common import pixel_param, unpack

AREA = "Single particle"
MIC_HELP = "One micrograph (motion-corrected sum): MRC, TIFF or PNG."


def _pick_demo():
    return synth_micro.cryo_micrograph((768, 768), 1.5, 50, df1=25000.0, dose=20.0, contaminants=2, seed=4)


def _common_params(threshold_param):
    return [pixel_param(1.5),
            Param("diameter", "Particle diameter", "float", 54.0, "Approximate diameter of the particle in A (the "
                  "longest dimension you expect).", 20, 2000, 1, unit="A"),
            Param("lowpass", "Low-pass before picking", "float", 20.0, "Remove detail finer than this (A) first: "
                  "pickers work on the overall blob, not on noise.", 0, 200, 1, unit="A"),
            Param("bin_factor", "Binning", "int", 2, "Average n x n pixels first (faster, less noise).", 1, 8, 1),
            Param("invert", "Particles are dark", "bool", True, "Tick for cryo-EM (protein darker than ice at "
                  "normal defocus); untick for negative stain (bright particles)."),
            threshold_param]


def _prep(data, pixel, diameter, lowpass, bin_factor, invert):
    img, truth = unpack(data)
    if truth:
        pixel = truth["pixel"]
        diameter = truth["diameter_px"] * pixel
    a = cp.prepare(img, pixel, lowpass, invert, bin_factor)
    return img, truth, a, diameter / (pixel * bin_factor)


def _report(res, a, xy, scores, truth, bin_factor, d_px, label):
    res.metric("Particles picked", len(xy), help="Peaks above the threshold.")
    ov = [{"x": xy[:, 0], "y": xy[:, 1], "color": "#3dff8f", "r": d_px / 2}]
    if truth:
        tr = truth["xy"] / bin_factor
        tp, fp, fn, _ = cp.match_points(xy, tr, d_px / 2)
        res.metric("Recall", tp / max(tp + fn, 1), help="Fraction of the true particles that were picked (a pick "
                   "counts if within half a diameter of a true centre).")
        res.metric("Precision", tp / max(tp + fp, 1), help="Fraction of picks that are real particles.")
        res.metric("F1 score", 2 * tp / max(2 * tp + fp + fn, 1), help="Harmonic mean of precision and recall.")
        ov.append({"x": tr[:, 0], "y": tr[:, 1], "color": "#ff3fa4", "r": 2})
        cands, cscore, _ = label
        pr = cp.precision_recall_curve(cands, cscore, tr, d_px / 2)
        if len(pr):
            res.plot("Precision and recall vs threshold", [
                {"name": "precision", "x": pr[:, 0], "y": pr[:, 1], "kind": "line"},
                {"name": "recall", "x": pr[:, 0], "y": pr[:, 2], "kind": "line"}], "score threshold", "fraction",
                "Lowering the threshold (moving left) finds more particles but admits more junk: pick the knee.")
    res.image("Picks on the filtered micrograph", a, "Green circles: picks (particle size). Magenta dots: true "
              "centres (demo only).", overlay=ov)
    res.table("Picks", ["x (px, full size)", "y (px, full size)", "score"],
              [(round(x * bin_factor, 1), round(y * bin_factor, 1), round(s, 3)) for (x, y), s in zip(xy, scores)])


def _tm_run(data, pixel, diameter, lowpass, bin_factor, invert, threshold, template):
    img, truth, a, d_px = _prep(data, pixel, diameter, lowpass, bin_factor, invert)
    tpl = cp.disc_template(d_px * 0.9, shape=template)
    xy, s, cc = cp.pick_template(a, tpl, threshold, d_px * 0.8)
    res = Result(title="Template-matching picker")
    cands, cs, _ = cp.pick_template(a, tpl, -1.0, d_px * 0.8)
    _report(res, a, xy, s, truth, bin_factor, d_px, (cands[:300], cs[:300], None))
    res.image("Cross-correlation map", cc, "Normalised cross-correlation with the template: bright = similar.",
              cmap="magma")
    res.image("Template", tpl, f"{template} reference, {d_px * 0.9:.1f} px across.")
    res.note("With a generic blob template, anything round and dark scores well (aggregates, contamination edges); "
             "real pipelines use 2-D class averages as templates, or a trained neural network (Topaz, crYOLO).")
    return res


register(Tool(
    id="pick_template", title="Particle picking: template matching", area=AREA, level="routine",
    summary="Find particles by normalised cross-correlation with a reference image, scored by precision and recall.",
    help="""**What it does.** Slides a reference image over the micrograph, computes the normalised cross-correlation
(NCC) at every position, and reports peaks above a threshold as particles.

**When to use it.** When you know roughly what the particle looks like: a sphere/disc for globular complexes, or
(in practice) 2-D class averages from a first round of picking.

**How it works.** The micrograph is binned, low-passed and inverted (so protein is bright). NCC(x) = sum over the
template of (I - mean_I)(T - mean_T) / (n sd_I sd_T), computed with FFTs (Lewis 1995), is between -1 and 1 and does
not depend on local brightness. Peaks closer than 0.8 diameters are suppressed (only the strongest kept).

**Pitfalls.** Template bias: a template finds things that look like the template, including noise ('Einstein from
noise'); always check 2-D classes. Edges of carbon and ice contamination score highly.

**On the demo data.** 50 ring-complex particles (54 A) in a simulated 2.5 um underfocus micrograph at 20 e/A^2
with two contamination blobs; picks are matched to the true positions.""",
    input_kind="image", run=_tm_run, demo=_pick_demo, input_help=MIC_HELP,
    params=_common_params(Param("threshold", "NCC threshold", "float", 0.4, "Minimum normalised cross-correlation "
                                "(0-1) to accept a pick. Raise to reject junk, lower to find faint particles.",
                                -1, 1, 0.01)) +
    [Param("template", "Template shape", "choice", "sphere", "Generic reference: projection of a sphere (bright "
           "centre) or a flat disc.", choices=["sphere", "disc"])],
    references=["Lewis J.P. (1995) Fast normalized cross-correlation. Vision Interface 95:120-123.",
                "Roseman A.M. (2004) FindEM: a fast, efficient program for automatic selection of particles from "
                "electron micrographs. J Struct Biol 145:91-99."],
    tags=["picking", "cross-correlation", "template"],
))


def _dog_run(data, pixel, diameter, lowpass, bin_factor, invert, threshold):
    img, truth, a, d_px = _prep(data, pixel, diameter, lowpass, bin_factor, invert)
    xy, s, z = cp.pick_dog(a, d_px, threshold)
    res = Result(title="Difference-of-Gaussians picker")
    cands, cs, _ = cp.pick_dog(a, d_px, -50)
    _report(res, a, xy, s, truth, bin_factor, d_px, (cands[:300], cs[:300], None))
    res.image("DoG response", z, "Band-pass at the particle size, in robust standard deviations.", cmap="magma")
    res.note("The DoG picker needs no template, so it has no template bias, but it picks any blob of the right size "
             "(including aggregates). It is a good first pass to make the 2-D classes that then serve as templates.")
    return res


register(Tool(
    id="pick_dog", title="Particle picking: difference of Gaussians", area=AREA, level="routine",
    summary="Reference-free picking of blobs of the particle's size with a difference-of-Gaussians filter.",
    help="""**What it does.** Enhances blobs of the particle's size with a difference of two Gaussian blurs and picks
the strongest local maxima.

**When to use it.** First picking of a new sample, when no template exists; checking how many particles a grid
square holds.

**How it works.** DoG = G(s1) * I - G(1.6 s1) * I is a band-pass that responds most to blobs of radius about
sqrt(2) x s1 x sqrt(1.6) (s1 set from the diameter). The response is expressed in robust SDs (median absolute
deviation), and peaks above `threshold` that are at least 0.8 diameters apart are kept.

**Pitfalls.** Size is the only criterion: ice contamination, aggregates and carbon edges of similar size are picked
too. Elongated particles respond weakly. Check the picks and clean them by 2-D classification.

**On the demo data.** Same micrograph as the template picker, so the two can be compared directly.""",
    input_kind="image", run=_dog_run, demo=_pick_demo, input_help=MIC_HELP,
    params=_common_params(Param("threshold", "Threshold", "float", 4.0, "Minimum DoG response in robust standard "
                                "deviations of the background.", 0.5, 50, 0.1)),
    references=["Voss N.R., Yoshioka C.K., Radermacher M., Potter C.S., Carragher B. (2009) DoG Picker and "
                "TiltPicker: software tools to facilitate particle selection in single particle electron microscopy. "
                "J Struct Biol 166:205-213."],
    tags=["picking", "DoG", "reference-free"],
))


# ---------------------------------------------------------------- extraction
def _ex_run(data, pixel, diameter, box_factor, invert, threshold, lowpass):
    img, truth = unpack(data)
    if truth:
        pixel = truth["pixel"]
        diameter = truth["diameter_px"] * pixel
    d_px = diameter / pixel
    box = int(2 * round(d_px * box_factor / 2))
    a = cp.prepare(img, pixel, lowpass, invert, 2)
    xy, s, _ = cp.pick_dog(a, d_px / 2, threshold)
    xy = xy * 2
    stack, kept = cp.extract(img, xy, box)
    parts = cp.normalise(stack, 0.5 * d_px * 1.05, invert=invert)
    res = Result(title="Particle extraction")
    res.metric("Particles extracted", len(parts), help="Picks far enough from the edge for a full box.")
    res.metric("Box size", box, "px", f"{box_factor} x the particle diameter, rounded to an even number.")
    if len(parts):
        b = parts.shape[1]
        yy, xx = np.indices((b, b)) - (b - 1) / 2
        bg = np.hypot(yy, xx) > 0.5 * d_px * 1.05
        res.metric("Background mean after normalisation", float(parts[:, bg].mean()), help="Should be 0.")
        res.metric("Background SD after normalisation", float(parts[:, bg].std()), help="Should be 1.")
    if truth and len(kept):
        tp, fp, fn, _ = cp.match_points(kept, truth["xy"], d_px / 2)
        res.metric("Extracted that are true particles", tp / max(len(kept), 1),
                   help="Fraction of boxes centred within half a diameter of a true particle (demo).")
    res.image("Extracted particles (first 48)", cp.montage(parts, 8, 48), "Each box scaled separately; protein "
              "bright (contrast inverted if 'particles are dark').")
    if len(parts):
        res.image("Average of all extracted", parts.mean(0), "Unaligned average: a round blob of the right size "
                  "means the picks are centred.", cmap="magma")
    res.table("Particles", ["#", "x (px)", "y (px)"], [(i, round(x, 1), round(y, 1)) for i, (x, y) in enumerate(kept)])
    res.note("Normalisation (background ring mean 0, SD 1, as RELION does) puts particles from micrographs with "
             "different ice thickness and dose on the same scale before 2-D classification.")
    return res


register(Tool(
    id="extract", title="Particle extraction and normalisation", area=AREA, level="routine",
    summary="Pick (DoG), box out particles and normalise each so its background has mean 0 and SD 1.",
    help="""**What it does.** Picks particles with the DoG picker, cuts a square box around each, and normalises
every box using the pixels outside the particle.

**When to use it.** After picking, before 2-D classification. Box size is usually 1.5-2 x the particle diameter, so
the CTF-delocalised signal (fringes) and enough background are included.

**How it works.** Boxes centred on picks that would cross the image edge are skipped. For each box, mean and SD of
the pixels outside a circle of the particle radius are computed; the box becomes (box - mean) / SD, inverted if the
particles are dark.

**Pitfalls.** A box that is too small cuts off CTF fringes (high-resolution signal lies outside the particle at
high defocus); too large includes neighbours. Picks near carbon edges give boxes with skewed backgrounds.

**On the demo data.** The picking micrograph; boxes are checked against the true particle positions.""",
    input_kind="image", run=_ex_run, demo=_pick_demo, input_help=MIC_HELP,
    params=[pixel_param(1.5),
            Param("diameter", "Particle diameter", "float", 54.0, "Approximate particle diameter in A.", 20, 2000, 1,
                  unit="A"),
            Param("box_factor", "Box / diameter", "float", 1.8, "Box side as a multiple of the diameter.", 1.1, 4, 0.1),
            Param("invert", "Particles are dark", "bool", True, "Tick for cryo-EM; untick for negative stain."),
            Param("threshold", "Picking threshold", "float", 4.0, "DoG threshold in robust SDs.", 0.5, 50, 0.1),
            Param("lowpass", "Low-pass for picking", "float", 20.0, "Only used for picking; boxes come from the raw "
                  "image.", 0, 200, 1, unit="A")],
    references=["Scheres S.H.W. (2012) RELION: implementation of a Bayesian approach to cryo-EM structure "
                "determination. J Struct Biol 180:519-530."],
    tags=["boxing", "normalisation", "particles"],
))
