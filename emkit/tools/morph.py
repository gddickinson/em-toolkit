"""Morphometry: particle/vesicle size distributions (negative stain) and organelle + membrane measurements."""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from .. import core_morph, core_particles as cp, synth_micro
from ..registry import Param, Tool, register
from ..results import Result
from ._common import pixel_param, unpack

AREA = "Morphometry"


# ---------------------------------------------------------------- particle / vesicle sizes
def _ps_demo():
    return synth_micro.negative_stain((512, 512), 4.0, 45, mean_d=180.0, cv=0.25, seed=0)


def _ps_run(data, pixel, min_diameter, smoothing, bright, split):
    img, truth = unpack(data)
    if truth:
        pixel = truth["pixel"]
    nm = pixel / 10.0
    lab = core_morph.segment_particles(img, smoothing, bright, min_diameter / nm, split)
    ms = core_morph.measure(lab, nm)
    d = np.array([m["diameter_nm"] for m in ms])
    res = Result(title="Particle size distribution")
    res.metric("Particles measured", len(ms), help="Objects not touching the image border and above the minimum size.")
    if len(d):
        res.metric("Mean diameter", float(d.mean()), "nm", "Equivalent-circle diameter: sqrt(4 area / pi).")
        res.metric("SD of diameter", float(d.std(ddof=1)) if len(d) > 1 else 0.0, "nm", "Spread of the sizes.")
        res.metric("Coefficient of variation", float(d.std(ddof=1) / d.mean()) if len(d) > 1 else 0.0, "",
                   "SD / mean: < 0.1 is a very uniform preparation, > 0.3 is heterogeneous.")
    bins = np.linspace(0, max(d.max() * 1.15 if len(d) else 1, 1), 16)
    series = [{"name": "measured", "x": 0.5 * (bins[1:] + bins[:-1]), "y": np.histogram(d, bins)[0], "kind": "bar"}]
    if truth:
        xy = np.array([[m["x"], m["y"]] for m in ms]).reshape(-1, 2)
        tp, fp, fn, pairs = cp.match_points(xy, truth["xy"], 8)
        if pairs:
            est = np.array([ms[i]["diameter_nm"] for i, _ in pairs])
            tru = np.array([truth["diam_A"][j] / 10 for _, j in pairs])
            res.metric("Size error vs truth (mean)", float(np.mean((est - tru) / tru) * 100), "%",
                       "Mean signed relative error of matched particles (negative = measured smaller).")
            res.metric("Size error vs truth (mean absolute)", float(np.mean(np.abs(est - tru) / tru) * 100), "%",
                       "Mean absolute relative error.")
            res.plot("Measured vs true diameter", [
                {"name": "particles", "x": tru, "y": est, "kind": "scatter"},
                {"name": "y = x", "x": [tru.min(), tru.max()], "y": [tru.min(), tru.max()], "kind": "line",
                 "dash": True}],
                "true diameter (nm)", "measured diameter (nm)")
        series.append({"name": "true (all simulated)", "x": 0.5 * (bins[1:] + bins[:-1]),
                       "y": np.histogram(truth["diam_A"] / 10, bins)[0], "kind": "bar"})
    res.plot("Size distribution", series, "diameter (nm)", "count")
    res.image("Image", img, "Negative stain: particles exclude the stain and look bright.")
    res.image("Segmentation", lab, "One colour per measured particle (border-touching ones excluded).", cmap="labels")
    res.table("Particles", ["#", "x (px)", "y (px)", "diameter (nm)", "area (nm^2)", "aspect ratio", "circularity"],
              [(m["label"], round(m["x"], 1), round(m["y"], 1), round(m["diameter_nm"], 2), round(m["area_nm2"], 1),
                round(m["aspect"], 3), round(m["circularity"], 3)) for m in ms])
    res.note("Negative stain flattens and can deform particles, and the stain boundary is not the particle surface: "
             "treat absolute sizes as approximate (here the threshold sits slightly inside the stain rim, so sizes "
             "read a few % small) and compare samples prepared the same way.")
    return res


register(Tool(
    id="particle_size", title="Particle / vesicle size distribution", area=AREA, level="routine",
    summary="Segment particles or vesicles in a negative-stain image and report their size distribution.",
    help="""**What it does.** Finds each particle (or vesicle, virus, liposome, nanoparticle), measures its
equivalent diameter, area and shape, and plots the size distribution.

**When to use it.** Negative-stain screening (is the sample monodisperse, aggregated, of the expected size?),
liposome and extracellular-vesicle sizing, nanoparticle QC.

**How it works.** Gaussian smoothing, Otsu's automatic threshold (bright objects for stain exclusion), hole filling
and a morphological opening; touching objects are split by a watershed on the distance transform; objects touching
the border or smaller than the minimum are removed. Diameter = sqrt(4 area / pi) x pixel size.

**Pitfalls.** The pixel size must be calibrated. Aggregates that the watershed does not split are counted as one big
particle; overlapping vesicles distort the counts. Thresholds are sensitive to uneven stain: check the
segmentation image.

**On the demo data.** 45 stain-excluding particles with log-normal diameters (mean 18 nm, CV 0.25) at 4 A/px;
matched particles are compared with their true diameters.""",
    input_kind="image", run=_ps_run, demo=_ps_demo,
    input_help="One micrograph (MRC, TIFF or PNG); negative stain (bright particles) or cryo (untick 'bright').",
    params=[pixel_param(4.0),
            Param("min_diameter", "Minimum diameter", "float", 6.0, "Objects smaller than this (nm) are ignored "
                  "(stain grains, noise).", 0.5, 1000, 0.5, unit="nm"),
            Param("smoothing", "Smoothing", "float", 1.5, "Gaussian blur before thresholding, pixels.", 0, 20, 0.1,
                  unit="px"),
            Param("bright", "Particles are bright", "bool", True, "Tick for negative stain (stain excluded); untick "
                  "for dark particles."),
            Param("split", "Split touching particles", "bool", True, "Separate touching objects with a "
                  "distance-transform watershed.")],
    references=["Otsu N. (1979) A threshold selection method from gray-level histograms. IEEE Trans Syst Man Cybern "
                "9:62-66.",
                "Scarff C.A., Fuller M.J.G., Thompson R.F., Iadanza M.G. (2018) Variations on negative stain electron "
                "microscopy methods: tools for tackling challenging systems. J Vis Exp 132:e57199."],
    tags=["negative stain", "size distribution", "vesicles"],
))


# ---------------------------------------------------------------- organelles and membranes
def _org_demo():
    return synth_micro.organelles((512, 512), 20.0, 5, membrane_nm=7.0, seed=0)


def _org_run(data, pixel, min_diameter, smoothing):
    img, truth = unpack(data)
    if truth:
        pixel = truth["pixel"]
    nm = pixel / 10.0
    lab = core_morph.segment_particles(img, smoothing, False, min_diameter / nm, split=False)
    res = Result(title="Organelle morphometry")
    rows, thick, profiles, refined = [], [], [], np.zeros_like(lab)
    for lbl in range(1, lab.max() + 1):
        d, prof = core_morph.membrane_profile(img, lab == lbl)
        fit = core_morph.fit_membrane(d, prof)
        if fit is None or not (0.5 < fit["fwhm_px"] < 20):
            continue
        m = ndi.gaussian_filter((lab == lbl).astype(float), 3.0) > 0.5
        sd = ndi.distance_transform_edt(~m) - ndi.distance_transform_edt(m)
        refined[sd <= fit["centre_px"]] = lbl  # outline moved onto the membrane centre
        thick.append(fit["fwhm_px"] * nm)
        profiles.append((lbl, d, prof, fit))
    ms = core_morph.measure(refined, nm)
    for mm in ms:
        t = next(f["fwhm_px"] * nm for lb, _, _, f in profiles if lb == mm["label"])
        rows.append((mm["label"], round(mm["area_nm2"]), round(mm["major_nm"], 1), round(mm["minor_nm"], 1),
                     round(mm["aspect"], 2), round(t, 2)))
    res.metric("Organelles measured", len(ms), help="Segmented objects with a fitted membrane profile.")
    if thick:
        res.metric("Membrane thickness (mean FWHM)", float(np.mean(thick)), "nm", "Full width at half maximum of "
                   "the dark membrane trough, averaged around each outline (includes imaging blur).")
    if truth and ms:
        res.metric("True membrane thickness", truth["membrane_nm"], "nm", "FWHM used in the simulation.")
        xy = np.array([[m["x"], m["y"]] for m in ms])
        txy = np.array([[t["x"], t["y"]] for t in truth["truth"]])
        _, _, _, pairs = cp.match_points(xy, txy, 30)
        if pairs:
            err = [ms[i]["area_nm2"] / truth["truth"][j]["area_nm2"] - 1 for i, j in pairs]
            res.metric("Area error vs truth (mean absolute)", float(np.mean(np.abs(err)) * 100), "%",
                       "Area inside the membrane centre line vs the simulated ellipse area.")
    res.image("Image", img, "Thin-section-like image: dark membranes, darker matrix, cristae.")
    res.image("Segmentation (outline on membrane centre)", refined, "One colour per organelle.", cmap="labels")
    if profiles:
        lb, d, prof, fit = profiles[0]
        res.plot(f"Membrane profile, organelle {lb}", [
            {"name": "mean intensity", "x": d * nm, "y": prof, "kind": "scatter"},
            {"name": "fit (step + Gaussian trough)", "x": d * nm, "y": fit["curve"], "kind": "line"}],
            "distance from outline (nm, negative = inside)", "intensity",
            "Every boundary pixel contributes; the trough width is the membrane thickness.")
    res.table("Organelles", ["#", "area (nm^2)", "major axis (nm)", "minor axis (nm)", "aspect ratio",
                             "membrane FWHM (nm)"], rows)
    res.note("Measured membrane thickness = true thickness blurred by the microscope, section tilt and pixel size: "
             "compare conditions imaged identically, and keep the section plane perpendicular to the membrane "
             "(oblique cuts look thicker). Double membranes (mitochondrial envelope, ~7 nm each) only separate when "
             "the pixel size is well below their spacing.")
    return res


register(Tool(
    id="organelle_morph", title="Organelle and membrane morphometry", area=AREA, level="routine",
    summary="Segment membrane-bounded organelles (e.g. mitochondrial cross-sections) and measure size, shape and "
            "membrane thickness.",
    help="""**What it does.** Segments organelles that are darker than the cytoplasm, measures area, major/minor axis
and aspect ratio, and estimates the apparent membrane thickness from the average intensity profile across each
outline.

**When to use it.** Thin-section TEM morphometry: mitochondrial size and shape (fission/fusion phenotypes), vesicle
and granule sizes, membrane thickness comparisons, cryo-ET slices.

**How it works.** Gaussian smoothing and Otsu threshold (dark objects), hole filling, small-object removal. For each
organelle, the signed distance to its smoothed outline is computed for every nearby pixel and intensities are
averaged in 0.25 px distance bins (all boundary directions at once). A baseline with a step plus a Gaussian trough
is fitted; FWHM = 2.355 sigma is the membrane thickness and the trough centre moves the outline onto the membrane
before areas are measured.

**Pitfalls.** Touching organelles merge (no splitting here); strongly stained cristae or ribosomes next to the
membrane change the profile; section obliquity widens membranes. Stereology (not single sections) is needed for
true 3-D volumes and numbers.

**On the demo data.** Five mitochondrion-like ellipses at 2 nm/px with a 7 nm (FWHM) membrane, darker matrix and
cristae, plus noise and cytoplasmic texture.""",
    input_kind="image", run=_org_run, demo=_org_demo,
    input_help="One TEM image (MRC, TIFF or PNG) with dark membranes and organelles darker than their surroundings.",
    params=[pixel_param(20.0),
            Param("min_diameter", "Minimum organelle size", "float", 60.0, "Objects smaller than this (nm, "
                  "equivalent diameter) are ignored.", 5, 10000, 1, unit="nm"),
            Param("smoothing", "Smoothing", "float", 3.0, "Gaussian blur before thresholding, pixels (larger merges "
                  "the membrane and matrix into one object).", 0.5, 20, 0.1, unit="px")],
    references=["Otsu N. (1979) A threshold selection method from gray-level histograms. IEEE Trans Syst Man Cybern "
                "9:62-66.",
                "Weibel E.R. (1979) Stereological Methods, Vol. 1: Practical Methods for Biological Morphometry. "
                "Academic Press."],
    tags=["mitochondria", "membrane thickness", "thin section"],
))
