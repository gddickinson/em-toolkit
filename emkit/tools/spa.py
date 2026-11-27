"""Single particle: 2-D classification, Fourier shell/ring correlation, and projections of a 3-D model."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import adjusted_rand_score

from .. import core_class2d as c2, core_ctf, core_fft, core_fsc, synth_phantoms as ph
from ..core_particles import montage
from ..registry import Param, Tool, register
from ..results import Result
from ._common import pixel_param, unpack

AREA = "Single particle"
CLASS_COLOURS = ["var(--accent)", "var(--accent2)", "var(--accent3)", "#c6d4ee", "#ff8f6b", "#3dff8f"]


# ---------------------------------------------------------------- 2-D classification
def _c2_demo():
    return ph.particle_stack(400, 48, 4, snr=0.1, seed=1)


def _c2_run(data, n_classes, iterations, mask_diameter, angular_step):
    stack, truth = unpack(data, "stack")
    if stack.ndim != 3 or stack.shape[1] != stack.shape[2]:
        raise ValueError("expected a stack of square particle images (n, box, box)")
    b = stack.shape[1]
    r = c2.classify(stack, int(n_classes), int(iterations), mask_diameter / 2 if mask_diameter else None,
                    int(round(360 / float(angular_step))))
    lab = r["labels"]
    res = Result(title="2-D classification")
    sizes = np.bincount(lab, minlength=int(n_classes))
    res.metric("Particles", len(stack), help="Images classified.")
    res.metric("Largest class", int(sizes.max()), help="Members of the most populated class.")
    rows = []
    if truth:
        ari = adjusted_rand_score(truth["labels"], lab)
        res.metric("Adjusted Rand index", ari, help="Agreement between found classes and true views: 1 = perfect, "
                   "0 = chance.")
        purity = sum(np.bincount(truth["labels"][lab == k]).max() for k in range(int(n_classes)) if (lab == k).any())
        res.metric("Purity", purity / len(lab),
                   help="Fraction of particles in a class dominated by their own true view.")
    for k in range(int(n_classes)):
        m = lab == k
        row = [k + 1, int(m.sum()), round(float(r["scores"][m].mean()) if m.any() else 0, 3)]
        if truth:
            ccs = [c2.best_match_cc(r["averages"][k], v) for v in truth["views"]]
            j = int(np.argmax(ccs))
            row += [ph.CLASS_VIEWS[j][0], round(ccs[j], 3)]
        rows.append(row)
    cols = ["class", "particles", "mean score"] + (["best matching true view", "correlation"] if truth else [])
    res.image("Class averages", montage(r["averages"], min(int(n_classes), 6), 50, pad=3), "One average per class, "
              "sorted by class number; bright = protein.")
    res.image("Raw particles (first 24)", montage(stack, 8, 24), f"Single particles at this SNR: "
              f"{format(truth['snr'], '.2f') if truth else 'unknown'} (signal variance / noise variance).")
    if truth:
        res.image("True views", montage(truth["views"], len(truth["views"]), 10, pad=3), "The noise-free views that "
                  "generated the demo stack.")
    res.table("Classes", cols, rows)
    pcs = r["pcs"]
    res.plot("Rotation-invariant features (PC1 vs PC2)", [
        {"name": f"class {k + 1}", "x": pcs[lab == k, 0], "y": pcs[lab == k, 1], "kind": "scatter",
         "color": CLASS_COLOURS[k % 6]}
        for k in range(int(n_classes))], "PC1", "PC2",
        "Each dot is a particle; well-separated clouds mean distinct views.")
    hist = np.array(r["history"])
    res.plot("Class sizes per iteration", [{"name": f"class {k + 1}", "x": np.arange(len(hist)), "y": hist[:, k],
                                            "kind": "line", "color": CLASS_COLOURS[k % 6]}
                                           for k in range(int(n_classes))],
             "iteration (0 = k-means)", "particles", "Flat lines = converged.")
    res.note("Read class averages for heterogeneity: distinct views of one complex are expected, but a class that "
             "matches no view of your model (a smaller species, a broken complex) is a sample problem. Hard "
             f"assignment at very low SNR (< 0.05) mixes similar views (box {b} px).")
    return res


register(Tool(
    id="class2d", title="2-D classification", area=AREA, level="advanced",
    summary="Group particle images by view and average them (invariant features + k-means, then multi-reference "
            "alignment).",
    help="""**What it does.** Sorts thousands of noisy particle images into classes of similar views, aligns them
in-plane and averages each class, turning invisible single particles into clear 2-D projections.

**When to use it.** After extraction: to remove junk, to see whether the sample is homogeneous (one complex, many
views) or heterogeneous (several species, broken complexes), and to judge preferred orientation.

**How it works.** Particles are normalised, masked and centred on the rotational average of the stack. Each is
resampled in polar coordinates; the magnitudes of its Fourier coefficients along the angle do not change when the
particle rotates, so they are rotation-invariant features. PCA + k-means groups them; each group seeds a reference.
Multi-reference alignment then compares every particle with every reference at all in-plane angles (fast polar
cross-correlation), assigns it to the best, rotates it into register and re-averages, for `iterations` rounds.

**Pitfalls.** The number of classes is a choice, not a result: too few merges species, too many splits views.
Hard assignment degrades at very low SNR (RELION and cryoSPARC use soft, probabilistic assignment). Mirror views and
large shifts are not searched here.

**On the demo data.** 400 particles (48 px) of four views at SNR 0.1: top, side and tilted views of the ring complex
and a dimer (a second species). Found classes are compared with the true labels.""",
    input_kind="stack", run=_c2_run, demo=_c2_demo,
    input_help="A particle stack: multi-frame TIFF or MRC (.mrcs), n x box x box, protein bright, roughly centred.",
    params=[Param("n_classes", "Number of classes", "int", 4, "How many classes to form (K).", 2, 50, 1),
            Param("iterations", "Alignment iterations", "int", 5, "Rounds of multi-reference alignment after k-means.",
                  0, 30, 1),
            Param("mask_diameter", "Mask diameter", "float", 40.0, "Diameter of the circular mask in pixels; noise "
                  "outside it is ignored. 0 = 0.84 x box.", 0, 1000, 1, unit="px"),
            Param("angular_step", "Angular step", "choice", "5", "In-plane rotation sampling, degrees.",
                  choices=["2", "5", "10", "15"], unit="deg")],
    references=["Schatz M., van Heel M. (1990) Invariant classification of molecular views in electron micrographs. "
                "Ultramicroscopy 32:255-264.",
                "Penczek P., Radermacher M., Frank J. (1992) Three-dimensional reconstruction of single particles "
                "embedded in ice. Ultramicroscopy 40:33-53.",
                "Scheres S.H.W. (2012) RELION: implementation of a Bayesian approach to cryo-EM structure "
                "determination. J Struct Biol 180:519-530."],
    tags=["classification", "class averages", "heterogeneity"],
))


# ---------------------------------------------------------------- FSC / FRC
def _fsc_demo():
    n, pixel = 64, 1.2
    truth = ph.pseudo_atoms(n, seed=3)
    k = np.sqrt(sum(g ** 2 for g in np.meshgrid(*[np.fft.fftfreq(n, pixel)] * 3, indexing="ij")))
    sig = np.real(np.fft.ifftn(np.fft.fftn(truth) * np.exp(-100.0 * k ** 2 / 4)))
    rng = np.random.default_rng(7)
    sd = sig.std()
    return {"half1": sig + rng.normal(0, sd, sig.shape), "half2": sig + rng.normal(0, sd, sig.shape),
            "truth": truth, "pixel": pixel}


def _fsc_run(data, pixel, mask_radius):
    if not isinstance(data, dict) or "half1" not in data:
        raise ValueError("FSC needs two half-maps (half1, half2)")
    h1, h2 = np.asarray(data["half1"], float), np.asarray(data["half2"], float)
    truth = data.get("truth")
    if truth is not None:
        pixel = data["pixel"]
    m = core_fsc.soft_mask(h1.shape, mask_radius, 4.0) if mask_radius > 0 else 1.0
    f = core_fsc.fsc(h1 * m, h2 * m, pixel)
    k, c, n = f["k"], f["fsc"], f["n"]
    hb = core_fsc.half_bit(n)
    r143, _ = core_fsc.crossing(k, c, 0.143)
    rhb, _ = core_fsc.crossing(k, c, hb)
    r05, _ = core_fsc.crossing(k, c, 0.5)
    res = Result(title="Fourier shell correlation" if h1.ndim == 3 else "Fourier ring correlation")
    res.metric("Resolution (FSC = 0.143)", r143, "A", "Gold-standard criterion for independent half-maps "
               "(Rosenthal & Henderson 2003). Empty = the curve never drops below 0.143 (limited by Nyquist).")
    res.metric("Resolution (1/2-bit)", rhb, "A", "Information-based criterion (van Heel & Schatz 2005).")
    res.metric("Resolution (FSC = 0.5)", r05, "A", "Older, more conservative criterion between half-maps.")
    series = [{"name": "FSC (half-maps)", "x": k[1:], "y": c[1:], "kind": "line", "color": "var(--accent)"},
              {"name": "0.143", "x": [k[1], k[-1]], "y": [0.143, 0.143], "kind": "line", "dash": True, "width": 1,
               "color": "#c6d4ee"},
              {"name": "1/2-bit", "x": k[1:], "y": hb[1:], "kind": "line", "dash": True, "width": 1,
               "color": "var(--accent3)"}]
    if truth is not None:
        ft = core_fsc.fsc((h1 + h2) / 2 * m, truth * m, pixel)
        rt, _ = core_fsc.crossing(ft["k"], ft["fsc"], 0.5)
        res.metric("True resolution (full map vs truth = 0.5)", rt, "A", "Demo only: where the averaged map's "
                   "correlation with the true structure falls to 0.5; the 0.143 half-map value should match it.")
        series.append({"name": "full map vs truth", "x": ft["k"][1:], "y": ft["fsc"][1:], "kind": "line",
                       "color": "var(--accent2)"})
        series.append({"name": "predicted sqrt(2FSC/(1+FSC))", "x": k[1:], "y": core_fsc.c_ref(c[1:]), "kind": "line",
                       "dash": True, "color": "#ff8f6b"})
    res.plot("FSC curve", series, "spatial frequency (1/A)", "correlation",
             "Resolution is read where the curve crosses a threshold; the dip near zero frequency should not occur.")
    sl = (lambda v: v[v.shape[0] // 2]) if h1.ndim == 3 else (lambda v: v)
    res.image("Half-map 1 (central section)", sl(h1), "Noisy half-map (each half has independent noise).")
    if truth is not None:
        res.image("True structure (central section)", sl(truth), "The map both halves were generated from.")
    res.table("FSC by shell", ["shell", "k (1/A)", "resolution (A)", "FSC", "1/2-bit threshold", "voxels"],
              [(i, round(k[i], 4), round(1 / k[i], 2) if k[i] > 0 else None, round(c[i], 4), round(hb[i], 4), int(n[i]))
               for i in range(1, len(k))])
    res.note("The half-maps must be refined independently from the start ('gold standard'); otherwise noise is "
             "correlated and the FSC overstates the resolution. Tight masks also inflate it: compare masked and "
             "unmasked curves and use phase-randomisation (Chen et al. 2013) on real data.")
    return res


register(Tool(
    id="fsc", title="Resolution: Fourier shell / ring correlation", area=AREA, level="advanced",
    summary="Measure map resolution by correlating two independent half-maps shell by shell (0.143 and 1/2-bit).",
    help="""**What it does.** Compares two independently reconstructed half-maps (3-D) or half-set averages (2-D)
frequency shell by frequency shell and reports the resolution at which they stop agreeing.

**When to use it.** Every final reconstruction; also 2-D class averages (FRC) and tomographic subtomogram averages.

**How it works.** FSC(k) = Re sum F1 F2* / sqrt(sum |F1|^2 sum |F2|^2) over the voxels in each shell. Signal agrees
between halves, noise does not, so the curve falls from 1 towards 0 as noise takes over. The 0.143 threshold for
half-maps corresponds to a correlation of 0.5 between the full map and the truth, because
C_ref = sqrt(2 FSC / (1 + FSC)). The 1/2-bit curve T(n) = (0.2071 + 1.9102/sqrt(n)) / (1.2071 + 0.9102/sqrt(n))
accounts for the few voxels in low-frequency shells.

**Pitfalls.** Masks with sharp edges create correlation; non-independent halves (shared reference) inflate the
resolution. A global number hides local variation (local resolution maps). Resolution is not quality: a 3 A map
of the wrong structure is still wrong.

**On the demo data.** A 64^3 'pseudo-atom' map (1.2 A/voxel) blurred by B = 100 A^2, with independent white noise in
each half; the half-map 0.143 resolution is compared with the true 0.5 crossing of the full map vs the truth.""",
    input_kind="halves", run=_fsc_run, demo=_fsc_demo,
    input_help="Two half-maps: a .npz with arrays half1 and half2 (2-D or 3-D, same cubic shape), or a 2-section "
               "TIFF/MRC holding two 2-D half-set averages.",
    params=[pixel_param(1.2),
            Param("mask_radius", "Mask radius", "float", 0.42, "Soft spherical mask radius as a fraction of the box "
                  "(0 = no mask). Masking removes noise around the particle but can inflate the FSC if tight.",
                  0, 0.5, 0.01)],
    references=["Rosenthal P.B., Henderson R. (2003) Optimal determination of particle orientation, absolute hand, "
                "and contrast loss in single-particle electron cryomicroscopy. J Mol Biol 333:721-745.",
                "van Heel M., Schatz M. (2005) Fourier shell correlation threshold criteria. J Struct Biol "
                "151:250-262.",
                "Chen S., McMullan G., Faruqi A.R., et al. (2013) High-resolution noise substitution to measure "
                "overfitting and validate resolution in 3D structure determination by single particle electron "
                "cryomicroscopy. Ultramicroscopy 135:24-35."],
    tags=["resolution", "FSC", "gold standard"],
))


# ---------------------------------------------------------------- 3-D -> 2-D projection
def _pj_demo():
    v, sp = ph.ring_complex(64)
    return {"volume": v, "spheres": sp}


def _pj_run(data, rot, tilt, psi, apply_ctf, defocus, pixel):
    vol, truth = unpack(data, "volume")
    if vol.ndim != 3:
        raise ValueError("projection needs a 3-D volume (z, y, x), e.g. a multi-page TIFF or an MRC map")
    p = ph.project(vol, rot, tilt, psi)
    res = Result(title="Projection of a 3-D model")
    if truth:
        ana = ph.analytic_projection(truth["spheres"], p.shape, ph.euler_matrix(rot, tilt, psi))
        res.metric("Correlation with exact projection", core_fft.correlation(p, ana), help="Numerical projection "
                   "(rotate + sum along z) vs the analytical projection of the spheres the model is made of.")
        res.metric("Max error / max value", float(np.abs(p - ana).max() / ana.max()), help="Largest pixel "
                   "difference relative to the brightest pixel (voxelisation and interpolation error).")
    res.metric("Euler angles", f"{rot:g}, {tilt:g}, {psi:g}", "deg", "rot, tilt, psi (ZYZ convention, as RELION).")
    res.image("Projection", p, f"Projection along the beam after rotating the model by ({rot:g}, {tilt:g}, {psi:g}).",
              cmap="magma")
    gallery = [ph.project(vol, *a) for a in ((0, 0, 0), (0, 90, 0), (0, 45, 0), (90, 90, 0))]
    res.image("Gallery: top, side, 45 deg, side rotated", montage(gallery, 4, 4, pad=2),
              "The same object seen from different directions: why single particles give different 2-D classes.")
    res.image("Central slice of the model", vol[vol.shape[0] // 2], "z section through the middle of the volume.")
    if apply_ctf:
        c = core_ctf.ctf_2d(p.shape, pixel, 300.0, 2.7, defocus * 1e4, None, 0, 0.07)
        img = 1 + 2 * 0.02 * np.real(np.fft.ifft2(np.fft.fft2(p) * c))
        res.image(f"With CTF ({defocus:g} um underfocus)", img, "What the projection looks like in a cryo-EM image "
                  "without noise: dark protein, light fringes.")
    res.note("A projection is the line integral of density along the beam (the projection-slice theorem says its "
             "Fourier transform is a central slice of the 3-D Fourier transform). Reconstruction runs this in "
             "reverse: many views with known angles fill 3-D Fourier space.")
    return res


register(Tool(
    id="project", title="2-D projection of a 3-D model", area=AREA, level="routine",
    summary="Rotate a 3-D map by Euler angles and project it, optionally through a CTF, to see what particles "
            "look like.",
    help="""**What it does.** Rotates a 3-D density map by Euler angles (rot, tilt, psi) and sums it along the beam
direction, giving the 2-D image a particle in that orientation would produce.

**When to use it.** Understanding class averages (which view is this?), making templates for picking, checking a
model against 2-D classes, and teaching the projection-slice theorem.

**How it works.** The map is resampled after the ZYZ rotation R = Rz(psi) Ry(tilt) Rz(rot) with trilinear
interpolation, then summed along z. With `apply_ctf`, the projection is imaged through a 300 kV CTF in the
weak-phase approximation.

**Pitfalls.** Euler conventions differ between programs (RELION/ cryoSPARC: ZYZ; others: ZXZ). Interpolation blurs
slightly; very small maps show voxel steps.

**On the demo data.** A made-up 'ring complex' built from spheres (7-membered ring, stalk and knob), so the exact
projection is known analytically and the numerical one can be checked against it.""",
    input_kind="volume", run=_pj_run, demo=_pj_demo,
    input_help="A 3-D map: MRC (.mrc/.map) or multi-page TIFF (z, y, x), cubic box preferred.",
    params=[Param("rot", "rot", "float", 30.0, "First Euler angle: rotation about the z axis, degrees.", -360, 360, 1,
                  unit="deg"),
            Param("tilt", "tilt", "float", 60.0, "Second Euler angle: tilt about y, degrees (0 = top view, 90 = side "
                  "view).", -180, 180, 1, unit="deg"),
            Param("psi", "psi", "float", 0.0, "Third Euler angle: in-plane rotation about z, degrees.", -360, 360, 1,
                  unit="deg"),
            Param("apply_ctf", "Apply a CTF", "bool", True, "Also show the projection as it would appear through a "
                  "300 kV microscope at the given defocus (no noise)."),
            Param("defocus", "Defocus", "float", 1.5, "Underfocus for the CTF image, micrometres.", 0.1, 10, 0.1,
                  unit="um"),
            pixel_param(1.5)],
    references=["Crowther R.A., DeRosier D.J., Klug A. (1970) The reconstruction of a three-dimensional structure "
                "from projections and its application to electron microscopy. Proc R Soc Lond A 317:319-340.",
                "Heymann J.B., Chagoyen M., Belnap D.M. (2005) Common conventions for interchange and archiving of "
                "three-dimensional electron microscopy information in structural biology. J Struct Biol 151:196-207."],
    tags=["projection", "Euler angles", "projection-slice theorem"],
))
