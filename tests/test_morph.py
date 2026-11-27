"""Morphometry: particle size distribution and organelle membrane thickness vs ground truth."""
import numpy as np

from emkit import core_morph, core_particles as cp, synth_micro


def test_negative_stain_sizes_within_8_percent():
    d = synth_micro.negative_stain(seed=0)
    lab = core_morph.segment_particles(d["image"], 1.5, True, 15)
    ms = core_morph.measure(lab, 0.4)
    xy = np.array([[m["x"], m["y"]] for m in ms])
    tp, fp, fn, pairs = cp.match_points(xy, d["xy"], 8)
    assert tp >= 0.9 * len(d["xy"]) and fp <= 2
    err = [ms[i]["diameter_nm"] / (d["diam_A"][j] / 10) - 1 for i, j in pairs]
    assert abs(np.mean(err)) < 0.08


def test_empty_image_gives_no_particles():
    lab = core_morph.segment_particles(np.random.default_rng(0).normal(size=(64, 64)) * 0 + 1.0 +
                                       np.random.default_rng(1).normal(0, 1e-3, (64, 64)), 1.0, True, 20)
    assert len(core_morph.measure(lab)) <= 1


def test_membrane_thickness_within_10_percent():
    d = synth_micro.organelles(seed=0)
    lab = core_morph.segment_particles(d["image"], 3.0, False, 30, split=False)
    assert lab.max() == len(d["truth"])
    th = []
    for lbl in range(1, lab.max() + 1):
        dd, prof = core_morph.membrane_profile(d["image"], lab == lbl)
        fit = core_morph.fit_membrane(dd, prof)
        th.append(fit["fwhm_px"] * 2.0)
    assert abs(np.mean(th) / d["membrane_nm"] - 1) < 0.1
