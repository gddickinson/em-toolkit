"""Movies: whole-frame and patch motion correction, dose weighting."""
import numpy as np
import pytest

from emkit import core_motion, synth_movie
from emkit.tools.movies import _truth_ref


def test_global_alignment_recovers_trajectory():
    d = synth_movie.movie((384, 384), 16, 1.5, 1.5, total=(6.0, -4.0), seed=3)
    sh = core_motion.align_frames(d["stack"], 1.5)
    tr = d["shifts"] - d["shifts"].mean(0)
    assert np.sqrt(((sh - tr) ** 2).sum(1).mean()) < 0.3
    _, total = core_motion.apply_shifts(d["stack"], sh)
    ref = _truth_ref(d)
    assert np.corrcoef(total.ravel(), ref.ravel())[0, 1] > np.corrcoef(d["stack"].sum(0).ravel(), ref.ravel())[0, 1]


def test_patch_alignment_beats_global_on_rotating_field():
    d = synth_movie.movie((384, 384), 16, 1.5, 2.0, total=(5.0, -3.0), rotation_deg=2.0, seed=4)
    r = core_motion.patch_align(d["stack"], 1.5, 3)
    ref = _truth_ref(d)
    cg = np.corrcoef(r["global_sum"].ravel(), ref.ravel())[0, 1]
    cl = np.corrcoef(r["sum"].ravel(), ref.ravel())[0, 1]
    assert cl > cg + 0.03


def test_critical_exposure_values():
    # Grant & Grigorieff 2015: Ne = 0.245 k^-1.665 + 2.81
    assert abs(core_motion.critical_exposure(1 / 3.0) - (0.245 * 3.0 ** 1.665 + 2.81)) < 1e-9
    assert core_motion.critical_exposure(0.1, 200) < core_motion.critical_exposure(0.1, 300)


def test_dose_weighting_raises_high_resolution_correlation():
    d = synth_movie.movie((384, 384), 30, 1.0, 1.5, total=(0.0, 0.0), seed=6)
    w, q = core_motion.dose_weighted_sum(d["stack"], 1.5, 1.0)
    plain = d["stack"].sum(0)
    k, c0 = core_motion.shell_correlation(plain, d["clean"], 1.0)
    _, c1 = core_motion.shell_correlation(w, d["clean"], 1.0)
    band = (k > 1 / 8) & (k < 1 / 3)
    assert c1[band].mean() > c0[band].mean() * 1.15
    assert q.shape == (30, 384, 384) and q.max() <= 1.0


def test_single_frame_rejected():
    with pytest.raises(ValueError):
        core_motion.align_frames(np.zeros((1, 32, 32)))
