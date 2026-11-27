"""Tomography: projector consistency, WBP/SIRT quality, missing-wedge elongation, fiducial alignment."""
import numpy as np
import pytest

from emkit import core_fft, core_tomo, synth_tomo
from emkit.tools.tomo import wedge_elongation


@pytest.fixture(scope="module")
def slab():
    ph = synth_tomo.cell_slab(seed=1)
    ang = np.arange(-60, 61, 3.0)
    return ph, ang


def test_projector_conserves_mass(slab):
    ph, ang = slab
    p = core_tomo.project_volume(ph["volume"][:, :8], [0.0])
    assert abs(p.sum() - ph["volume"][:, :8].sum()) / ph["volume"][:, :8].sum() < 1e-6


def test_backprojection_is_adjoint():
    rng = np.random.default_rng(0)
    A = core_tomo.projector(32, 16, [-30, 0, 45])
    x, y = rng.normal(size=A.shape[1]), rng.normal(size=A.shape[0])
    assert abs((A @ x) @ y - x @ (A.T @ y)) < 1e-8 * abs(x @ (A.T @ y)) + 1e-8


def test_wbp_and_sirt_reconstruct_phantom(slab):
    ph, ang = slab
    ts = synth_tomo.tilt_series(ph["volume"], ang, dose_per_tilt=60.0, seed=2)
    dens = core_tomo.to_density(ts["tilts"])
    w = core_tomo.wbp(dens, ang, 40)
    s = core_tomo.sirt(dens, ang, 40, 20, nonneg=True)
    assert core_fft.correlation(w, ph["volume"]) > 0.6
    assert core_fft.correlation(s, ph["volume"]) > 0.7
    full = np.arange(-90, 90, 3.0)
    wf = core_tomo.wbp(synth_tomo.tilt_series(ph["volume"], full, 0)["tilts"], full, 40)
    assert core_fft.correlation(wf, ph["volume"]) > 0.9  # noiseless, complete coverage


@pytest.mark.parametrize("a", [50, 60, 70])
def test_missing_wedge_elongation_close_to_theory(a):
    e, _, _ = wedge_elongation(a, 2.0)
    assert abs(e / core_tomo.elongation_factor(a) - 1) < 0.12
    assert e > 1.05


def test_fiducial_alignment_recovers_shifts():
    ph = synth_tomo.cell_slab(seed=3)
    ang = np.arange(-60, 61, 3.0)
    ts = synth_tomo.tilt_series(ph["volume"], ang, shift_sd=3.0, seed=5)
    sol = core_tomo.align_tilt_series(core_tomo.to_density(ts["tilts"]), ang)
    err = sol["shifts"] - ts["shifts"]
    good = ~sol["poor"]
    ex = core_tomo.remove_gauge(err[:, 0], ang)
    assert np.sqrt(np.mean(ex[good] ** 2)) < 1.0
    assert np.sqrt(np.mean(err[good, 1] ** 2)) < 1.0
    assert sol["rms"] < 1.0


def test_alignment_needs_beads():
    with pytest.raises(ValueError):
        core_tomo.solve_alignment(np.full((5, 2, 2), np.nan), np.linspace(-40, 40, 5), (32, 32))
