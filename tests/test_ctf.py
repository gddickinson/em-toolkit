"""CTF: wavelength, zeros, defocus and astigmatism estimation, correction (checked against simulated truth)."""
import numpy as np
import pytest

from emkit import core_ctf, core_fft, synth_micro


@pytest.mark.parametrize("kv,lam", [(80, 0.04176), (120, 0.03349), (200, 0.02508), (300, 0.01969)])
def test_wavelength_matches_tables(kv, lam):
    assert abs(core_ctf.wavelength(kv) - lam) < 2e-5


def test_first_zero_scherzer_like_formula():
    # with Cs and amplitude contrast negligible, first zero at k = sqrt(1 / (lambda df))
    z = core_ctf.first_zero(300, 0.0, 20000, 0.0)
    assert abs(z - np.sqrt(1 / (core_ctf.wavelength(300) * 20000))) < 1e-4


def test_ctf_negative_at_low_frequency_for_underfocus():
    assert core_ctf.ctf_1d(0.01, 300, 2.7, 15000, 0.07) < 0


@pytest.mark.parametrize("df", [9000.0, 18000.0, 30000.0])
def test_defocus_estimate_within_1_percent(df):
    d = synth_micro.cryo_micrograph((1024, 1024), 1.5, 30, df1=df, dose=30.0, bfactor=80.0, seed=int(df) % 97)
    r = core_ctf.fit_defocus_1d(d["image"], 1.5)
    assert abs(r["df"] - df) / df < 0.01
    assert r["cc"] > 0.5


def test_astigmatism_estimate():
    d = synth_micro.cryo_micrograph((1024, 1024), 1.5, 30, df1=21000.0, df2=18500.0, angle=35.0, seed=12)
    r = core_ctf.fit_astigmatism(d["image"], 1.5)
    assert abs(r["df1"] - 21000) < 150 and abs(r["df2"] - 18500) < 150
    assert core_ctf.angle_diff(r["angle"], 35.0) < 5


def test_phase_flip_improves_correlation_with_object():
    d = synth_micro.cryo_micrograph((512, 512), 1.5, 14, df1=25000.0, dose=200.0, ice=0.01, contrast=0.03, seed=13)
    pf, h = core_ctf.correct(d["image"], 1.5, 300, 2.7, 25000.0, 0.07, "phase_flip")
    lp = lambda x: core_fft.bandpass(x, 1.5, 0, 10)[0]  # noqa: E731
    assert core_fft.correlation(lp(pf), lp(d["phase"])) > core_fft.correlation(lp(-d["image"]), lp(d["phase"])) + 0.15
    assert set(np.unique(h)) <= {-1.0, 0.0, 1.0}


def test_bad_inputs():
    with pytest.raises(ValueError):
        core_ctf.wavelength(0)
    with pytest.raises(ValueError):
        core_ctf.correct(np.zeros((32, 32)), 1.0, method="nope")
    with pytest.raises(ValueError):
        core_ctf.correct(np.zeros((32, 32)), 1.0, method="wiener", snr=0)
