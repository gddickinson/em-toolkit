"""Image basics: FFT helpers, power spectrum, filters, denoising, lattice calibration/filtering, MRC/halves loaders."""
import numpy as np
import pytest

from emkit import core_ctf, core_fft, io, synth_micro
from emkit.tools import basics, lattice


def test_fourier_shift_and_peak_recover_subpixel_shift():
    rng = np.random.default_rng(0)
    a = core_fft.bandpass(rng.normal(size=(128, 128)), 1.0, 0, 4)[0]
    b = core_fft.fourier_shift(a, 3.3, -5.7)
    dy, dx = core_fft.cross_corr_peak(b, a)
    assert abs(dy - 3.3) < 0.1 and abs(dx + 5.7) < 0.1


def test_radial_average_of_flat_spectrum_is_flat():
    prof = core_fft.radial_average(np.ones((64, 64)))
    assert np.allclose(prof, 1.0)


def test_thon_ring_minima_match_ctf_zeros():
    d = synth_micro.cryo_micrograph((1024, 1024), 1.5, 30, df1=15000.0, seed=2)
    ps = core_fft.power_spectrum(d["image"], 512)
    amp = np.sqrt(core_fft.radial_average(ps))
    k = core_fft.radius_to_freq(np.arange(len(amp)), 512, 1.5)
    mins = basics.thon_minima(k, amp, 12, 1 / 40)
    z = core_ctf.ctf_zeros(300, 2.7, 15000, 0.07)[:4]
    assert all(np.min(np.abs(mins - zz)) / zz < 0.02 for zz in z)


def test_bandpass_improves_correlation_with_truth():
    d = synth_micro.cryo_micrograph((384, 384), 1.5, 8, df1=20000.0, dose=20.0, seed=5)
    out, h = core_fft.bandpass(d["image"], 1.5, 300, 15)
    assert core_fft.correlation(out, d["clean"]) > core_fft.correlation(d["image"], d["clean"]) + 0.15
    assert h.max() <= 1.0 + 1e-9


def test_denoisers_all_beat_raw():
    d = basics._dn_demo()
    raw = core_fft.correlation(d["image"], d["clean"])
    for m in ("gaussian", "wiener", "nl_means"):
        assert core_fft.correlation(basics.denoise(d["image"], m), d["clean"]) > raw + 0.1, m
    with pytest.raises(ValueError):
        basics.denoise(d["image"], "magic")


def test_pixel_calibration_within_half_percent():
    d = synth_micro.lattice_image(pixel=2.1, noise=2.0, seed=3)
    c = lattice.calibrate(d["image"], 68.5, 2.0)
    assert abs(c["pixel"] / 2.1 - 1) < 0.005
    c2 = lattice.calibrate(d["image"], 87.5, 2.0)  # the other cell edge gives the same answer
    assert abs(c2["pixel"] / 2.1 - 1) < 0.005


def test_calibration_without_lattice_raises():
    with pytest.raises(ValueError):
        lattice.calibrate(np.zeros((128, 128)), 68.5, 2.0)


def test_lattice_filter_recovers_lattice():
    d = lattice._lf_demo()
    out, pk, _ = lattice.lattice_filter(d["image"])
    assert core_fft.correlation(out, d["clean"]) > 0.85 > core_fft.correlation(d["image"], d["clean"])
    assert len(pk) % 2 == 0  # Friedel pairs


def test_power_spectrum_rejects_tiny_input():
    with pytest.raises(ValueError):
        core_fft.power_spectrum(np.zeros((4, 4)))


def test_mrc_round_trip_and_halves(tmp_path):
    a = np.random.default_rng(1).normal(size=(2, 16, 24)).astype(np.float32)
    io.write_mrc(tmp_path / "x.mrcs", a, 1.3)
    assert np.allclose(io.load_path("stack", tmp_path / "x.mrcs"), a)
    h = io.load_path("halves", tmp_path / "x.mrcs")
    assert np.allclose(h["half2"], a[1])
    np.savez(tmp_path / "h.npz", half1=a[0], half2=a[1])
    assert io.load_path("halves", tmp_path / "h.npz")["half1"].shape == (16, 24)
    with pytest.raises(ValueError):
        io.read_mrc(b"\x00" * 100)
