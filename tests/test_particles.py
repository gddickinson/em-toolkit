"""Single particle: picking (precision/recall), extraction, 2-D classification, FSC, projection."""
import numpy as np
import pytest
from sklearn.metrics import adjusted_rand_score

from emkit import core_class2d, core_fsc, core_particles as cp, synth_micro, synth_phantoms as ph
from emkit.tools.spa import _fsc_demo


@pytest.fixture(scope="module")
def mic():
    d = synth_micro.cryo_micrograph((768, 768), 1.5, 50, df1=25000.0, dose=20.0, contaminants=2, seed=4)
    a = cp.prepare(d["image"], 1.5, 20, True, 2)
    return d, a, d["diameter_px"] / 2


def test_dog_picker_precision_recall(mic):
    d, a, dpx = mic
    xy, s, _ = cp.pick_dog(a, dpx, 4.0)
    tp, fp, fn, _ = cp.match_points(xy, d["xy"] / 2, dpx / 2)
    assert tp / (tp + fn) > 0.9 and tp / (tp + fp) > 0.9


def test_template_picker_recall(mic):
    d, a, dpx = mic
    xy, s, _ = cp.pick_template(a, cp.disc_template(dpx * 0.9, shape="sphere"), 0.4, dpx * 0.8)
    tp, fp, fn, _ = cp.match_points(xy, d["xy"] / 2, dpx / 2)
    assert tp / (tp + fn) > 0.8 and tp / (tp + fp) > 0.6


def test_match_points_edge_cases():
    assert cp.match_points([], [[1, 1]], 3)[:3] == (0, 0, 1)
    assert cp.match_points([[1, 1], [1.5, 1]], [[1, 1]], 3)[:3] == (1, 1, 0)  # one-to-one


def test_template_larger_than_image_rejected():
    with pytest.raises(ValueError):
        cp.pick_template(np.zeros((10, 10)), np.ones((12, 12)))


def test_extract_and_normalise():
    img = np.random.default_rng(0).normal(5, 2, (100, 100))
    st, kept = cp.extract(img, [[50, 50], [2, 2], [97, 50]], 20)
    assert len(st) == 1 and kept.shape == (1, 2)  # edge picks skipped
    n = cp.normalise(st, 8)
    yy, xx = np.indices((20, 20)) - 9.5
    bg = np.hypot(yy, xx) > 8
    assert abs(n[0][bg].mean()) < 1e-9 and abs(n[0][bg].std() - 1) < 1e-9


def test_class2d_recovers_views():
    d = ph.particle_stack(400, 48, 4, snr=0.2, seed=1)
    r = core_class2d.classify(d["stack"], 4, 5)
    assert adjusted_rand_score(d["labels"], r["labels"]) > 0.9
    for v in d["views"]:  # every true view is matched well by some class average
        assert max(core_class2d.best_match_cc(a, v) for a in r["averages"]) > 0.9


def test_class2d_rotation_sign():
    from scipy import ndimage as ndi
    v = ph.class_views(48)[1]
    r = ndi.rotate(v, 30, reshape=False, order=1)
    _, ai = core_class2d.best_rotations(core_class2d.to_polar(r[None]), core_class2d.to_polar(v[None]))
    back = core_class2d.rotate_stack(r[None], [ai[0, 0] * 5.0])[0]
    assert np.corrcoef(back.ravel(), v.ravel())[0, 1] > 0.99


def test_class2d_too_few_particles():
    with pytest.raises(ValueError):
        core_class2d.classify(np.zeros((3, 16, 16)), 4)


def test_fsc_0143_matches_true_resolution():
    d = _fsc_demo()
    m = core_fsc.soft_mask(d["half1"].shape, 0.42, 4)
    f = core_fsc.fsc(d["half1"] * m, d["half2"] * m, d["pixel"])
    r143, _ = core_fsc.crossing(f["k"], f["fsc"], 0.143)
    ft = core_fsc.fsc((d["half1"] + d["half2"]) / 2 * m, d["truth"] * m, d["pixel"])
    rt, _ = core_fsc.crossing(ft["k"], ft["fsc"], 0.5)
    assert abs(r143 - rt) / rt < 0.05


def test_fsc_identical_maps_and_errors():
    a = np.random.default_rng(0).normal(size=(32, 32))
    f = core_fsc.fsc(a, a)
    assert np.allclose(f["fsc"][1:], 1.0)
    assert np.isnan(core_fsc.crossing(f["k"], f["fsc"], 0.143)[0])
    with pytest.raises(ValueError):
        core_fsc.fsc(a, a[:16])
    assert core_fsc.half_bit(1e9) == pytest.approx(0.2071 / 1.2071, rel=1e-3)


def test_projection_matches_analytic():
    v, sp = ph.ring_complex(64)
    for ang in [(0, 0, 0), (30, 60, 10), (100, 90, 45)]:
        p = ph.project(v, *ang)
        a = ph.analytic_projection(sp, p.shape, ph.euler_matrix(*ang))
        assert np.corrcoef(p.ravel(), a.ravel())[0, 1] > 0.995
    with pytest.raises(ValueError):
        ph.project(np.zeros((8, 8)))
