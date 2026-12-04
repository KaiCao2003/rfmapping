from pathlib import Path

import numpy as np
import pytest

from RF.rflocate import RFMap, detect_gaussian_rf, load_rf, save_rf


def count_map(counts, presentations, x, y):
    return RFMap(0, 41, counts[..., None], x, y, np.array([0.05, 0.15]),
                 presentations, {}, Path("<synthetic>"))


@pytest.mark.parametrize("polarity,amplitude", [("excitatory", 18), ("inhibitory", -10)])
def test_independent_gaussian_recovers_signed_field(tmp_path, polarity, amplitude):
    x, y = np.arange(16) * 5., np.arange(9) * 2.
    xx, yy = np.meshgrid(x, y)
    p = 150 + 20 * yy + xx
    expected = np.exp(-0.5 * (((xx - 40)/9)**2 + ((yy - 8)/3)**2))
    counts = np.rint((14 + amplitude * expected) * p * 0.1)
    p[4, 8] = 0
    result = detect_gaussian_rf(count_map(counts, p, x, y), polarity=polarity)
    fit = result.manifest["gaussian"]["fit"]
    assert fit["center_x"] == pytest.approx(40, abs=0.2)
    assert fit["center_y"] == pytest.approx(8, abs=0.2)
    assert fit["sigma_x"] == pytest.approx(9, abs=0.3)
    assert fit["sigma_y"] == pytest.approx(3, abs=0.15)
    assert fit["amplitude_hz"] == pytest.approx(amplitude, abs=0.1)
    assert result.manifest["gaussian"]["delta_bic"] > 10
    np.testing.assert_array_equal(result.for_unit(41), (expected >= .5) & (p > 0))
    assert result.center_2d.sum() == 1
    save_rf(result, tmp_path / "field.npz")
    assert load_rf(tmp_path / "field.npz").cache_key == result.cache_key


def test_flat_and_noise_can_return_no_rf():
    rng = np.random.default_rng(7)
    x, y = np.arange(14.), np.arange(8.)
    p = rng.integers(100, 400, size=(8, 14)).astype(float)
    for counts in (np.zeros_like(p), p.copy(), rng.poisson(p)):
        result = detect_gaussian_rf(count_map(counts, p, x, y))
        assert not result.mask_2d.any() and not result.center_2d.any()
        assert result.manifest["gaussian"]["delta_bic"] < 10


def test_periodic_field_and_explicit_evidence_cutoff():
    x, y = np.arange(-172.5, 180., 15.), np.arange(7.)
    dx = (x - 177 + 180) % 360 - 180
    g = np.exp(-0.5 * ((dx / 24)**2 + ((y[:, None] - 3)/1.15)**2))
    p = np.full(g.shape, 400.)
    data = count_map(np.rint((4 + 10 * g) * 40), p, x, y)
    result = detect_gaussian_rf(data, x_period=360)
    assert result.mask_2d[0, 3, [0, -1]].all()
    assert result.manifest["gaussian"]["fit"]["center_x"] == pytest.approx(177, abs=.3)
    assert not detect_gaussian_rf(data, x_period=360, min_delta_bic=1e8).mask_2d.any()
    with pytest.raises(ValueError, match="sampled positions"):
        detect_gaussian_rf(count_map(p[:2], p[:2], x, y[:2]))


def test_diagonal_samples_do_not_identify_two_widths():
    axis = np.arange(9.)
    p = 40 * np.eye(9)
    with pytest.raises(ValueError, match="independent Gaussian widths"):
        detect_gaussian_rf(count_map(p, p, axis, axis))
