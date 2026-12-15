"""
Tests for the point-mass (PM) marginalisation in ppd_calc_utils (numpy only; no tensorflow needed).

Run from the repository root:  python -m pytest tests/
"""
import os
import sys

import numpy as np
import pytest
from astropy.io import fits

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import matplotlib  # noqa: E402
import ppd_calc_utils as pcu  # noqa: E402

matplotlib.rcParams["text.usetex"] = False

NLENS, NSRC, NANG = 3, 2, 5


def make_fits(path):
    """Minimal 2pt fits file: xip (NSRC auto/cross) + gammat (NLENS x NSRC) + COVMAT, cosmosis layout."""
    rng = np.random.default_rng(0)
    rows = {"xip": [], "gammat": []}
    ang = np.geomspace(5.0, 200.0, NANG)                      # arcmin
    for i in range(1, NSRC + 1):
        for j in range(i, NSRC + 1):
            for k, a in enumerate(ang):
                rows["xip"].append((i, j, k, a))
    for l in range(1, NLENS + 1):
        for s in range(1, NSRC + 1):
            for k, a in enumerate(ang):
                rows["gammat"].append((l, s, k, a))
    hdus = [fits.PrimaryHDU()]
    n = {k: len(v) for k, v in rows.items()}
    N = sum(n.values())
    A = rng.normal(size=(N, N))
    cov = (A @ A.T / N + np.eye(N)) * 1e-10
    h = fits.Header()
    h["STRT_0"], h["NAME_0"] = 0, "xip"
    h["STRT_1"], h["NAME_1"] = n["xip"], "gammat"
    hdus.append(fits.ImageHDU(cov, header=h, name="COVMAT"))
    for name, r in rows.items():
        r = np.array(r)
        cols = [fits.Column(name="BIN1", format="K", array=r[:, 0].astype(int)),
                fits.Column(name="BIN2", format="K", array=r[:, 1].astype(int)),
                fits.Column(name="ANGBIN", format="K", array=r[:, 2].astype(int)),
                fits.Column(name="VALUE", format="D", array=rng.normal(size=len(r)) * 1e-5),
                fits.Column(name="ANG", format="D", array=r[:, 3]),
                fits.Column(name="ANGLEMIN", format="D", array=r[:, 3] * 0.9),
                fits.Column(name="ANGLEMAX", format="D", array=r[:, 3] * 1.1)]
        hdus.append(fits.BinTableHDU.from_columns(cols, name=name))
    fits.HDUList(hdus).writeto(path)
    return N


@pytest.fixture
def fitsfile(tmp_path):
    p = str(tmp_path / "toy_2pt.fits")
    make_fits(p)
    return p


@pytest.fixture
def sigcrit():
    rng = np.random.default_rng(1)
    arr = rng.uniform(1e-4, 5e-4, size=(NLENS, NSRC))
    return arr, {(l + 1, s + 1): arr[l, s] for l in range(NLENS) for s in range(NSRC)}


def test_templates_shape_and_values(fitsfile, sigcrit):
    arr, dct = sigcrit
    twopts, masks, dv, ang, b1, b2, cov = pcu.read_fits_file(fitsfile)
    mask = np.ones(len(dv), dtype=bool)
    mask[masks["gammat"] & (ang[:, 1] < 6)] = False         # a scale cut on gammat
    T, lens = pcu.pm_templates(fitsfile, mask, arr)
    T2, _ = pcu.pm_templates(fitsfile, mask, dct)
    assert np.array_equal(T, T2)                               # dict and array give the same templates
    assert list(lens) == [1, 2, 3] and T.shape == (NLENS, mask.sum())
    gt = masks["gammat"][mask]
    assert np.all(T[:, ~gt] == 0)                              # only gammat points
    theta = np.radians(ang[mask, 1] / 60.0)
    for i, l in enumerate(lens):
        sel = gt & (b1[mask] == l)
        expect = theta[sel] ** -2 * arr[l - 1, b2[mask][sel] - 1]
        assert np.allclose(T[i, sel], expect)
        assert np.all(T[i, gt & (b1[mask] != l)] == 0)


def test_lens_bin_cut_drops_its_mode(fitsfile, sigcrit):
    arr, _ = sigcrit
    twopts, masks, dv, ang, b1, b2, cov = pcu.read_fits_file(fitsfile)
    mask = ~(masks["gammat"] & (b1 == 2))                      # cut lens bin 2
    T, lens = pcu.pm_templates(fitsfile, mask, arr)
    assert list(lens) == [1, 3] and T.shape[0] == 2


def test_projector_is_orthonormal_complement(fitsfile, sigcrit):
    arr, _ = sigcrit
    twopts, masks, dv, *_ = pcu.read_fits_file(fitsfile)
    T, _ = pcu.pm_templates(fitsfile, np.ones(len(dv), dtype=bool), arr)
    W = pcu.pm_projector(T)
    assert W.shape == (len(dv) - T.shape[0], len(dv))
    assert np.allclose(W @ W.T, np.eye(W.shape[0]), atol=1e-10)
    assert np.allclose(W @ T.T, 0, atol=1e-10 * np.abs(T).max())


def test_projection_ignores_point_mass(fitsfile, sigcrit):
    """Adding any PM term T^T a to the data (or to a theory DV) leaves the projected vector unchanged."""
    arr, _ = sigcrit
    twopts, masks, dv, ang, b1, b2, cov = pcu.read_fits_file(fitsfile)
    T, _ = pcu.pm_templates(fitsfile, np.ones(len(dv), dtype=bool), arr)
    rng = np.random.default_rng(2)
    th = rng.normal(size=(4, len(dv))) * 1e-5
    a = rng.normal(size=T.shape[0]) * 1e-5 / np.abs(T).max() * 50
    d1, t1, c1 = pcu.pm_project(T, dv, th, cov)
    d2, t2, c2 = pcu.pm_project(T, dv + T.T @ a, th + T.T @ a, cov)
    scale = np.abs(d1).max()
    assert np.allclose(d1, d2, atol=1e-5 * scale)
    assert np.allclose(t1, t2, atol=1e-5 * scale)


def test_projected_chi2_equals_woodbury_limit(fitsfile, sigcrit):
    """chi2 in the projected space = likelihood chi2 with the Woodbury PM marginalisation, sigma_a -> infinity."""
    arr, _ = sigcrit
    twopts, masks, dv, ang, b1, b2, cov = pcu.read_fits_file(fitsfile)
    C = cov.astype(np.float64)
    T, _ = pcu.pm_templates(fitsfile, np.ones(len(dv), dtype=bool), arr)
    r = np.random.default_rng(3).multivariate_normal(np.zeros(len(dv)), C)
    W = pcu.pm_projector(T)
    y = W @ r
    chi2_proj = y @ np.linalg.solve(W @ C @ W.T, y)
    Ci = np.linalg.inv(C)
    for sigma_a in (1e4, 1e6):
        X = np.eye(T.shape[0]) / sigma_a ** 2 + T @ Ci @ T.T
        chi2_wood = r @ (Ci - Ci @ T.T @ np.linalg.solve(X, T @ Ci)) @ r
        assert chi2_proj == pytest.approx(chi2_wood, rel=1e-6)


def test_sigcrit_inv_from_chain(tmp_path):
    p = tmp_path / "chain.txt"
    cols = ["cosmological_parameters--omega_m", "SIGMA_CRIT_INV_LENS_SOURCE--SIGMA_CRIT_INV_1_1",
            "SIGMA_CRIT_INV_LENS_SOURCE--SIGMA_CRIT_INV_2_3", "post"]
    vals = np.array([[0.3, 1.0, 4.0, 0.0], [0.31, 2.0, 5.0, 0.0], [0.32, 3.0, 9.0, 0.0]])
    np.savetxt(p, vals, header="\t".join(cols), comments="#")
    sc = pcu.sigcrit_inv_from_chain(str(p))
    assert sc == {(1, 1): 2.0, (2, 3): 5.0}
    assert pcu.sigcrit_inv_from_chain(str(p), stat="mean")[(2, 3)] == pytest.approx(6.0)
    q = tmp_path / "nosc.txt"
    np.savetxt(q, vals[:, [0, 3]], header="cosmological_parameters--omega_m\tpost", comments="#")
    with pytest.raises(ValueError):
        pcu.sigcrit_inv_from_chain(str(q))
