"""
Unit tests for cytometry4emulsions.mie
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest
from cytometry4emulsions.mie import mie_S12, compute_IFS, compute_ISS, compute_scattering_curve

N_OIL, N_PBS, LAM = 1.468, 1.337, 488.0
M = complex(N_OIL / N_PBS)
TH_FS_MIN, TH_FS_MAX, TH_SS_MAX = 0.716, 3.954, 52.38


class TestMieS12:
    def test_forward_S1_equals_S2(self):
        """S1(0) == S2(0) for any sphere (Bohren & Huffman eq. 4.74)."""
        S1, S2 = mie_S12(M, 2.0, cos_theta=1.0)
        assert abs(S1 - S2) / abs(S1) < 1e-5

    def test_zero_x(self):
        S1, S2 = mie_S12(M, 0.0, 1.0)
        assert S1 == 0 and S2 == 0

    def test_rayleigh_90deg(self):
        """x<<1 at 90°: only electric dipole, |S1| >> |S2|."""
        S1, S2 = mie_S12(M, 0.01, cos_theta=0.0)
        assert abs(S1) > 10 * abs(S2)


class TestComputeIFS:
    def _x(self, r_nm):
        return 2 * np.pi * N_PBS / LAM * r_nm

    def test_positive(self):
        for r in [500, 1000, 2000]:
            assert compute_IFS(M, self._x(r), TH_FS_MIN, TH_FS_MAX) > 0

    def test_zero_x(self):
        assert compute_IFS(M, 0.0, TH_FS_MIN, TH_FS_MAX) == 0.0

    def test_wider_aperture_gives_more_signal(self):
        x = self._x(2000)
        assert compute_IFS(M, x, TH_FS_MIN, TH_FS_MAX * 2) > \
               compute_IFS(M, x, TH_FS_MIN, TH_FS_MAX)


class TestComputeISS:
    def _x(self, r_nm):
        return 2 * np.pi * N_PBS / LAM * r_nm

    def test_positive(self):
        for r in [500, 1000, 2000]:
            assert compute_ISS(M, self._x(r), TH_SS_MAX) > 0

    def test_zero_x(self):
        assert compute_ISS(M, 0.0, TH_SS_MAX) == 0.0


class TestScatteringCurve:
    @pytest.fixture(scope="class")
    def curve(self):
        radii = np.arange(100, 4001, 50, dtype=float)
        IFS, ISS = compute_scattering_curve(
            radii, N_OIL, N_PBS, LAM, TH_FS_MIN, TH_FS_MAX, TH_SS_MAX,
            n_pts_fs=30, n_pts_ss=60,
        )
        return radii, IFS, ISS

    def test_shapes(self, curve):
        r, IFS, ISS = curve
        assert IFS.shape == r.shape == ISS.shape

    def test_iss_monotone(self, curve):
        """Key property: I_SS is monotone → unambiguous size assignment."""
        _, _, ISS = curve
        assert np.all(np.diff(ISS) > 0)

    def test_ifs_non_monotone(self, curve):
        _, IFS, _ = curve
        assert not np.all(np.diff(IFS) > 0)

    def test_ifs_global_trend_increasing(self, curve):
        from scipy.ndimage import uniform_filter1d
        _, IFS, _ = curve
        smoothed = uniform_filter1d(IFS, size=10)
        assert smoothed[-1] > smoothed[0]
