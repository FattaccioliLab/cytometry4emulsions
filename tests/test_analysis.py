"""
Unit tests for cytometry4emulsions.analysis
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import pytest
from scipy.interpolate import interp1d

from cytometry4emulsions import InstrumentParams
from cytometry4emulsions.analysis import (
    assign_radii, size_distribution,
    fluorescence_per_area, fluorescence_per_volume,
)


@pytest.fixture(scope="module")
def params():
    p = InstrumentParams.from_preset("FACSCalibur")
    p.build_curve()
    return p


@pytest.fixture(scope="module")
def synthetic_events(params):
    """Synthetic monodisperse emulsion at r=2500 nm."""
    IFS_n, ISS_n = params.normalised_curve()
    r_nm = params.radii_nm
    rng = np.random.default_rng(1)
    idx = np.argmin(np.abs(r_nm - 2500))
    n = 200
    IFS_data = np.clip(IFS_n[idx] + rng.normal(0, 8, n), 0, 1023)
    ISS_data = np.clip(ISS_n[idx] + rng.normal(0, 8, n), 0, 1023)
    fl_df = pd.DataFrame({"FL1": rng.uniform(100, 500, n)})
    return assign_radii(IFS_data, ISS_data, params, fl_data=fl_df)


class TestAssignRadii:
    def test_returns_dataframe(self, synthetic_events):
        assert isinstance(synthetic_events, pd.DataFrame)

    def test_required_columns(self, synthetic_events):
        for col in ("radius_nm", "IFS_meas", "ISS_meas", "dist", "outlier"):
            assert col in synthetic_events.columns

    def test_fl_column_preserved(self, synthetic_events):
        assert "FL1" in synthetic_events.columns

    def test_radius_near_target(self, synthetic_events):
        valid = synthetic_events["radius_nm"].dropna()
        assert abs(valid.mean() - 2500) < 200, \
            f"Mean radius {valid.mean():.0f} nm far from 2500 nm target"

    def test_no_negative_radii(self, synthetic_events):
        valid = synthetic_events["radius_nm"].dropna()
        assert (valid > 0).all()

    def test_outlier_flag_is_bool(self, synthetic_events):
        assert synthetic_events["outlier"].dtype == bool


class TestSizeDistribution:
    def test_output_columns(self, synthetic_events):
        dist = size_distribution(synthetic_events, n_bins=20)
        for col in ("radius_nm_center", "fraction", "count", "diameter_um"):
            assert col in dist.columns

    def test_fractions_sum_to_one(self, synthetic_events):
        dist = size_distribution(synthetic_events, n_bins=20)
        assert abs(dist["fraction"].sum() - 1.0) < 1e-6

    def test_n_bins(self, synthetic_events):
        for n in (10, 30, 50):
            dist = size_distribution(synthetic_events, n_bins=n)
            assert len(dist) == n

    def test_diameter_consistent(self, synthetic_events):
        dist = size_distribution(synthetic_events, n_bins=20)
        assert np.allclose(dist["diameter_um"], dist["radius_nm_center"] * 2 / 1000)


class TestFluorescence:
    def test_per_area_columns(self, synthetic_events):
        df = fluorescence_per_area(synthetic_events, "FL1")
        assert "surface_nm2" in df.columns
        assert "fl_per_area"  in df.columns

    def test_per_volume_columns(self, synthetic_events):
        df = fluorescence_per_volume(synthetic_events, "FL1")
        assert "volume_nm3"    in df.columns
        assert "fl_per_volume" in df.columns

    def test_surface_formula(self, synthetic_events):
        df = fluorescence_per_area(synthetic_events, "FL1").dropna()
        expected = 4 * np.pi * df["radius_nm"] ** 2
        assert np.allclose(df["surface_nm2"], expected)

    def test_volume_formula(self, synthetic_events):
        df = fluorescence_per_volume(synthetic_events, "FL1").dropna()
        expected = (4 / 3) * np.pi * df["radius_nm"] ** 3
        assert np.allclose(df["volume_nm3"], expected)
