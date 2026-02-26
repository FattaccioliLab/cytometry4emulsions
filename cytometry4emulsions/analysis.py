"""
Size analysis of flow cytometry data for emulsion droplets.

For each measured event (I_FS, I_SS), finds the theoretical radius by
projecting onto the Mie scattering curve via nearest-neighbour search
in the (I_FS, I_SS) space, using a KD-tree for efficiency.

Outputs a per-event DataFrame and volume-weighted size histograms.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .instrument import InstrumentParams


def assign_radii(
    IFS_data: np.ndarray,
    ISS_data: np.ndarray,
    params: InstrumentParams,
    fl_data: Optional[pd.DataFrame] = None,
    max_dist_fraction: float = 0.1,
) -> pd.DataFrame:
    """
    Assign a radius to each event by nearest-neighbour projection onto the
    theoretical scattering curve.

    Parameters
    ----------
    IFS_data, ISS_data : 1D arrays, shape (n_events,)
        Measured FS and SS channel values (raw instrument units, 0–1023
        for 10-bit cytometers).
    params : InstrumentParams
        Instrument model with a pre-computed (or lazily built) curve.
    fl_data : DataFrame, optional
        Fluorescence columns (n_events × n_fl); appended to output.
    max_dist_fraction : float
        Events with nearest-curve distance > max_dist_fraction × diagonal
        of the data bounding box are flagged as outliers (radius = NaN).
        Set to 1.0 to keep all events.

    Returns
    -------
    DataFrame with columns:
        radius_nm   – assigned radius in nm
        IFS_meas    – measured I_FS
        ISS_meas    – measured I_SS
        IFS_theory  – projected I_FS on the curve
        ISS_theory  – projected I_SS on the curve
        dist        – point-to-curve distance
        outlier     – bool flag
        [FL columns if provided]
    """
    # Use the normalised curve (0–1023 scale) directly, since flow cytometers
    # output both FS and SS on the same integer channel scale.
    # The calibration step (instrument.calibrate) is responsible for finding
    # the optical/angular parameters that best align the curve shape to data.
    IFS_th, ISS_th = params.normalised_curve()

    # Build KD-tree on the theoretical curve
    theory_pts = np.column_stack([IFS_th, ISS_th])
    tree = cKDTree(theory_pts)

    # Query for all events
    data_pts = np.column_stack([IFS_data, ISS_data])
    dists, indices = tree.query(data_pts, k=1, workers=-1)

    # Outlier threshold
    diag = np.sqrt(
        (IFS_data.max() - IFS_data.min()) ** 2
        + (ISS_data.max() - ISS_data.min()) ** 2
    )
    dist_threshold = max_dist_fraction * diag if diag > 0 else np.inf

    radii  = params.radii_nm[indices]
    IFS_proj = IFS_th[indices]
    ISS_proj = ISS_th[indices]
    outliers = dists > dist_threshold
    radii_out = radii.astype(float)
    radii_out[outliers] = np.nan

    df = pd.DataFrame({
        "radius_nm":  radii_out,
        "IFS_meas":   IFS_data,
        "ISS_meas":   ISS_data,
        "IFS_theory": IFS_proj,
        "ISS_theory": ISS_proj,
        "dist":       dists,
        "outlier":    outliers,
    })

    if fl_data is not None and not fl_data.empty:
        for col in fl_data.columns:
            df[col] = fl_data[col].to_numpy()

    return df


def size_distribution(
    events: pd.DataFrame,
    n_bins: int = 50,
    radius_range_nm: Optional[Tuple[float, float]] = None,
    weighting: str = "volume",
) -> pd.DataFrame:
    """
    Build the size distribution from per-event radius assignments.

    Parameters
    ----------
    events : DataFrame from assign_radii().
    n_bins : int
        Number of histogram bins.
    radius_range_nm : (r_min, r_max), optional
        Radius range in nm.  Defaults to (min, max) of non-outlier data.
    weighting : 'volume' | 'number'
        Volume-weighted (proportional to r³) or number-weighted histogram.

    Returns
    -------
    DataFrame with columns:
        radius_nm_center  – bin centre (nm)
        radius_nm_left    – left bin edge
        radius_nm_right   – right bin edge
        count             – number of events in bin
        fraction          – fraction of total (volume or number)
        diameter_um       – bin centre in µm (diameter = 2r/1000)
    """
    valid = events.dropna(subset=["radius_nm"])
    r = valid["radius_nm"].to_numpy()

    if len(r) == 0:
        return pd.DataFrame(columns=[
            "radius_nm_center", "radius_nm_left", "radius_nm_right",
            "count", "fraction", "diameter_um"
        ])

    r_min, r_max = radius_range_nm if radius_range_nm else (r.min(), r.max())
    edges = np.linspace(r_min, r_max, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])

    if weighting == "volume":
        weights = r ** 3
    else:
        weights = np.ones_like(r)

    counts, _ = np.histogram(r, bins=edges, weights=None)
    wt_counts, _ = np.histogram(r, bins=edges, weights=weights)
    total_wt = wt_counts.sum()
    fractions = wt_counts / total_wt if total_wt > 0 else wt_counts

    return pd.DataFrame({
        "radius_nm_center": centers,
        "radius_nm_left":   edges[:-1],
        "radius_nm_right":  edges[1:],
        "count":            counts.astype(int),
        "fraction":         fractions,
        "diameter_um":      centers * 2 / 1000.0,
    })


def fluorescence_per_area(
    events: pd.DataFrame,
    fl_column: str,
) -> pd.DataFrame:
    """
    Compute fluorescence intensity normalised by droplet surface area
    (proportional to molecule surface density).

    Parameters
    ----------
    events : DataFrame from assign_radii() with fluorescence column.
    fl_column : str
        Name of the fluorescence column.

    Returns
    -------
    DataFrame with added columns:
        surface_nm2     – 4 * pi * r^2
        fl_per_area     – fl_column / surface_nm2
    """
    df = events.dropna(subset=["radius_nm", fl_column]).copy()
    df["surface_nm2"]  = 4 * np.pi * df["radius_nm"] ** 2
    df["fl_per_area"]  = df[fl_column] / df["surface_nm2"]
    return df


def fluorescence_per_volume(
    events: pd.DataFrame,
    fl_column: str,
) -> pd.DataFrame:
    """
    Compute fluorescence normalised by droplet volume (for encapsulated dyes).
    """
    df = events.dropna(subset=["radius_nm", fl_column]).copy()
    df["volume_nm3"]   = (4 / 3) * np.pi * df["radius_nm"] ** 3
    df["fl_per_volume"] = df[fl_column] / df["volume_nm3"]
    return df


def export_csv(events: pd.DataFrame, path: str | Path) -> None:
    """Save per-event results to CSV."""
    events.to_csv(path, index=False)
    print(f"Saved {len(events)} events to {path}")
