"""
Plotting utilities for flow cytometry analysis of emulsion droplets.

All functions return (fig, ax) or (fig, axes) so the caller can
further customise or save the figure.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

from .instrument import InstrumentParams


def plot_scattering_diagram(
    events: pd.DataFrame,
    params: Optional[InstrumentParams] = None,
    ax: Optional[plt.Axes] = None,
    n_events_max: int = 10_000,
    point_size: float = 0.5,
    point_alpha: float = 0.3,
    cmap: str = "viridis",
    color_by: Optional[str] = None,
    show_theory: bool = True,
) -> Tuple[plt.Figure, plt.Axes]:
    """
    Plot the I_SS vs I_FS scattering diagram with optional theoretical curve.

    Parameters
    ----------
    events : DataFrame from assign_radii().
    params : InstrumentParams, optional
        If provided and show_theory=True, the calibrated theoretical curve
        is overlaid.
    color_by : str, optional
        Column name to use for point colouring (e.g. 'radius_nm' or a FL channel).
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(5, 5))
    else:
        fig = ax.get_figure()

    # Downsample for speed
    df = events
    if len(df) > n_events_max:
        df = df.sample(n_events_max, random_state=42)

    if color_by and color_by in df.columns:
        c = df[color_by].to_numpy(dtype=float)
        sc = ax.scatter(df["IFS_meas"], df["ISS_meas"],
                        c=c, s=point_size, alpha=point_alpha,
                        cmap=cmap, linewidths=0, rasterized=True)
        cb = fig.colorbar(sc, ax=ax, shrink=0.8)
        cb.set_label(color_by)
    else:
        ax.scatter(df["IFS_meas"], df["ISS_meas"],
                   s=point_size, alpha=point_alpha,
                   color="steelblue", linewidths=0, rasterized=True)

    if show_theory and params is not None:
        IFS_th_n, ISS_th_n = params.normalised_curve()
        ax.plot(IFS_th_n, ISS_th_n,
                "r-", linewidth=1.5, label="Mie theory", zorder=5)
        ax.legend(fontsize=8)

    ax.set_xlabel("Forward Scattering Intensity I$_{FS}$")
    ax.set_ylabel("Side Scattering Intensity I$_{SS}$")
    ax.set_title("Scattering Diagram")
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    fig.tight_layout()
    return fig, ax


def plot_IFS_ISS_vs_radius(
    params: InstrumentParams,
    ax: Optional[plt.Axes] = None,
) -> Tuple[plt.Figure, plt.Axes]:
    """
    Plot the normalised I_FS and I_SS vs particle radius (µm).
    Reproduces Fig. 4 (top) of Fattaccioli et al. 2009.
    """
    params.build_curve()
    IFS_n, ISS_n = params.normalised_curve()
    r_um = params.radii_nm / 1000.0

    if ax is None:
        fig, ax = plt.subplots(figsize=(5, 4))
    else:
        fig = ax.get_figure()

    ax.plot(r_um, IFS_n, "ks", markersize=2, label="Forward I$_{FS}$")
    ax.plot(r_um, ISS_n, "ko", markersize=2, linestyle=":", label="Side I$_{SS}$")
    ax.set_xlabel("Radius (µm)")
    ax.set_ylabel("Normalised Intensity (a.u.)")
    ax.set_title("Mie Scattering vs Radius")
    ax.legend()
    ax.set_xlim(0, r_um.max())
    ax.set_ylim(0, 1024)
    fig.tight_layout()
    return fig, ax


def plot_size_distribution(
    dist: pd.DataFrame,
    ax: Optional[plt.Axes] = None,
    x_unit: str = "um",
    label: Optional[str] = None,
    color: str = "steelblue",
) -> Tuple[plt.Figure, plt.Axes]:
    """
    Plot the volume-weighted size distribution.

    Parameters
    ----------
    dist : DataFrame from analysis.size_distribution().
    x_unit : 'um' (diameter in µm) | 'nm' (radius in nm).
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(5, 4))
    else:
        fig = ax.get_figure()

    if x_unit == "um":
        x = dist["diameter_um"]
        xlabel = "Diameter (µm)"
    else:
        x = dist["radius_nm_center"]
        xlabel = "Radius (nm)"

    width = (x.iloc[-1] - x.iloc[0]) / len(x) if len(x) > 1 else 1.0
    ax.bar(x, dist["fraction"] * 100,
           width=width * 0.9,
           color=color, alpha=0.7, label=label)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Volume fraction (%)")
    ax.set_title("Size Distribution")
    if label:
        ax.legend()
    fig.tight_layout()
    return fig, ax


def plot_fl_vs_surface(
    df: pd.DataFrame,
    fl_column: str,
    ax: Optional[plt.Axes] = None,
    n_events_max: int = 5_000,
    point_alpha: float = 0.3,
) -> Tuple[plt.Figure, plt.Axes]:
    """
    Plot fluorescence intensity vs droplet surface area.
    Reproduces Fig. 7 (top) of Fattaccioli et al. 2009.
    """
    df = df.dropna(subset=["surface_nm2", fl_column])
    if len(df) > n_events_max:
        df = df.sample(n_events_max, random_state=42)

    if ax is None:
        fig, ax = plt.subplots(figsize=(5, 4))
    else:
        fig = ax.get_figure()

    surface_um2 = df["surface_nm2"] / 1e6
    ax.scatter(surface_um2, df[fl_column],
               s=1, alpha=point_alpha, color="steelblue",
               linewidths=0, rasterized=True)
    ax.set_xlabel("Droplet Surface (µm²)")
    ax.set_ylabel(f"Fluorescence ({fl_column})")
    ax.set_title("FL vs Surface Area")
    fig.tight_layout()
    return fig, ax


def plot_fl_vs_volume(
    df: pd.DataFrame,
    fl_column: str,
    ax: Optional[plt.Axes] = None,
    n_events_max: int = 5_000,
    point_alpha: float = 0.3,
) -> Tuple[plt.Figure, plt.Axes]:
    """
    Plot fluorescence intensity vs droplet volume.
    Reproduces Fig. 6 of Fattaccioli et al. 2009.
    """
    df = df.dropna(subset=["volume_nm3", fl_column])
    if len(df) > n_events_max:
        df = df.sample(n_events_max, random_state=42)

    if ax is None:
        fig, ax = plt.subplots(figsize=(5, 4))
    else:
        fig = ax.get_figure()

    volume_um3 = df["volume_nm3"] / 1e9
    ax.scatter(volume_um3, df[fl_column],
               s=1, alpha=point_alpha, color="steelblue",
               linewidths=0, rasterized=True)
    ax.set_xlabel("Droplet Volume (µm³)")
    ax.set_ylabel(f"Fluorescence ({fl_column})")
    ax.set_title("FL vs Volume")
    fig.tight_layout()
    return fig, ax


def plot_fl_density_vs_radius(
    df: pd.DataFrame,
    density_column: str = "fl_per_area",
    ax: Optional[plt.Axes] = None,
    n_events_max: int = 5_000,
    point_alpha: float = 0.3,
) -> Tuple[plt.Figure, plt.Axes]:
    """
    Plot fluorescence surface density vs radius.
    Reproduces Fig. 7 (bottom) of Fattaccioli et al. 2009.
    """
    df = df.dropna(subset=["radius_nm", density_column])
    if len(df) > n_events_max:
        df = df.sample(n_events_max, random_state=42)

    if ax is None:
        fig, ax = plt.subplots(figsize=(5, 4))
    else:
        fig = ax.get_figure()

    r_um = df["radius_nm"] / 1000.0
    ax.scatter(r_um, df[density_column],
               s=1, alpha=point_alpha, color="steelblue",
               linewidths=0, rasterized=True)
    ax.set_xlabel("Radius (µm)")
    ax.set_ylabel("FL / Surface area")
    ax.set_title("Surface Density vs Radius")
    fig.tight_layout()
    return fig, ax


def summary_figure(
    events: pd.DataFrame,
    dist: pd.DataFrame,
    params: InstrumentParams,
    fl_column: Optional[str] = None,
) -> plt.Figure:
    """
    Produce a 2×2 (or 2×3 with FL) summary figure.
    """
    n_panels = 4 if fl_column is None else 5
    ncols = 3 if fl_column else 2
    nrows = 2

    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows))
    axes = axes.flatten()

    plot_scattering_diagram(events, params=params, ax=axes[0], show_theory=True)
    plot_IFS_ISS_vs_radius(params, ax=axes[1])
    plot_size_distribution(dist, ax=axes[2])
    plot_scattering_diagram(events, ax=axes[3],
                            color_by="radius_nm", show_theory=False)

    if fl_column and fl_column in events.columns:
        from .analysis import fluorescence_per_area
        ev_area = fluorescence_per_area(events, fl_column)
        plot_fl_vs_surface(ev_area, fl_column, ax=axes[4])

    # Hide unused panels
    for i in range(n_panels, len(axes)):
        axes[i].set_visible(False)

    fig.tight_layout()
    return fig
