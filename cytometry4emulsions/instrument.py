"""
Instrument model and calibration.

InstrumentParams holds the optical and instrumental parameters needed
to compute the Mie scattering curve for a specific cytometer.  Default
values correspond to the BD FACSCalibur (Fattaccioli et al. 2009).

Calibration uses a Nelder-Mead minimisation of the point-to-curve distance
between a reference FCS file (monodisperse emulsion of known mean radius)
and the theoretical scattering curve, fitting theta_fs_min, theta_fs_max,
and the two normalisation gains alpha_FS, alpha_SS.  n_particle and
n_medium can optionally be included in the fit.
"""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize

from .mie import compute_scattering_curve


# ---------------------------------------------------------------------------
# Presets for common cytometers
# ---------------------------------------------------------------------------

PRESETS = {
    "FACSCalibur": {
        "wavelength_nm": 488.0,
        "theta_fs_min_deg": 0.716,
        "theta_fs_max_deg": 3.954,
        "theta_ss_max_deg": 52.38,    # NA ≈ 0.79 (reported as NA=1.2 in air,
                                       # but effective half-angle used in paper)
        "n_medium": 1.337,             # PBS at 488 nm
        "n_particle": 1.468,           # soybean oil at 488 nm
    },
    "Accuri_C6": {
        "wavelength_nm": 488.0,
        "theta_fs_min_deg": 0.7,
        "theta_fs_max_deg": np.degrees(np.arcsin(0.49)),  # NA=0.49
        "theta_ss_max_deg": np.degrees(np.arcsin(0.49)),
        "n_medium": 1.337,
        "n_particle": 1.468,
    },
}


@dataclass
class InstrumentParams:
    """
    All parameters needed to model a flow cytometer's optical response
    to Mie-scattering spheres.

    Attributes
    ----------
    wavelength_nm : float
        Laser wavelength in vacuum (nm).
    theta_fs_min_deg : float
        Inner half-cone angle of the FS detector (degrees).
    theta_fs_max_deg : float
        Outer half-cone angle of the FS detector (degrees).
    theta_ss_max_deg : float
        Collection half-angle of the SS lens (degrees) = arcsin(NA)*180/pi.
    n_medium : float
        Real refractive index of the sheath / carrier fluid.
    n_particle : float
        Real refractive index of the droplet/particle.
    radii_nm : array
        Radius grid (nm) used to build the theoretical curve.
        Default: 50 to 5000 nm in steps of 10 nm.
    """
    wavelength_nm:     float = 488.0
    theta_fs_min_deg:  float = 0.716
    theta_fs_max_deg:  float = 3.954
    theta_ss_max_deg:  float = 52.38
    n_medium:          float = 1.337
    n_particle:        float = 1.468
    radii_nm:          np.ndarray = field(
        default_factory=lambda: np.arange(50, 5001, 10, dtype=float)
    )

    # Cached theoretical curve (built lazily)
    _IFS_raw: Optional[np.ndarray] = field(default=None, init=False, repr=False)
    _ISS_raw: Optional[np.ndarray] = field(default=None, init=False, repr=False)

    @classmethod
    def from_preset(cls, name: str) -> "InstrumentParams":
        """Create from a named preset ('FACSCalibur', 'Accuri_C6')."""
        if name not in PRESETS:
            raise KeyError(f"Unknown preset '{name}'. Available: {list(PRESETS)}")
        p = PRESETS[name]
        return cls(**{k: v for k, v in p.items()})

    @classmethod
    def from_json(cls, path: str | Path) -> "InstrumentParams":
        """Load parameters from a JSON file previously saved with .to_json()."""
        with open(path) as f:
            d = json.load(f)
        if "radii_nm" in d:
            d["radii_nm"] = np.array(d["radii_nm"])
        return cls(**d)

    def to_json(self, path: str | Path) -> None:
        """Save parameters to JSON (radii_nm stored as list for portability)."""
        d = asdict(self)
        d.pop("_IFS_raw", None)
        d.pop("_ISS_raw", None)
        d["radii_nm"] = list(self.radii_nm)
        with open(path, "w") as f:
            json.dump(d, f, indent=2)

    def invalidate_cache(self) -> None:
        object.__setattr__(self, "_IFS_raw", None)
        object.__setattr__(self, "_ISS_raw", None)

    def build_curve(self, force: bool = False, verbose: bool = False) -> None:
        """
        Pre-compute the theoretical I_FS, I_SS curve over self.radii_nm.
        Results are cached; call with force=True after changing parameters.
        """
        if self._IFS_raw is not None and not force:
            return
        if verbose:
            print(f"Computing Mie curve for {len(self.radii_nm)} radii...")
        IFS, ISS = compute_scattering_curve(
            self.radii_nm,
            n_particle=self.n_particle,
            n_medium=self.n_medium,
            wavelength_nm=self.wavelength_nm,
            theta_fs_min_deg=self.theta_fs_min_deg,
            theta_fs_max_deg=self.theta_fs_max_deg,
            theta_ss_max_deg=self.theta_ss_max_deg,
        )
        object.__setattr__(self, "_IFS_raw", IFS)
        object.__setattr__(self, "_ISS_raw", ISS)
        if verbose:
            print("Done.")

    def normalised_curve(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Return the theoretical curve normalised to [0, 1023], matching the
        FACSCalibur 10-bit channel encoding.
        """
        self.build_curve()
        IFS = self._IFS_raw
        ISS = self._ISS_raw
        IFS_n = np.round(IFS / IFS.max() * 1023) if IFS.max() > 0 else IFS
        ISS_n = np.round(ISS / ISS.max() * 1023) if ISS.max() > 0 else ISS
        return IFS_n, ISS_n


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------

def calibrate(
    IFS_data: np.ndarray,
    ISS_data: np.ndarray,
    params: InstrumentParams,
    fit_angles: bool = True,
    fit_n_particle: bool = False,
    fit_n_medium: bool = False,
    bounds: Optional[dict] = None,
    verbose: bool = True,
) -> InstrumentParams:
    """
    Fit instrument parameters to a reference dataset (monodisperse emulsion).

    Minimises the mean point-to-curve distance between the experimental
    scattering diagram and the theoretical I_SS(I_FS) curve, following
    the Nelder-Mead approach of Fattaccioli et al. 2009.

    The free parameters are always the two normalisation gains (alpha_FS,
    alpha_SS), and optionally theta_fs_min, theta_fs_max (if fit_angles=True),
    n_particle and/or n_medium.

    Parameters
    ----------
    IFS_data, ISS_data : 1D arrays
        Measured forward and side scattering channel values for the
        reference emulsion (typically 10 000 events).
    params : InstrumentParams
        Starting point for the optimisation; angular and optical
        parameters serve as initial guesses.
    fit_angles : bool
        Whether to include theta_fs_min and theta_fs_max as free parameters.
    fit_n_particle : bool
        Whether to include n_particle as a free parameter.
    fit_n_medium : bool
        Whether to include n_medium as a free parameter.
    bounds : dict, optional
        Override default parameter bounds. Keys: 'theta_fs_min', 'theta_fs_max',
        'theta_ss_max', 'n_particle', 'n_medium'.
    verbose : bool
        Print optimisation progress.

    Returns
    -------
    InstrumentParams
        New params object with optimised values.
    """
    default_bounds = {
        "theta_fs_min": (0.3,  2.0),
        "theta_fs_max": (2.0, 15.0),
        "n_particle":   (1.40, 1.60),
        "n_medium":     (1.30, 1.40),
        "log_alpha_FS": (-6,    6),
        "log_alpha_SS": (-6,    6),
    }
    if bounds:
        default_bounds.update(bounds)
    B = default_bounds

    # Build initial guess vector and parameter list
    x0 = [
        np.log(IFS_data.max() / 1023 + 1e-12),  # log_alpha_FS
        np.log(ISS_data.max() / 1023 + 1e-12),  # log_alpha_SS
    ]
    param_names = ["log_alpha_FS", "log_alpha_SS"]

    if fit_angles:
        x0 += [params.theta_fs_min_deg, params.theta_fs_max_deg]
        param_names += ["theta_fs_min", "theta_fs_max"]
    if fit_n_particle:
        x0 += [params.n_particle]
        param_names += ["n_particle"]
    if fit_n_medium:
        x0 += [params.n_medium]
        param_names += ["n_medium"]

    x0 = np.array(x0, dtype=float)

    # Data matrix for vectorised distance computation
    data_pts = np.column_stack([IFS_data, ISS_data]).astype(float)

    # Cache for the last Mie curve (avoid recomputing when only gains change)
    _cache: dict = {"key": None, "IFS": None, "ISS": None}

    def _mie_key(v: dict) -> tuple:
        return (
            round(v.get("theta_fs_min", params.theta_fs_min_deg), 6),
            round(v.get("theta_fs_max", params.theta_fs_max_deg), 6),
            round(v.get("n_particle",   params.n_particle),        6),
            round(v.get("n_medium",     params.n_medium),           6),
        )

    def objective(x: np.ndarray) -> float:
        alpha_FS = np.exp(x[0])
        alpha_SS = np.exp(x[1])
        pv = dict(zip(param_names[2:], x[2:]))

        theta_fs_min = pv.get("theta_fs_min", params.theta_fs_min_deg)
        theta_fs_max = pv.get("theta_fs_max", params.theta_fs_max_deg)
        n_part = pv.get("n_particle", params.n_particle)
        n_med  = pv.get("n_medium",   params.n_medium)

        key = _mie_key(pv)
        if _cache["key"] != key:
            IFS_raw, ISS_raw = compute_scattering_curve(
                params.radii_nm,
                n_particle=n_part,
                n_medium=n_med,
                wavelength_nm=params.wavelength_nm,
                theta_fs_min_deg=theta_fs_min,
                theta_fs_max_deg=theta_fs_max,
                theta_ss_max_deg=params.theta_ss_max_deg,
            )
            _cache["key"] = key
            _cache["IFS"] = IFS_raw
            _cache["ISS"] = ISS_raw

        # Scale by gains
        IFS_th = alpha_FS * _cache["IFS"]
        ISS_th = alpha_SS * _cache["ISS"]

        theory_pts = np.column_stack([IFS_th, ISS_th])  # (N_theory, 2)

        # Point-to-curve distance: for each measured point find nearest theory point
        # Vectorised: distances[i, j] = dist(data_pts[i], theory_pts[j])
        diff = data_pts[:, np.newaxis, :] - theory_pts[np.newaxis, :, :]  # (M, N, 2)
        dists = np.sqrt((diff ** 2).sum(axis=2))  # (M, N)
        min_dists = dists.min(axis=1)  # (M,)
        return float(min_dists.mean())

    if verbose:
        print("Starting calibration (Nelder-Mead)...")
        print(f"  Free parameters: {param_names}")

    result = minimize(
        objective,
        x0,
        method="Nelder-Mead",
        options={"maxiter": 2000, "xatol": 1e-4, "fatol": 1e-4, "disp": verbose},
    )

    if verbose:
        print(f"  Converged: {result.success} | message: {result.message}")

    # Reconstruct calibrated params
    xopt = result.x
    pv_opt = dict(zip(param_names[2:], xopt[2:]))

    calibrated = InstrumentParams(
        wavelength_nm    = params.wavelength_nm,
        theta_fs_min_deg = pv_opt.get("theta_fs_min", params.theta_fs_min_deg),
        theta_fs_max_deg = pv_opt.get("theta_fs_max", params.theta_fs_max_deg),
        theta_ss_max_deg = params.theta_ss_max_deg,
        n_medium         = pv_opt.get("n_medium",   params.n_medium),
        n_particle       = pv_opt.get("n_particle", params.n_particle),
        radii_nm         = params.radii_nm.copy(),
    )

    if verbose:
        print("\nCalibrated parameters:")
        print(f"  theta_fs_min = {calibrated.theta_fs_min_deg:.4f}°")
        print(f"  theta_fs_max = {calibrated.theta_fs_max_deg:.4f}°")
        print(f"  n_particle   = {calibrated.n_particle:.4f}")
        print(f"  n_medium     = {calibrated.n_medium:.4f}")
        alpha_FS = np.exp(xopt[0])
        alpha_SS = np.exp(xopt[1])
        print(f"  alpha_FS     = {alpha_FS:.4e}")
        print(f"  alpha_SS     = {alpha_SS:.4e}")

    return calibrated
