"""
cytometry4emulsions
===================
Flow cytometry analysis of emulsion droplets and colloidal particles.

Typical workflow
----------------

# 1. Define instrument parameters (use a preset or set manually)
from cytometry4emulsions import InstrumentParams, FCSFile, assign_radii
from cytometry4emulsions import size_distribution, plot_scattering_diagram

params = InstrumentParams.from_preset("FACSCalibur")
# or:
params = InstrumentParams(
    wavelength_nm    = 488.0,
    theta_fs_min_deg = 0.716,
    theta_fs_max_deg = 3.954,
    theta_ss_max_deg = 52.38,   # half-angle = arcsin(NA)
    n_medium         = 1.337,   # PBS
    n_particle       = 1.468,   # soybean oil
)

# 2. Load FCS data
fcs = FCSFile("sample.fcs")
fcs.print_summary()
IFS, ISS, fl = fcs.get_scatter_data()  # auto-detects FSC/SSC channels

# 3. (Optional) Calibrate on a monodisperse reference emulsion
from cytometry4emulsions import calibrate
fcs_ref = FCSFile("monodisperse_ref.fcs")
IFS_ref, ISS_ref, _ = fcs_ref.get_scatter_data()
params = calibrate(IFS_ref, ISS_ref, params, fit_angles=True)
params.to_json("calibrated_params.json")

# 4. Assign radii to events
events = assign_radii(IFS, ISS, params, fl_data=fl)

# 5. Build size distribution
dist = size_distribution(events, n_bins=50, weighting="volume")
print(dist.head())

# 6. Plot
from cytometry4emulsions import plots
fig, ax = plots.plot_scattering_diagram(events, params=params)
fig2, ax2 = plots.plot_size_distribution(dist)
"""

from .instrument import InstrumentParams, calibrate, PRESETS
from .fcs_io import FCSFile
from .analysis import (
    assign_radii,
    size_distribution,
    fluorescence_per_area,
    fluorescence_per_volume,
    export_csv,
)
from . import plots

__all__ = [
    "InstrumentParams",
    "calibrate",
    "PRESETS",
    "FCSFile",
    "assign_radii",
    "size_distribution",
    "fluorescence_per_area",
    "fluorescence_per_volume",
    "export_csv",
    "plots",
]

__version__ = "0.1.0"
