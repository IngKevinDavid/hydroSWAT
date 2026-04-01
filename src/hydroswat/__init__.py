"""
hydroSWAT - Python tools for hydrological modeling with SWAT.

Provides tools for parallel input-output data processing, sensitivity analysis,
and multi-objective calibration of the SWAT model.
"""

from hydroswat.io import (
    read_pcp,
    read_tmp,
    pcp2swat,
    tmp2swat,
    pcp2swat_editor,
    tmp2swat_editor,
    output_rch,
    output_hru,
    output_sub,
    get_swat_vars,
    summarize_swat_output,
)
from hydroswat.metrics import (
    gof_metrics,
    nse,
    kge,
    pbias,
    rsr,
    r_squared,
    rmse,
    mae,
    trmse,
    fdc_signature,
    pbias_fdc_midsegment,
    pbias_fdc_target_segment,
    flow_duration_curve,
)
from hydroswat.parameters import (
    get_swat_parameters,
    change_parameter,
    change_multiple_parameters,
    split_swat_parameters,
)
from hydroswat.spatial import areal_mean
from hydroswat.calibration import (
    calibrate_swat,
    calculate_objectives,
    evaluate_swat,
    best_compromise_solution,
    create_calibration_project,
)
from hydroswat.plotting import (
    plot_timeseries,
    plot_fdc,
    plot_mean_annual_cycle,
)
from hydroswat.runner import (
    setup_swat,
    run_swat,
    run_swat_exe,
)

__version__ = "0.1.0"
__author__ = "Kevin David Condori Quispe"
__email__ = "ingekevindavid@gmail.com"

__all__ = [
    "read_pcp",
    "read_tmp",
    "pcp2swat",
    "tmp2swat",
    "pcp2swat_editor",
    "tmp2swat_editor",
    "output_rch",
    "output_hru",
    "output_sub",
    "get_swat_vars",
    "summarize_swat_output",
    "gof_metrics",
    "nse",
    "kge",
    "pbias",
    "rsr",
    "r_squared",
    "rmse",
    "mae",
    "trmse",
    "fdc_signature",
    "pbias_fdc_midsegment",
    "pbias_fdc_target_segment",
    "flow_duration_curve",
    "get_swat_parameters",
    "change_parameter",
    "change_multiple_parameters",
    "split_swat_parameters",
    "areal_mean",
    "calibrate_swat",
    "calculate_objectives",
    "evaluate_swat",
    "best_compromise_solution",
    "create_calibration_project",
    "plot_timeseries",
    "plot_fdc",
    "plot_mean_annual_cycle",
    "setup_swat",
    "run_swat",
    "run_swat_exe",
]
