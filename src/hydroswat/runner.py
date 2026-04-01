"""
SWAT model execution module.

Matches the R hydroSWAT API:
  setup_swat(sim_start_date, sim_end_date, time_step, NYSKIP, rch_vars, sub_vars, hru_vars, hrus)
  run_swat(TxtInOut_dir, swat_exe_path, execution_mode, parameter_info, subbasins,
           parameter_sample, output_rch_args, output_sub_args, output_hru_args, cores)
  run_swat_exe(swat_exe_path)
"""

import os
import shutil
import subprocess
import platform
from pathlib import Path

import numpy as np
import pandas as pd

from hydroswat.io import output_rch, output_hru, output_sub
from hydroswat.parameters import change_multiple_parameters


def setup_swat(sim_start_date, sim_end_date, time_step, NYSKIP,
               rch_vars=None, sub_vars=None, hru_vars=None, hrus=None):
    """
    Set up SWAT model simulation parameters.

    Matches R: setup_swat(sim_start_date, sim_end_date, time_step, NYSKIP,
                           rch_vars, sub_vars, hru_vars, hrus)

    Edits file.cio to set simulation period, time step, warm-up years,
    and output variable selections.

    Parameters
    ----------
    sim_start_date : str
        Simulation start date "YYYY-MM-DD".
    sim_end_date : str
        Simulation end date "YYYY-MM-DD".
    time_step : str
        Output time step: "daily" or "monthly".
    NYSKIP : int
        Number of warm-up years to skip.
    rch_vars : list of str, optional
        Reach output variable names (max 20).
    sub_vars : list of str, optional
        Subbasin output variable names (max 15).
    hru_vars : list of str, optional
        HRU output variable names (max 20).
    hrus : list of int, optional
        HRU IDs to output.

    Returns
    -------
    dict
        Dictionary with setup parameters including output_start_date.
    """
    start = pd.to_datetime(sim_start_date)
    end = pd.to_datetime(sim_end_date)

    # Calculate output start date (after warmup)
    output_start = start + pd.DateOffset(years=NYSKIP)

    # Edit file.cio if it exists
    cio_path = Path('file.cio')
    if cio_path.exists():
        with open(cio_path, 'r') as f:
            lines = f.readlines()

        # Line format depends on SWAT version
        # Typical lines:
        # Line 1: Simulation start date (year, month, day)
        # Line 2: Simulation end date (year, month, day)
        # Line 3: Time step (daily=1, monthly=2, annual=3)
        # Line 4: NYSKIP (warmup years)

        start_parts = f"{start.year:4d} {start.month:4d} {start.day:4d}"
        end_parts = f"{end.year:4d} {end.month:4d} {end.day:4d}"
        ts_val = 1 if time_step == "daily" else 2

        # Update simulation dates and time step
        for i, line in enumerate(lines):
            stripped = line.strip()
            if i == 0 and any(c.isdigit() for c in stripped):
                lines[i] = f"{start.year:6d} {start.month:4d} {start.day:4d}      " + " ".join(line.split()[3:]) + "\n"
            elif i == 1 and any(c.isdigit() for c in stripped):
                lines[i] = f"{end.year:6d} {end.month:4d} {end.day:4d}      " + " ".join(line.split()[3:]) + "\n"
            elif i == 2 and any(c.isdigit() for c in stripped):
                parts = line.split()
                parts[0] = str(ts_val)
                lines[i] = " ".join(parts) + "\n"
            elif i == 3 and any(c.isdigit() for c in stripped):
                parts = line.split()
                parts[0] = str(NYSKIP)
                lines[i] = " ".join(parts) + "\n"

        with open(cio_path, 'w') as f:
            f.writelines(lines)

    return {
        'sim_start_date': sim_start_date,
        'sim_end_date': sim_end_date,
        'time_step': time_step,
        'NYSKIP': NYSKIP,
        'rch_vars': rch_vars,
        'sub_vars': sub_vars,
        'hru_vars': hru_vars,
        'hrus': hrus,
        'output_start_date': output_start.strftime('%Y-%m-%d'),
    }


def run_swat_exe(swat_exe_path="swat.exe"):
    """
    Run the SWAT executable.

    Matches R: run_swat_exe(swat_exe_path = "swat.exe")

    Parameters
    ----------
    swat_exe_path : str or Path
        Path to the SWAT executable.

    Returns
    -------
    int
        Exit code (0 = success).
    """
    swat_exe_path = Path(swat_exe_path)
    if not swat_exe_path.exists():
        raise FileNotFoundError(f"SWAT executable not found: {swat_exe_path}")

    cio_path = Path('file.cio')
    if not cio_path.exists():
        cio_path = swat_exe_path.parent / 'file.cio'
    if not cio_path.exists():
        raise FileNotFoundError("file.cio not found in working directory")

    if platform.system() == 'Windows':
        creation_flags = subprocess.CREATE_NO_WINDOW
    else:
        creation_flags = 0

    result = subprocess.run(
        [str(swat_exe_path)],
        cwd=str(swat_exe_path.parent),
        capture_output=True,
        text=True,
        timeout=600,
        creationflags=creation_flags,
    )

    return result.returncode


def run_swat(TxtInOut_dir=None, swat_exe_path=None, execution_mode="exe",
             parameter_info=None, subbasins=None, parameter_sample=None,
             output_rch_args=None, output_sub_args=None, output_hru_args=None,
             cores=1):
    """
    Run SWAT model with optional parameter updates and output extraction.

    Matches R: run_swat(TxtInOut_dir, swat_exe_path, execution_mode, parameter_info,
                         subbasins, parameter_sample, output_rch_args, output_sub_args,
                         output_hru_args, cores)

    Parameters
    ----------
    TxtInOut_dir : str or Path, optional
        Path to SWAT TxtInOut directory. Default: current directory.
    swat_exe_path : str or Path, optional
        Path to SWAT executable.
    execution_mode : str
        "exe", "single_sample", or "multiple_sample".
    parameter_info : DataFrame, optional
        Parameter definitions for modification.
    subbasins : list, optional
        Subbasin IDs to modify.
    parameter_sample : DataFrame, optional
        Multiple parameter sets (one row per set).
    output_rch_args : dict, optional
        Arguments for output_rch().
    output_sub_args : dict, optional
        Arguments for output_sub().
    output_hru_args : dict, optional
        Arguments for output_hru().
    cores : int
        Number of parallel cores. Default: 1.

    Returns
    -------
    int or dict
        Exit code for "exe" mode, or dict with rch/sub/hru results for sample modes.
    """
    if TxtInOut_dir is None:
        TxtInOut_dir = Path.cwd()
    else:
        TxtInOut_dir = Path(TxtInOut_dir)

    if swat_exe_path is None:
        swat_exe_path = TxtInOut_dir / 'swat.exe'
        if not swat_exe_path.exists():
            swat_exe_path = TxtInOut_dir.parent / 'swat.exe'
    else:
        swat_exe_path = Path(swat_exe_path)

    if execution_mode == "exe":
        return run_swat_exe(swat_exe_path)

    # single_sample or multiple_sample mode
    results = {'rch': [], 'sub': [], 'hru': []}

    if execution_mode == "single_sample" and parameter_info is not None:
        changes = change_multiple_parameters(parameter_info, subbasins)
        apply_parameters(TxtInOut_dir, changes)

        exit_code = run_swat_exe(swat_exe_path)
        if exit_code == 0:
            results = _extract_outputs(TxtInOut_dir, output_rch_args, output_sub_args, output_hru_args)

        return {'exit_code': exit_code, **results}

    elif execution_mode == "multiple_sample" and parameter_sample is not None:
        backup_dir = TxtInOut_dir / 'Backup'
        if not backup_dir.exists():
            backup_dir.mkdir(parents=True)
            for item in TxtInOut_dir.iterdir():
                if item.name not in ('Backup', 'TxtInOut'):
                    shutil.copy2(item, backup_dir / item.name)

        for _, row in parameter_sample.iterrows():
            param_dict = {
                'parameter': row.get('parameter'),
                'component': row.get('component', 'hru'),
                'value': row.get('value'),
                'method': row.get('method', 'v'),
            }
            apply_parameters(TxtInOut_dir, [param_dict])

            exit_code = run_swat_exe(swat_exe_path)
            if exit_code == 0:
                sample_results = _extract_outputs(
                    TxtInOut_dir, output_rch_args, output_sub_args, output_hru_args
                )
                for key in results:
                    results[key].append(sample_results.get(key))

            # Restore original files
            for item in backup_dir.iterdir():
                shutil.copy2(item, TxtInOut_dir / item.name)

    return results


def _extract_outputs(txtinout_dir, rch_args, sub_args, hru_args):
    """Extract outputs from SWAT run."""
    results = {}

    if rch_args is not None:
        rch_file = txtinout_dir / 'output.rch'
        if rch_file.exists():
            results['rch'] = output_rch(str(rch_file), **rch_args)

    if sub_args is not None:
        sub_file = txtinout_dir / 'output.sub'
        if sub_file.exists():
            results['sub'] = output_sub(str(sub_file), **sub_args)

    if hru_args is not None:
        hru_file = txtinout_dir / 'output.hru'
        if hru_file.exists():
            results['hru'] = output_hru(str(hru_file), **hru_args)

    return results
