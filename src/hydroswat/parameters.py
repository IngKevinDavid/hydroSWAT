"""
SWAT parameter manipulation module.

Matches the R hydroSWAT API:
  get_swat_parameters(version)
  change_parameter(subbasins, component, parameter, value, method, version, plant_type)
  change_multiple_parameters(parameter_info, subbasins)
  split_swat_parameters(cores, parameter_sample)
"""

import re
import copy
import numpy as np
import pandas as pd
from pathlib import Path
from joblib import Parallel, delayed


# SWAT parameter definitions by component and version
SWAT_PARAMS = {
    'CN2': {'component': 'mgt', 'default_ext': '.hru', 'range': (-0.25, 0.25), 'method': 'r'},
    'ESCO': {'component': 'hru', 'default_ext': '.hru', 'range': (0.0, 1.0), 'method': 'v'},
    'EPCO': {'component': 'hru', 'default_ext': '.hru', 'range': (0.0, 1.0), 'method': 'v'},
    'SOL_AWC': {'component': 'sol', 'default_ext': '.sol', 'range': (-0.25, 0.25), 'method': 'r'},
    'SOL_K': {'component': 'sol', 'default_ext': '.sol', 'range': (-0.25, 0.25), 'method': 'r'},
    'SOL_BD': {'component': 'sol', 'default_ext': '.sol', 'range': (-0.25, 0.25), 'method': 'r'},
    'ALPHA_BF': {'component': 'gw', 'default_ext': '.gw', 'range': (0.0, 1.0), 'method': 'v'},
    'GW_DELAY': {'component': 'gw', 'default_ext': '.gw', 'range': (30, 450), 'method': 'v'},
    'GWQMN': {'component': 'gw', 'default_ext': '.gw', 'range': (500, 3000), 'method': 'v'},
    'REVAPMN': {'component': 'gw', 'default_ext': '.gw', 'range': (50, 500), 'method': 'v'},
    'GW_REVAP': {'component': 'gw', 'default_ext': '.gw', 'range': (0.02, 0.2), 'method': 'v'},
    'RCHRG_DP': {'component': 'gw', 'default_ext': '.gw', 'range': (0.0, 1.0), 'method': 'v'},
    'CANMX': {'component': 'hru', 'default_ext': '.hru', 'range': (0.0, 5.0), 'method': 'v'},
    'SURLAG': {'component': 'hru', 'default_ext': '.hru', 'range': (1.0, 15.0), 'method': 'v'},
    'CH_N2': {'component': 'rch', 'default_ext': '.rch', 'range': (0.0, 0.3), 'method': 'v'},
    'CH_K2': {'component': 'rch', 'default_ext': '.rch', 'range': (0.0, 150), 'method': 'v'},
    'OV_N': {'component': 'hru', 'default_ext': '.hru', 'range': (0.0, 0.3), 'method': 'v'},
    'SLSUBBSN': {'component': 'hru', 'default_ext': '.hru', 'range': (10, 150), 'method': 'v'},
    'HRU_SLP': {'component': 'hru', 'default_ext': '.hru', 'range': (0.0, 0.2), 'method': 'v'},
    'LAT_TTIME': {'component': 'hru', 'default_ext': '.hru', 'range': (0.0, 150), 'method': 'v'},
    'TIMP': {'component': 'hru', 'default_ext': '.hru', 'range': (0.0, 1.0), 'method': 'v'},
    'SMFMN': {'component': 'hru', 'default_ext': '.hru', 'range': (-5.0, 5.0), 'method': 'v'},
    'SMFMX': {'component': 'hru', 'default_ext': '.hru', 'range': (0.5, 10.0), 'method': 'v'},
    'SFTMP': {'component': 'hru', 'default_ext': '.hru', 'range': (-2.0, 2.0), 'method': 'v'},
    'SMTMP': {'component': 'hru', 'default_ext': '.hru', 'range': (-5.0, 20.0), 'method': 'v'},
    'BIOMIX': {'component': 'hru', 'default_ext': '.hru', 'range': (0.0, 1.0), 'method': 'v'},
    'SHALLSTOR': {'component': 'gw', 'default_ext': '.gw', 'range': (100, 2000), 'method': 'v'},
    'DEEPSTOR': {'component': 'gw', 'default_ext': '.gw', 'range': (100, 5000), 'method': 'v'},
}


def get_swat_parameters(version="SWAT"):
    """
    Retrieve SWAT model parameters for calibration.

    Matches R: get_swat_parameters(version = "SWAT")

    Parameters
    ----------
    version : str
        SWAT version. Default: "SWAT".
        Options: "SWAT", "SWAT2005", "SWAT2009", "SWAT2012", "SWAT+".

    Returns
    -------
    DataFrame
        Parameter definitions with columns:
        - parameter: parameter name
        - component: model component (hru, gw, sol, rch, mgt)
        - default_ext: default file extension
        - lower: default lower bound
        - upper: default upper bound
        - method: default change method (r=relative, v=replace, a=additive)
    """
    params = []
    for name, info in SWAT_PARAMS.items():
        params.append({
            'parameter': name,
            'component': info['component'],
            'default_ext': info['default_ext'],
            'lower': info['range'][0],
            'upper': info['range'][1],
            'method': info['method'],
        })

    return pd.DataFrame(params)


def change_parameter(subbasins=None, component=None, parameter=None,
                     value=None, method="r", version="SWAT", plant_type=None):
    """
    Change SWAT model parameters.

    Matches R: change_parameter(subbasins, component, parameter, value, method, version, plant_type)

    Parameters
    ----------
    subbasins : list of int, optional
        Subbasin IDs to modify. If None, applies to all.
    component : str
        Model component: 'hru', 'gw', 'sol', 'rch', 'mgt'.
    parameter : str
        Parameter name (e.g., 'CN2', 'ESCO', 'GWQMN').
    value : float or tuple
        Value to apply. If tuple, treated as (lower, upper) range.
    method : str
        Change method:
        - 'r': relative (multiply existing value by factor)
        - 'a': additive (add to existing value)
        - 'v': replace (set to this value)
    version : str
        SWAT version. Default: "SWAT".
    plant_type : str, optional
        Plant type filter for plant-specific parameters.

    Returns
    -------
    dict
        Parameter change specification with keys:
        - parameter, component, value, method, subbasins, plant_type
    """
    if parameter is None:
        raise ValueError("parameter is required")
    if component is None:
        if parameter in SWAT_PARAMS:
            component = SWAT_PARAMS[parameter]['component']
        else:
            raise ValueError("component is required when parameter is not a known SWAT parameter")
    if value is None:
        if parameter in SWAT_PARAMS:
            value = SWAT_PARAMS[parameter]['range']
        else:
            raise ValueError("value is required")

    if isinstance(value, (list, tuple)) and len(value) == 2:
        value_range = (float(value[0]), float(value[1]))
    else:
        value_range = (float(value), float(value))

    result = {
        'parameter': parameter,
        'component': component,
        'value': value_range,
        'method': method,
        'subbasins': subbasins,
        'plant_type': plant_type,
        'version': version,
    }

    return result


def change_multiple_parameters(parameter_info, subbasins=None):
    """
    Change multiple SWAT model parameters.

    Matches R: change_multiple_parameters(parameter_info, subbasins)

    Parameters
    ----------
    parameter_info : list of dict or DataFrame
        List of parameter change specifications (from change_parameter),
        or DataFrame with columns: parameter, component, value, method.
    subbasins : list of int, optional
        Subbasin IDs to modify. If None, applies to all.

    Returns
    -------
    list
        List of parameter change specifications.
    """
    if isinstance(parameter_info, pd.DataFrame):
        changes = []
        for _, row in parameter_info.iterrows():
            change = {
                'parameter': row.get('parameter'),
                'component': row.get('component'),
                'value': (row.get('lower', 0), row.get('upper', 0)),
                'method': row.get('method', 'v'),
                'subbasins': subbasins,
            }
            changes.append(change)
    elif isinstance(parameter_info, list):
        changes = []
        for item in parameter_info:
            if isinstance(item, dict):
                change = item.copy()
                if subbasins is not None and 'subbasins' not in change:
                    change['subbasins'] = subbasins
                changes.append(change)
            else:
                changes.append(item)
    else:
        raise TypeError("parameter_info must be a list of dicts or a DataFrame")

    return changes


def split_swat_parameters(cores, parameter_sample):
    """
    Split SWAT parameters into subsets for parallel processing.

    Matches R: split_swat_parameters(cores, parameter_sample)

    Divides the parameter sample into chunks for parallel execution
    across multiple cores.

    Parameters
    ----------
    cores : int
        Number of cores for parallel processing.
    parameter_sample : list or array
        List of parameter sets to split.

    Returns
    -------
    list
        List of parameter subsets, one per core.
    """
    parameter_sample = list(parameter_sample)
    n = len(parameter_sample)

    if cores <= 0:
        cores = 1

    chunk_size = int(np.ceil(n / cores))
    splits = []

    for i in range(cores):
        start = i * chunk_size
        end = min(start + chunk_size, n)
        if start < n:
            splits.append(parameter_sample[start:end])

    return splits


def apply_parameters(project_dir, parameter_changes, output_dir=None):
    """
    Apply parameter changes to SWAT project files.

    Parameters
    ----------
    project_dir : str or Path
        Path to the SWAT project directory.
    parameter_changes : list of dict
        List of parameter change specifications.
    output_dir : str or Path, optional
        Directory to write modified files. If None, modifies in place.

    Returns
    -------
    Path
        Path to the modified project directory.
    """
    project_dir = Path(project_dir)

    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        import shutil
        for item in project_dir.iterdir():
            dest = output_dir / item.name
            if item.is_dir():
                shutil.copytree(item, dest, dirs_exist_ok=True)
            else:
                shutil.copy2(item, dest)
        work_dir = output_dir
    else:
        work_dir = project_dir

    ext_map = {
        'hru': '.hru',
        'gw': '.gw',
        'sol': '.sol',
        'rch': '.rch',
        'mgt': '.hru',
    }

    for change in parameter_changes:
        param = change.get('parameter')
        method = change.get('method', 'v')
        value = change.get('value')
        component = change.get('component', 'hru')
        subbasins = change.get('subbasins')

        if isinstance(value, (list, tuple)):
            value = value[0]

        ext = ext_map.get(component, '.hru')
        target_files = list(work_dir.rglob(f'*{ext}'))

        for tf in target_files:
            _modify_file_parameter(tf, param, value, method, subbasins)

    return work_dir


def _modify_file_parameter(file_path, parameter, value, method, subbasins=None):
    """Modify a single parameter in a SWAT file."""
    file_path = Path(file_path)
    if not file_path.exists():
        return

    with open(file_path, 'r') as f:
        lines = f.readlines()

    param_upper = parameter.upper()
    modified = False

    for i, line in enumerate(lines):
        if modified:
            break

        stripped = line.strip()
        if not stripped or stripped.startswith('!') or stripped.startswith('#'):
            continue

        parts = stripped.split()
        if len(parts) < 2:
            continue

        col_name = parts[1].upper() if len(parts) > 1 else ''
        if col_name == param_upper:
            try:
                current_val = float(parts[2])
                if method == 'r':
                    new_val = current_val * value
                elif method == 'a':
                    new_val = current_val + value
                elif method == 'v':
                    new_val = value
                else:
                    continue

                parts[2] = f"{new_val:.6f}"
                lines[i] = ' '.join(parts) + '\n'
                modified = True
            except (ValueError, IndexError):
                pass

    if modified:
        with open(file_path, 'w') as f:
            f.writelines(lines)
