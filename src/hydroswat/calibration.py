"""
Multi-objective calibration module for SWAT.

Matches the R hydroSWAT API exactly:
  calibrate_swat(fn, varNo, objDim, lowerBounds, upperBounds, popSize, tourSize,
                 generations, cprob, XoverDistIdx, mprob, MuDistIdx,
                 TxtInOut_dir, cores, fn_args, required_libraries)
  calculate_objectives(parameter_values, fn_args)
  evaluate_swat(rch_output, observed_data, target_id, variable, metrics,
                start_dates, end_dates, all_metrics)
  best_compromise_solution(pareto_solutions, normalize)
  create_calibration_project(swat_TxtInOut, destination_dir, project_name, set_working_dir)

Uses custom NSGA-II implementation (no pymoo dependency).
"""

import os
import shutil
import numpy as np
import pandas as pd
from pathlib import Path

from hydroswat.nsga2 import nsga2R
from hydroswat.metrics import gof_metrics, nse, pbias, kge
from hydroswat.parameters import change_multiple_parameters, apply_parameters
from hydroswat.runner import run_swat_exe
from hydroswat.io import output_rch


def calculate_objectives(parameter_values, fn_args):
    """
    Compute calibration objectives for the SWAT model.

    Matches R: calculate_objectives(parameter_values, fn_args)

    Parameters
    ----------
    parameter_values : array-like
        Parameter values to evaluate.
    fn_args : dict
        Must contain:
        - 'observed': observed streamflow data
        - 'simulated': simulated streamflow data
        - 'objectives': list of objective names (e.g., ['1-nse', 'abs-pbias'])

    Returns
    -------
    list
        Computed objective values (minimized).
    """
    if fn_args is None:
        fn_args = {}

    objectives = fn_args.get('objectives', ['1-nse', 'abs-pbias'])
    sim = fn_args.get('simulated')
    obs = fn_args.get('observed')

    if sim is None or obs is None:
        return [1e6] * len(objectives)

    sim = np.asarray(sim, dtype=float)
    obs = np.asarray(obs, dtype=float)
    min_len = min(len(sim), len(obs))
    sim, obs = sim[:min_len], obs[:min_len]

    results = []
    for obj_name in objectives:
        obj = obj_name.lower()
        if obj == '1-nse':
            val = nse(obs, sim)
            results.append(1.0 - val if not np.isnan(val) else 1e6)
        elif obj == 'nse':
            val = nse(obs, sim)
            results.append(-val if not np.isnan(val) else 1e6)
        elif obj == 'abs-pbias' or obj == 'pbias':
            val = pbias(obs, sim)
            results.append(abs(val) if not np.isnan(val) else 1e6)
        elif obj == '1-kge' or obj == 'kge':
            val = kge(obs, sim)['kge']
            results.append(1.0 - val if not np.isnan(val) else 1e6)
        elif obj == 'rmse':
            results.append(float(np.sqrt(np.mean((sim - obs) ** 2))))
        elif obj == 'trmse':
            from hydroswat.metrics import trmse
            results.append(trmse(sim, obs))
        else:
            results.append(1e6)

    return results


def evaluate_swat(rch_output, observed_data, target_id, variable, metrics,
                  start_dates, end_dates, all_metrics=False):
    """
    Evaluate SWAT model performance.

    Matches R: evaluate_swat(rch_output, observed_data, target_id, variable,
                             metrics, start_dates, end_dates, all_metrics)

    Parameters
    ----------
    rch_output : DataFrame or str/Path
        Reach output data or path to output.rch file.
    observed_data : DataFrame or array-like
        Observed streamflow with Date, value, target_id columns.
    target_id : int
        Reach ID to evaluate.
    variable : str
        Variable name (e.g., "FLOW_OUTcms").
    metrics : list of str
        Metric names to compute.
    start_dates : str or list of str
        Evaluation period start dates.
    end_dates : str or list of str
        Evaluation period end dates.
    all_metrics : bool
        Compute all available metrics.

    Returns
    -------
    dict
        Dictionary with evaluation_metric, daily_data, monthly_data,
        annual_data, mean_annual_cycle, daily_fdc_data.
    """
    if isinstance(rch_output, (str, Path)):
        rch_data = output_rch(str(rch_output))
    else:
        rch_data = rch_output.copy()

    if target_id is not None:
        rch_data = rch_data[rch_data['RCH'] == target_id]

    if variable in rch_data.columns:
        simulated = rch_data[variable].values
    else:
        flow_cols = [c for c in rch_data.columns if 'FLOW' in c.upper()]
        simulated = rch_data[flow_cols[0]].values if flow_cols else None

    if simulated is None:
        return {'evaluation_metric': None}

    if isinstance(observed_data, pd.DataFrame):
        if 'value' in observed_data.columns:
            observed = observed_data['value'].values
        elif 'Flow' in observed_data.columns:
            observed = observed_data['Flow'].values
        else:
            observed = observed_data.iloc[:, 0].values
    else:
        observed = np.asarray(observed_data, dtype=float)

    min_len = min(len(simulated), len(observed))
    simulated, observed = simulated[:min_len], observed[:min_len]

    eval_metrics = gof_metrics(observed, simulated, all_metrics=all_metrics, metric=metrics)

    return {
        'evaluation_metric': eval_metrics,
        'daily_data': pd.DataFrame({'observed': observed, 'simulated': simulated}),
        'monthly_data': None,
        'annual_data': None,
        'mean_annual_cycle': None,
        'daily_fdc_data': None,
    }


def best_compromise_solution(pareto_solutions, normalize=True):
    """
    Find optimal Pareto solution using Euclidean distance to ideal point.

    Matches R: best_compromise_solution(pareto_solutions, normalize = TRUE)

    Parameters
    ----------
    pareto_solutions : dict or matrix
        Pareto front with 'objectives' or 'F' key, and optionally 'parameters' or 'X'.
    normalize : bool
        Min-max normalize before distance. Default: True.

    Returns
    -------
    dict
        Dictionary with 'objectives' (best objective values) and 'index' (row index).
    """
    if isinstance(pareto_solutions, dict):
        F = np.asarray(pareto_solutions.get('objectives', pareto_solutions.get('F')), dtype=float)
        X = pareto_solutions.get('parameters', pareto_solutions.get('X'))
    else:
        F = np.asarray(pareto_solutions, dtype=float)
        X = None

    if F.ndim == 1:
        F = F.reshape(1, -1)

    n = F.shape[0]
    n_obj = F.shape[1]

    ideal_point = np.min(F, axis=0)
    nadir_point = np.max(F, axis=0)

    if normalize:
        obj_range = nadir_point - ideal_point
        obj_range[obj_range == 0] = 1e-10
        F_norm = (F - ideal_point) / obj_range
    else:
        F_norm = F

    distances = np.sqrt(np.sum((F_norm - np.zeros(n_obj)) ** 2, axis=1))
    best_idx = int(np.argmin(distances))

    result = {
        'objectives': F[best_idx],
        'index': best_idx,
    }

    if X is not None:
        result['parameters'] = np.asarray(X)[best_idx]

    return result


def create_calibration_project(swat_TxtInOut, destination_dir=None, project_name=None,
                               set_working_dir=True):
    """
    Create a SWAT calibration project directory.

    Matches R: create_calibration_project(swat_TxtInOut, destination_dir, project_name, set_working_dir)

    Parameters
    ----------
    swat_TxtInOut : str or Path
        Path to existing SWAT TxtInOut folder.
    destination_dir : str or Path, optional
        Where to create the project. Default: current working directory.
    project_name : str
        Name for the new project.
    set_working_dir : bool
        If True, sets working directory to new TxtInOut. Default: True.

    Returns
    -------
    Path
        Path to the created TxtInOut directory.
    """
    swat_TxtInOut = Path(swat_TxtInOut)
    if not swat_TxtInOut.exists():
        raise FileNotFoundError(f"TxtInOut not found: {swat_TxtInOut}")

    if destination_dir is None:
        destination_dir = Path.cwd()
    else:
        destination_dir = Path(destination_dir)

    if project_name is None:
        project_name = swat_TxtInOut.name

    project_dir = destination_dir / project_name
    txtinout_dir = project_dir / 'TxtInOut'
    backup_dir = project_dir / 'Backup'

    txtinout_dir.mkdir(parents=True, exist_ok=True)
    backup_dir.mkdir(parents=True, exist_ok=True)

    output_files = {'output.rch', 'output.hru', 'output.sub', 'output.mgt',
                    'success.fin', 'print.prt', 'simulation.out'}

    for item in swat_TxtInOut.iterdir():
        if item.name in output_files:
            continue
        dest = txtinout_dir / item.name
        if item.is_dir():
            shutil.copytree(item, dest, dirs_exist_ok=True)
        else:
            shutil.copy2(item, dest)

    for item in txtinout_dir.iterdir():
        if item.name not in output_files:
            shutil.copy2(item, backup_dir / item.name)

    if set_working_dir:
        os.chdir(str(txtinout_dir))

    print(f"Calibration project created: {txtinout_dir}")
    return txtinout_dir


def calibrate_swat(fn=calculate_objectives, varNo=None, objDim=2, lowerBounds=None,
                   upperBounds=None, popSize=100, tourSize=2, generations=10,
                   cprob=0.7, XoverDistIdx=5, mprob=0.2, MuDistIdx=10,
                   TxtInOut_dir=None, cores=1, fn_args=None, required_libraries=None):
    """
    Perform multi-objective calibration of SWAT model using NSGA-II.

    Matches R: calibrate_swat(fn, varNo, objDim, lowerBounds, upperBounds,
                               popSize, tourSize, generations, cprob, XoverDistIdx,
                               mprob, MuDistIdx, TxtInOut_dir, cores, fn_args,
                               required_libraries)

    Parameters
    ----------
    fn : callable
        Objective function. Default: calculate_objectives.
    varNo : int
        Number of decision variables (parameters).
    objDim : int
        Number of objectives. Default: 2.
    lowerBounds : array-like
        Lower bounds for each parameter.
    upperBounds : array-like
        Upper bounds for each parameter.
    popSize : int
        Population size. Default: 100.
    tourSize : int
        Tournament size. Default: 2.
    generations : int
        Number of generations. Default: 10.
    cprob : float
        Crossover probability. Default: 0.7.
    XoverDistIdx : float
        Crossover distribution index. Default: 5.
    mprob : float
        Mutation probability. Default: 0.2.
    MuDistIdx : float
        Mutation distribution index. Default: 10.
    TxtInOut_dir : str or Path, optional
        Path to SWAT TxtInOut directory.
    cores : int
        Number of parallel cores. Default: 1.
    fn_args : dict, optional
        Arguments passed to objective function.
    required_libraries : list, optional
        Extra packages for workers.

    Returns
    -------
    dict
        Dictionary with 'parameters', 'objectives', 'paretoFrontRank',
        'crowdingDistance' (matching nsga2R output format).
    """
    if lowerBounds is None or upperBounds is None:
        raise ValueError("lowerBounds and upperBounds are required")

    lowerBounds = np.asarray(lowerBounds, dtype=float)
    upperBounds = np.asarray(upperBounds, dtype=float)

    if varNo is None:
        varNo = len(lowerBounds)

    if fn_args is None:
        fn_args = {}

    if TxtInOut_dir is not None:
        fn_args['TxtInOut_dir'] = str(TxtInOut_dir)

    result = nsga2R(
        fn=fn,
        varNo=varNo,
        objDim=objDim,
        lowerBounds=lowerBounds,
        upperBounds=upperBounds,
        popSize=popSize,
        tourSize=tourSize,
        generations=generations,
        cprob=cprob,
        XoverDistIdx=XoverDistIdx,
        mprob=mprob,
        MuDistIdx=MuDistIdx,
        fn_args=fn_args,
        cores=cores,
    )

    return result
