"""
Multi-objective calibration module for SWAT using NSGA-II.

Matches the R hydroSWAT API:
  calibrate_swat(fn, varNo, objDim, lowerBounds, upperBounds, popSize, tourSize,
                 generations, cprob, XoverDistIdx, mprob, MuDistIdx,
                 TxtInOut_dir, cores, fn_args, required_libraries)
  calculate_objectives(parameter_values, fn_args)
  evaluate_swat(rch_output, observed_data, target_id, variable, metrics,
                start_dates, end_dates, all_metrics)
  best_compromise_solution(pareto_solutions, normalize)
  create_calibration_project(swat_TxtInOut, destination_dir, project_name, set_working_dir)
"""

import os
import shutil
import numpy as np
import pandas as pd
from pathlib import Path
from joblib import Parallel, delayed
from tqdm import tqdm

from pymoo.core.problem import ElementwiseProblem
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.operators.sampling.rnd import FloatRandomSampling
from pymoo.optimize import minimize
from pymoo.termination import get_termination

from hydroswat.metrics import nse, pbias, kge, gof_metrics
from hydroswat.parameters import apply_parameters
from hydroswat.runner import run_swat
from hydroswat.io import output_rch


def calculate_objectives(parameter_values, fn_args=None):
    """
    Compute calibration objectives for the SWAT model.

    Matches R: calculate_objectives(parameter_values, fn_args)

    Parameters
    ----------
    parameter_values : array-like
        Parameter values to evaluate.
    fn_args : dict, optional
        Additional arguments for objective computation:
        - 'observed': observed streamflow data
        - 'simulated': simulated streamflow data
        - 'objectives': list of objective names

    Returns
    -------
    list
        Computed objective values.
    """
    if fn_args is None:
        fn_args = {}

    objectives = fn_args.get('objectives', ['1-nse', 'abs-pbias'])
    results = []

    sim = fn_args.get('simulated')
    obs = fn_args.get('observed')

    if sim is None or obs is None:
        return [1e6] * len(objectives)

    sim = np.asarray(sim, dtype=float)
    obs = np.asarray(obs, dtype=float)

    min_len = min(len(sim), len(obs))
    sim = sim[:min_len]
    obs = obs[:min_len]

    for obj_name in objectives:
        obj_name = obj_name.lower()
        if obj_name == '1-nse':
            nse_val = nse(sim, obs)
            results.append(1.0 - nse_val if not np.isnan(nse_val) else 1e6)
        elif obj_name == 'abs-pbias':
            pbias_val = pbias(sim, obs)
            results.append(abs(pbias_val) if not np.isnan(pbias_val) else 1e6)
        elif obj_name == '1-kge':
            kge_result = kge(sim, obs)
            kge_val = kge_result['kge']
            results.append(1.0 - kge_val if not np.isnan(kge_val) else 1e6)
        elif obj_name == 'rmse':
            results.append(float(np.sqrt(np.mean((sim - obs) ** 2))))
        elif obj_name == 'trmse':
            from hydroswat.metrics import trmse
            results.append(trmse(sim, obs))
        elif obj_name == 'nse':
            nse_val = nse(sim, obs)
            results.append(-nse_val if not np.isnan(nse_val) else 1e6)
        elif obj_name == 'kge':
            kge_result = kge(sim, obs)
            kge_val = kge_result['kge']
            results.append(-kge_val if not np.isnan(kge_val) else 1e6)
        elif obj_name == 'pbias':
            pbias_val = pbias(sim, obs)
            results.append(abs(pbias_val) if not np.isnan(pbias_val) else 1e6)
        else:
            results.append(1e6)

    return results


def evaluate_swat(rch_output, observed_data, target_id=None, variable="FLOW_OUTcms",
                  metrics=None, start_dates=None, end_dates=None, all_metrics=False):
    """
    Evaluate SWAT model performance.

    Matches R: evaluate_swat(rch_output, observed_data, target_id, variable, metrics,
                             start_dates, end_dates, all_metrics)

    Parameters
    ----------
    rch_output : DataFrame, str, or Path
        Reach output data or path to output.rch file.
    observed_data : array-like or DataFrame
        Observed streamflow data.
    target_id : int, optional
        Reach ID to evaluate. If None, uses first reach.
    variable : str
        Variable name to extract. Default: "FLOW_OUTcms".
    metrics : list of str, optional
        Specific metrics to compute.
    start_dates : str or datetime, optional
        Start date for evaluation period.
    end_dates : str or datetime, optional
        End date for evaluation period.
    all_metrics : bool
        Whether to compute all available metrics. Default: False.

    Returns
    -------
    dict
        Dictionary of computed metrics.
    """
    if isinstance(rch_output, (str, Path)):
        rch_data = output_rch(rch_output)
    elif isinstance(rch_output, pd.DataFrame):
        rch_data = rch_output
    else:
        raise TypeError("rch_output must be a DataFrame or file path")

    if target_id is not None:
        rch_data = rch_data[rch_data['RCH'] == target_id]

    if variable in rch_data.columns:
        simulated = rch_data[variable].values
    else:
        available = [c for c in rch_data.columns if 'FLOW' in c.upper()]
        if available:
            simulated = rch_data[available[0]].values
        else:
            raise ValueError(f"Variable '{variable}' not found in reach output")

    if isinstance(observed_data, pd.DataFrame):
        if 'date' in observed_data.columns:
            obs_df = observed_data.copy()
            if start_dates is not None:
                obs_df = obs_df[pd.to_datetime(obs_df['date']) >= pd.to_datetime(start_dates)]
            if end_dates is not None:
                obs_df = obs_df[pd.to_datetime(obs_df['date']) <= pd.to_datetime(end_dates)]
            flow_col = 'flow' if 'flow' in obs_df.columns else obs_df.select_dtypes(include=[np.number]).columns[0]
            observed = obs_df[flow_col].values
        else:
            observed = observed_data.iloc[:, 0].values
    else:
        observed = np.asarray(observed_data, dtype=float)

    min_len = min(len(simulated), len(observed))
    simulated = simulated[:min_len]
    observed = observed[:min_len]

    return gof_metrics(observed, simulated, metric=metrics, all_metrics=all_metrics)


def best_compromise_solution(pareto_solutions, normalize=True):
    """
    Find optimal Pareto solution using Euclidean distance to ideal point.

    Matches R: best_compromise_solution(pareto_solutions, normalize = TRUE)

    Parameters
    ----------
    pareto_solutions : dict or object
        Pareto front solutions with:
        - 'F' or 'objectives': objective values (n_solutions, n_objectives)
        - 'X' or 'parameters': parameter values (n_solutions, n_params)
        Or a pymoo result object.
    normalize : bool
        Whether to normalize objectives before computing distance.
        Default: True.

    Returns
    -------
    dict
        Dictionary with keys:
        - 'best_idx': index of best solution
        - 'best_F': objective values of best solution
        - 'best_X': parameter values of best solution
        - 'distances': normalized distances for all solutions
        - 'ideal_point': ideal (best) point
        - 'nadir_point': nadir (worst) point
    """
    if hasattr(pareto_solutions, 'F'):
        F = np.asarray(pareto_solutions.F, dtype=float)
        X = np.asarray(pareto_solutions.X, dtype=float) if hasattr(pareto_solutions, 'X') else None
    elif isinstance(pareto_solutions, dict):
        F = np.asarray(pareto_solutions.get('F', pareto_solutions.get('objectives')), dtype=float)
        X = np.asarray(pareto_solutions.get('X', pareto_solutions.get('parameters'))) if 'X' in pareto_solutions or 'parameters' in pareto_solutions else None
    else:
        F = np.asarray(pareto_solutions, dtype=float)
        X = None

    if F.ndim == 1:
        F = F.reshape(1, -1)

    n_obj = F.shape[1]
    weights = np.ones(n_obj) / n_obj

    ideal_point = np.min(F, axis=0)
    nadir_point = np.max(F, axis=0)

    if normalize:
        obj_range = nadir_point - ideal_point
        obj_range[obj_range == 0] = 1e-10
        F_normalized = (F - ideal_point) / obj_range
    else:
        F_normalized = F

    ideal_normalized = np.zeros(n_obj)
    distances = np.sqrt(np.sum(weights * (F_normalized - ideal_normalized) ** 2, axis=1))
    best_idx = int(np.argmin(distances))

    result = {
        'best_idx': best_idx,
        'best_F': F[best_idx],
        'distances': distances,
        'ideal_point': ideal_point,
        'nadir_point': nadir_point,
    }

    if X is not None:
        result['best_X'] = X[best_idx]

    return result


def create_calibration_project(swat_TxtInOut, project_name, destination_dir=None,
                               set_working_dir=True):
    """
    Create a SWAT calibration project directory.

    Matches R: create_calibration_project(swat_TxtInOut, destination_dir, project_name, set_working_dir)

    Parameters
    ----------
    swat_TxtInOut : str or Path
        Path to the SWAT TxtInOut directory or project directory.
    project_name : str
        Name for the calibration project.
    destination_dir : str or Path, optional
        Parent directory for the project. If None, uses current directory.
    set_working_dir : bool
        Whether to set the working directory to the new project.
        Default: True.

    Returns
    -------
    Path
        Path to the created calibration project.
    """
    swat_TxtInOut = Path(swat_TxtInOut)

    if destination_dir is None:
        destination_dir = Path.cwd()
    else:
        destination_dir = Path(destination_dir)

    project_dir = destination_dir / project_name
    project_dir.mkdir(parents=True, exist_ok=True)

    if swat_TxtInOut.is_dir():
        for item in swat_TxtInOut.iterdir():
            dest = project_dir / item.name
            if item.is_dir():
                shutil.copytree(item, dest, dirs_exist_ok=True)
            else:
                shutil.copy2(item, dest)

    if set_working_dir:
        os.chdir(str(project_dir))

    return project_dir


class SWATCalibrationProblem(ElementwiseProblem):
    """
    SWAT calibration problem for NSGA-II optimization.

    Wraps SWAT model execution and objective calculation into
    a pymoo-compatible problem definition.
    """

    def __init__(self, varNo, lowerBounds, upperBounds, objDim=2,
                 TxtInOut_dir=None, fn_args=None, **kwargs):
        """
        Initialize the calibration problem.

        Parameters
        ----------
        varNo : int
            Number of decision variables (parameters).
        lowerBounds : array-like
            Lower bounds for each parameter.
        upperBounds : array-like
            Upper bounds for each parameter.
        objDim : int
            Number of objectives. Default: 2.
        TxtInOut_dir : str or Path, optional
            Path to the SWAT TxtInOut directory.
        fn_args : dict, optional
            Additional arguments for objective computation.
        """
        self.TxtInOut_dir = Path(TxtInOut_dir) if TxtInOut_dir else Path.cwd()
        self.fn_args = fn_args or {}
        self.objDim = objDim
        self.varNo = varNo

        xl = np.asarray(lowerBounds, dtype=float)
        xu = np.asarray(upperBounds, dtype=float)

        super().__init__(
            n_var=varNo,
            n_obj=objDim,
            xl=xl,
            xu=xu,
        )

    def _evaluate(self, x, out, *args, **kwargs):
        """Evaluate a single parameter set."""
        try:
            sim = self._run_simulation(x)
            if sim is None:
                out["F"] = [1e6] * self.n_obj
                return

            fn_args = self.fn_args.copy()
            fn_args['simulated'] = sim
            objectives = calculate_objectives(x, fn_args)
            out["F"] = objectives[:self.n_obj]

        except Exception:
            out["F"] = [1e6] * self.n_obj

    def _run_simulation(self, params):
        """Run SWAT simulation with given parameters."""
        try:
            param_dict = {}
            param_names = self.fn_args.get('param_names', [])
            for i, val in enumerate(params):
                if i < len(param_names):
                    param_dict[param_names[i]] = ('v', val)

            if param_dict:
                apply_parameters(self.TxtInOut_dir, [
                    {'parameter': k, 'component': 'hru', 'value': v[1], 'method': v[0]}
                    for k, v in param_dict.items()
                ])

            from hydroswat.runner import run_swat_exe
            exe_path = self.TxtInOut_dir.parent / 'swat.exe'
            if not exe_path.exists():
                exe_path = self.TxtInOut_dir / 'swat.exe'

            if exe_path.exists():
                import subprocess
                import platform
                creation_flags = subprocess.CREATE_NO_WINDOW if platform.system() == 'Windows' else 0
                subprocess.run(
                    [str(exe_path)],
                    cwd=str(self.TxtInOut_dir),
                    capture_output=True,
                    timeout=300,
                    creationflags=creation_flags,
                )

            rch_file = self.TxtInOut_dir / 'output.rch'
            if not rch_file.exists():
                return None

            rch_data = output_rch(str(rch_file))
            flow_col = 'FLOW_OUTcms' if 'FLOW_OUTcms' in rch_data.columns else rch_data.columns[-1]
            return rch_data[flow_col].values

        except Exception:
            return None


def calibrate_swat(fn=None, varNo=None, objDim=2, lowerBounds=None,
                   upperBounds=None, popSize=100, tourSize=2, generations=10,
                   cprob=0.7, XoverDistIdx=5, mprob=0.2, MuDistIdx=10,
                   TxtInOut_dir=None, cores=1, fn_args=None,
                   required_libraries=None):
    """
    Perform multi-objective calibration of SWAT model using NSGA-II.

    Matches R: calibrate_swat(fn, varNo, objDim, lowerBounds, upperBounds,
                               popSize, tourSize, generations, cprob, XoverDistIdx,
                               mprob, MuDistIdx, TxtInOut_dir, cores, fn_args,
                               required_libraries)

    Parameters
    ----------
    fn : callable, optional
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
        Tournament size for selection. Default: 2.
    generations : int
        Number of generations. Default: 10.
    cprob : float
        Crossover probability. Default: 0.7.
    XoverDistIdx : float
        Crossover distribution index (eta). Default: 5.
    mprob : float
        Mutation probability. Default: 0.2.
    MuDistIdx : float
        Mutation distribution index (eta). Default: 10.
    TxtInOut_dir : str or Path, optional
        Path to the SWAT TxtInOut directory.
    cores : int
        Number of cores for parallel processing. Default: 1.
    fn_args : dict, optional
        Additional arguments for the objective function.
    required_libraries : list, optional
        List of required Python libraries.

    Returns
    -------
    dict
        Dictionary with calibration results:
        - 'X': parameter sets of Pareto front
        - 'F': objective values of Pareto front
        - 'best': best compromise solution
        - 'res': full pymoo result object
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
        fn_args['TxtInOut_dir'] = TxtInOut_dir

    problem = SWATCalibrationProblem(
        varNo=varNo,
        lowerBounds=lowerBounds,
        upperBounds=upperBounds,
        objDim=objDim,
        TxtInOut_dir=TxtInOut_dir,
        fn_args=fn_args,
    )

    algorithm = NSGA2(
        pop_size=popSize,
        sampling=FloatRandomSampling(),
        crossover=SBX(prob=cprob, eta=XoverDistIdx),
        mutation=PM(eta=MuDistIdx),
        eliminate_duplicates=True,
    )

    termination = get_termination("n_gen", generations)

    res = minimize(
        problem,
        algorithm,
        termination,
        seed=42,
        save_history=True,
        verbose=True,
    )

    X = res.X
    F = res.F

    best = best_compromise_solution(res, normalize=True)

    result = {
        'X': X,
        'F': F,
        'best': best,
        'res': res,
    }

    return result
