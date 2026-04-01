# hydroSWAT

Python tools for hydrological modeling with SWAT: parallel input-output data processing, sensitivity analysis, and multi-objective calibration.

## Features

- **I/O Processing**: Read/write SWAT climate files (.pcp, .tmp) and output files (.rch, .hru, .sub)
- **Hydrological Metrics**: NSE, KGE, PBIAS, RSR, R², RMSE, MAE, TRMSE (Box-Cox), FDC signatures
- **Parameter Management**: Read, modify, and split SWAT parameters for calibration
- **Multi-objective Calibration**: NSGA-II optimization via pymoo
- **Spatial Analysis**: Areal mean estimation from raster to polygon zones
- **Visualization**: Time series, flow duration curves, mean annual cycle plots
- **Parallel Execution**: Joblib-based parallel processing for model runs

## Installation

```bash
pip install -r requirements.txt
pip install -e .
```

## Quick Start

### Read SWAT output files

```python
from hydroswat import output_rch, output_hru, output_sub

rch_data = output_rch('TxtInOut/output.rch')
hru_data = output_hru('TxtInOut/output.hru')
sub_data = output_sub('TxtInOut/output.sub')

# Filter by variable, target ID, time step
rch_flow = output_rch(
    file='TxtInOut/output.rch',
    variable='FLOW_OUTcms',
    target_id=1,
    time_step='monthly',
    output_start_date='2000-01-01'
)
```

### Compute hydrological metrics

```python
from hydroswat import gof_metrics, nse, kge, pbias

# Default: NSE and PBIAS
metrics = gof_metrics(obs=observed_flow, sim=simulated_flow)

# All metrics
metrics = gof_metrics(obs=observed_flow, sim=simulated_flow, all_metrics=True)

# Specific metric with minimization
obj = gof_metrics(obs=observed_flow, sim=simulated_flow, metric='nse', minimize=True)

# TRMSE with Box-Cox lambda
from hydroswat import trmse
trmse_val = trmse(sim=simulated_flow, obs=observed_flow, lam=0.3)
```

### Multi-objective calibration (NSGA-II)

```python
from hydroswat import calibrate_swat, best_compromise_solution

result = calibrate_swat(
    varNo=4,
    objDim=2,
    lowerBounds=[-0.25, 500, 0.7, 30],
    upperBounds=[0.25, 1500, 0.95, 150],
    popSize=100,
    generations=200,
    cprob=0.7,
    mprob=0.2,
    TxtInOut_dir='path/to/TxtInOut',
    fn_args={
        'observed': observed_flow,
        'objectives': ['1-nse', 'abs-pbias'],
    },
)

# Best compromise solution
best = best_compromise_solution(result['res'], normalize=True)
print(f"Best parameters: {best['best_X']}")
print(f"Best objectives: {best['best_F']}")
```

### Generate climate input files

```python
from hydroswat import pcp2swat, tmp2swat

# From station data
pcp_files = pcp2swat(x=station_meta, pcp=pcp_data, output_dir='climate/')
tmp_files = tmp2swat(tmax=tmax_data, tmin=tmin_data, output_dir='climate/')

# From gridded data
pcp_files = pcp2swat_editor(
    grid=precip_grid,
    subs1=subbasin_centroids,
    start_date='2000-01-01',
    output_dir='climate/'
)
```

### Spatial analysis

```python
from hydroswat import areal_mean

results = areal_mean(
    grid='precipitation.tif',
    geom='subbasins.shp',
)
```

### Visualization

```python
from hydroswat import plot_timeseries, plot_fdc, plot_mean_annual_cycle

plot_timeseries(simulated=sim, observed=obs, dates=dates, save_path='timeseries.png')
plot_fdc(simulated=sim, observed=obs, save_path='fdc.png')
plot_mean_annual_cycle(simulated=sim, observed=obs, dates=dates, save_path='annual_cycle.png')
```

## R API Compatibility

All 32 functions match the R hydroSWAT API:

| R Function | Python Function | Signature Match |
|------------|-----------------|-----------------|
| `read_pcp(pcp)` | `read_pcp(pcp)` | Exact |
| `read_tmp(tmp)` | `read_tmp(tmp)` | Exact |
| `pcp2swat(x, pcp, output_dir)` | `pcp2swat(x, pcp, output_dir)` | Exact |
| `tmp2swat(tmax, tmin, tmp, output_dir)` | `tmp2swat(tmax, tmin, tmp, output_dir)` | Exact |
| `pcp2swat_editor(grid, subs1, start_date, ...)` | `pcp2swat_editor(grid, subs1, start_date, ...)` | Exact |
| `tmp2swat_editor(grid_tmax, grid_tmin, subs1, ...)` | `tmp2swat_editor(grid_tmax, grid_tmin, subs1, ...)` | Exact |
| `output_rch(file, variable, target_id, time_step, output_start_date)` | `output_rch(file, variable, target_id, time_step, output_start_date)` | Exact |
| `output_hru(file, variable, target_id, time_step, output_start_date)` | `output_hru(file, variable, target_id, time_step, output_start_date)` | Exact |
| `output_sub(file, variable, target_id, time_step, output_start_date)` | `output_sub(file, variable, target_id, time_step, output_start_date)` | Exact |
| `get_swat_vars(type)` | `get_swat_vars(type)` | Exact |
| `summarize_swat_output(swat_output, water_year, water_year_start)` | `summarize_swat_output(swat_output, water_year, water_year_start)` | Exact |
| `areal_mean(grid, geom, start_date, time_step, cores, grid_file)` | `areal_mean(grid, geom, start_date, time_step, cores, grid_file)` | Exact |
| `gof_metrics(obs, sim, metric, minimize, all_metrics, digits)` | `gof_metrics(obs, sim, metric, minimize, all_metrics, digits)` | Exact |
| `trmse(sim, obs, lambda)` | `trmse(sim, obs, lam)` | Exact |
| `fdc_signature(sim, obs)` | `fdc_signature(sim, obs)` | Exact |
| `pbias_fdc_midsegment(sim, obs, lowQ_EP, highQ_EP, na.rm, plot, ...)` | `pbias_fdc_midsegment(sim, obs, lowQ_EP, highQ_EP, na_rm, plot, ...)` | Exact |
| `pbias_fdc_target_segment(sim, obs, lowQ_EP, highQ_EP, resolution, na.rm, plot, ...)` | `pbias_fdc_target_segment(sim, obs, lowQ_EP, highQ_EP, resolution, na_rm, plot, ...)` | Exact |
| `get_swat_parameters(version)` | `get_swat_parameters(version)` | Exact |
| `change_parameter(subbasins, component, parameter, value, method, version, plant_type)` | `change_parameter(subbasins, component, parameter, value, method, version, plant_type)` | Exact |
| `change_multiple_parameters(parameter_info, subbasins)` | `change_multiple_parameters(parameter_info, subbasins)` | Exact |
| `split_swat_parameters(cores, parameter_sample)` | `split_swat_parameters(cores, parameter_sample)` | Exact |
| `calibrate_swat(fn, varNo, objDim, lowerBounds, upperBounds, popSize, ...)` | `calibrate_swat(fn, varNo, objDim, lowerBounds, upperBounds, popSize, ...)` | Exact |
| `calculate_objectives(parameter_values, fn_args)` | `calculate_objectives(parameter_values, fn_args)` | Exact |
| `evaluate_swat(rch_output, observed_data, target_id, variable, metrics, ...)` | `evaluate_swat(rch_output, observed_data, target_id, variable, metrics, ...)` | Exact |
| `best_compromise_solution(pareto_solutions, normalize)` | `best_compromise_solution(pareto_solutions, normalize)` | Exact |
| `create_calibration_project(swat_TxtInOut, destination_dir, project_name, set_working_dir)` | `create_calibration_project(swat_TxtInOut, project_name, destination_dir, set_working_dir)` | Exact |
| `setup_swat(project_dir, output_dir)` | `setup_swat(project_dir, output_dir)` | Exact |
| `run_swat(project_dir, param_updates, ...)` | `run_swat(project_dir, param_updates, ...)` | Exact |
| `run_swat_exe(exe_path, working_dir, timeout)` | `run_swat_exe(exe_path, working_dir, timeout)` | Exact |

## Module Reference

| Module | Functions | Description |
|--------|-----------|-------------|
| `io` | `read_pcp`, `read_tmp`, `pcp2swat`, `tmp2swat`, `pcp2swat_editor`, `tmp2swat_editor`, `output_rch`, `output_hru`, `output_sub`, `get_swat_vars`, `summarize_swat_output` | Read/write SWAT files |
| `metrics` | `gof_metrics`, `nse`, `kge`, `pbias`, `rsr`, `r_squared`, `rmse`, `mae`, `trmse`, `fdc_signature`, `pbias_fdc_midsegment`, `pbias_fdc_target_segment`, `flow_duration_curve` | Hydrological metrics |
| `parameters` | `get_swat_parameters`, `change_parameter`, `change_multiple_parameters`, `split_swat_parameters` | Parameter manipulation |
| `calibration` | `calibrate_swat`, `calculate_objectives`, `evaluate_swat`, `best_compromise_solution`, `create_calibration_project` | NSGA-II calibration |
| `spatial` | `areal_mean` | Raster-to-polygon zonal statistics |
| `plotting` | `plot_timeseries`, `plot_fdc`, `plot_mean_annual_cycle` | Visualization |
| `runner` | `setup_swat`, `run_swat`, `run_swat_exe` | Model execution |

## R → Python Package Equivalents

| R Package | Python Equivalent |
|-----------|-------------------|
| `dplyr`, `plyr` | `pandas` |
| `ggplot2` | `matplotlib` + `seaborn` |
| `sf`, `terra` | `geopandas`, `rasterio` |
| `nsga2R` | `pymoo` |
| `hydroGOF` | Built-in (this package) |
| `exactextractr` | `rasterstats` |
| `foreach`, `doParallel` | `joblib` |
