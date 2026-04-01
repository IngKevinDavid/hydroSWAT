"""
Hydrological performance metrics module.

Matches the R hydroSWAT API:
  gof_metrics(obs, sim, metric, minimize, all_metrics, digits)
  trmse(sim, obs, lambda)
  fdc_signature(sim, obs)
  pbias_fdc_midsegment(sim, obs, lowQ_EP, highQ_EP, na.rm, plot, ...)
  pbias_fdc_target_segment(sim, obs, lowQ_EP, highQ_EP, resolution, na.rm, plot, ...)
"""

import numpy as np
import pandas as pd
from scipy import stats


def _validate_inputs(simulated, observed):
    """Validate and clean simulated/observed arrays."""
    sim = np.asarray(simulated, dtype=float)
    obs = np.asarray(observed, dtype=float)

    if sim.shape != obs.shape:
        raise ValueError(f"Shape mismatch: simulated {sim.shape} vs observed {obs.shape}")

    valid = ~(np.isnan(sim) | np.isnan(obs))
    sim = sim[valid]
    obs = obs[valid]

    if len(sim) == 0:
        raise ValueError("No valid (non-NaN) paired observations found.")

    return sim, obs


def nse(simulated, observed):
    """
    Nash-Sutcliffe Efficiency.

    Range: -inf to 1.0 (1.0 = perfect fit).

    Parameters
    ----------
    simulated : array-like
        Simulated values.
    observed : array-like
        Observed values.

    Returns
    -------
    float
        NSE value.
    """
    sim, obs = _validate_inputs(simulated, observed)
    obs_mean = np.mean(obs)
    numerator = np.sum((obs - sim) ** 2)
    denominator = np.sum((obs - obs_mean) ** 2)
    if denominator == 0:
        return np.nan
    return 1.0 - (numerator / denominator)


def kge(simulated, observed):
    """
    Kling-Gupta Efficiency with components.

    Range: -inf to 1.0 (1.0 = perfect).

    Parameters
    ----------
    simulated : array-like
        Simulated values.
    observed : array-like
        Observed values.

    Returns
    -------
    dict
        Dictionary with keys: kge, r (correlation), alpha (variability ratio),
        beta (bias ratio).
    """
    sim, obs = _validate_inputs(simulated, observed)

    if np.std(obs) == 0 or np.std(sim) == 0:
        return {'kge': np.nan, 'r': np.nan, 'alpha': np.nan, 'beta': np.nan}

    pearson_result = stats.pearsonr(sim, obs)
    if hasattr(pearson_result, 'statistic'):
        r_val = float(pearson_result.statistic)
    else:
        r_val = float(pearson_result[0])

    alpha = np.std(sim) / np.std(obs)
    beta = np.mean(sim) / np.mean(obs)

    kge_val = 1.0 - np.sqrt(float((r_val - 1) ** 2) + float((alpha - 1) ** 2) + float((beta - 1) ** 2))

    return {'kge': kge_val, 'r': r_val, 'alpha': alpha, 'beta': beta}


def pbias(simulated, observed):
    """
    Percent Bias.

    Range: -inf to +inf (0 = perfect).
    Positive = overestimation, negative = underestimation.

    Parameters
    ----------
    simulated : array-like
        Simulated values.
    observed : array-like
        Observed values.

    Returns
    -------
    float
        PBIAS value.
    """
    sim, obs = _validate_inputs(simulated, observed)
    obs_sum = np.sum(obs)
    if obs_sum == 0:
        return np.nan
    return 100.0 * np.sum(sim - obs) / obs_sum


def rsr(simulated, observed):
    """
    RMSE-observations Standard deviation Ratio.

    Range: 0 to +inf (0 = perfect).

    Parameters
    ----------
    simulated : array-like
        Simulated values.
    observed : array-like
        Observed values.

    Returns
    -------
    float
        RSR value.
    """
    sim, obs = _validate_inputs(simulated, observed)
    rmse_val = np.sqrt(np.mean((sim - obs) ** 2))
    sigma_obs = np.std(obs, ddof=1)
    if sigma_obs == 0:
        return np.nan
    return rmse_val / sigma_obs


def r_squared(simulated, observed):
    """
    Coefficient of Determination (R-squared).

    Range: 0 to 1.0 (1.0 = perfect linear relationship).

    Parameters
    ----------
    simulated : array-like
        Simulated values.
    observed : array-like
        Observed values.

    Returns
    -------
    float
        R-squared value.
    """
    sim, obs = _validate_inputs(simulated, observed)
    pearson_result = stats.pearsonr(sim, obs)
    if hasattr(pearson_result, 'statistic'):
        r_val = float(pearson_result.statistic)
    else:
        r_val = float(pearson_result[0])
    return r_val ** 2


def rmse(simulated, observed):
    """
    Root Mean Square Error.

    Parameters
    ----------
    simulated : array-like
        Simulated values.
    observed : array-like
        Observed values.

    Returns
    -------
    float
        RMSE value.
    """
    sim, obs = _validate_inputs(simulated, observed)
    return np.sqrt(np.mean((sim - obs) ** 2))


def mae(simulated, observed):
    """
    Mean Absolute Error.

    Parameters
    ----------
    simulated : array-like
        Simulated values.
    observed : array-like
        Observed values.

    Returns
    -------
    float
        MAE value.
    """
    sim, obs = _validate_inputs(simulated, observed)
    return np.mean(np.abs(sim - obs))


def trmse(simulated, observed, lam=0.3):
    """
    Transformed RMSE (Box-Cox transformation).

    Matches R: trmse(sim, obs, lambda = 0.3)

    Uses Box-Cox transformation with parameter lambda to emphasize
    low-flow performance.

    Parameters
    ----------
    simulated : array-like
        Simulated values (must be non-negative).
    observed : array-like
        Observed values (must be non-negative).
    lam : float
        Box-Cox transformation parameter. Default: 0.3.
        lambda=0 gives log transformation, lambda=1 gives no transformation.

    Returns
    -------
    float
        TRMSE value.
    """
    sim, obs = _validate_inputs(simulated, observed)

    if np.any(sim < 0) or np.any(obs < 0):
        raise ValueError("TRMSE requires non-negative values.")

    def box_cox(x, lam):
        if abs(lam) < 1e-10:
            return np.log(x + 1e-10)
        return ((x + 1e-10) ** lam - 1) / lam

    sim_t = box_cox(sim, lam)
    obs_t = box_cox(obs, lam)

    return np.sqrt(np.mean((sim_t - obs_t) ** 2))


def flow_duration_curve(flows, exceedance=None):
    """
    Compute flow duration curve.

    Parameters
    ----------
    flows : array-like
        Streamflow values.
    exceedance : array-like, optional
        Exceedance probabilities to evaluate (0-100).
        If None, uses all sorted positions.

    Returns
    -------
    tuple
        (exceedance_pct, flow_values) arrays.
    """
    flows = np.asarray(flows, dtype=float)
    flows = flows[~np.isnan(flows)]
    flows_sorted = np.sort(flows)[::-1]
    n = len(flows_sorted)

    if exceedance is None:
        exceedance_pct = np.arange(1, n + 1) / (n + 1) * 100
    else:
        exceedance_pct = np.asarray(exceedance)
        flows_sorted = np.interp(
            exceedance_pct / 100,
            np.arange(1, n + 1) / (n + 1),
            flows_sorted,
        )

    return exceedance_pct, flows_sorted


def fdc_signature(simulated, observed):
    """
    Compute flow duration curve signatures for diagnostic analysis.

    Matches R: fdc_signature(sim, obs)

    Computes PBIAS for high-flow, mid-flow, and low-flow segments
    of the flow duration curve.

    Parameters
    ----------
    simulated : array-like
        Simulated streamflow.
    observed : array-like
        Observed streamflow.

    Returns
    -------
    dict
        Dictionary with FDC-based PBIAS values:
        - 'pbias_high': PBIAS for high flows (0-20% exceedance)
        - 'pbias_mid': PBIAS for mid flows (20-70% exceedance)
        - 'pbias_low': PBIAS for low flows (70-100% exceedance)
        - 'pbias_total': Overall PBIAS
    """
    sim, obs = _validate_inputs(simulated, observed)

    _, sim_fdc = flow_duration_curve(sim)
    _, obs_fdc = flow_duration_curve(obs)

    n = len(sim_fdc)
    hq_idx = int(0.2 * n)
    lq_idx = int(0.7 * n)

    def segment_pbias(sim_seg, obs_seg):
        obs_sum = np.sum(obs_seg)
        if obs_sum == 0:
            return np.nan
        return (np.sum(sim_seg) - obs_sum) / obs_sum * 100

    return {
        'pbias_high': segment_pbias(sim_fdc[:hq_idx], obs_fdc[:hq_idx]),
        'pbias_mid': segment_pbias(sim_fdc[hq_idx:lq_idx], obs_fdc[hq_idx:lq_idx]),
        'pbias_low': segment_pbias(sim_fdc[lq_idx:], obs_fdc[lq_idx:]),
        'pbias_total': pbias(sim, obs),
    }


def pbias_fdc_midsegment(simulated, observed, lowQ_EP=0.7, highQ_EP=0.2,
                         na_rm=True, plot=False, **kwargs):
    """
    Compute percent bias in FDC midsegment slope.

    Matches R: pbias_fdc_midsegment(sim, obs, lowQ_EP, highQ_EP, na.rm, plot, ...)

    Diagnoses vertical soil moisture redistribution by comparing
    the slope of the midsegment of the FDC.

    Parameters
    ----------
    simulated : array-like
        Simulated streamflow.
    observed : array-like
        Observed streamflow.
    lowQ_EP : float
        Low flow exceedance probability threshold. Default: 0.7.
    highQ_EP : float
        High flow exceedance probability threshold. Default: 0.2.
    na_rm : bool
        Whether to remove NA values. Default: True.
    plot : bool
        Whether to produce a plot. Default: False.

    Returns
    -------
    float
        PBIAS of FDC midsegment slope.
    """
    sim = np.asarray(simulated, dtype=float)
    obs = np.asarray(observed, dtype=float)

    if na_rm:
        valid = ~(np.isnan(sim) | np.isnan(obs))
        sim = sim[valid]
        obs = obs[valid]

    _, sim_fdc = flow_duration_curve(sim)
    _, obs_fdc = flow_duration_curve(obs)

    n = len(sim_fdc)
    hq_idx = int(highQ_EP * n)
    lq_idx = int(lowQ_EP * n)

    sim_mid = sim_fdc[hq_idx:lq_idx]
    obs_mid = obs_fdc[hq_idx:lq_idx]

    sim_slope = (sim_mid[0] - sim_mid[-1]) / (lowQ_EP - highQ_EP) if len(sim_mid) > 1 else sim_mid[0]
    obs_slope = (obs_mid[0] - obs_mid[-1]) / (lowQ_EP - highQ_EP) if len(obs_mid) > 1 else obs_mid[0]

    if obs_slope == 0:
        return np.nan

    result = (sim_slope - obs_slope) / obs_slope * 100

    if plot:
        from hydroswat.plotting import plot_fdc
        plot_fdc(simulated, observed, **kwargs)

    return result


def pbias_fdc_target_segment(simulated, observed, lowQ_EP, highQ_EP,
                             resolution=1e-4, na_rm=True, plot=False, **kwargs):
    """
    Compute percent bias in FDC target segment volume.

    Matches R: pbias_fdc_target_segment(sim, obs, lowQ_EP, highQ_EP, resolution, na.rm, plot, ...)

    Parameters
    ----------
    simulated : array-like
        Simulated streamflow.
    observed : array-like
        Observed streamflow.
    lowQ_EP : float
        Low flow exceedance probability threshold.
    highQ_EP : float
        High flow exceedance probability threshold.
    resolution : float
        Resolution for FDC computation. Default: 1e-4.
    na_rm : bool
        Whether to remove NA values. Default: True.
    plot : bool
        Whether to produce a plot. Default: False.

    Returns
    -------
    float
        PBIAS for the target segment.
    """
    sim = np.asarray(simulated, dtype=float)
    obs = np.asarray(observed, dtype=float)

    if na_rm:
        valid = ~(np.isnan(sim) | np.isnan(obs))
        sim = sim[valid]
        obs = obs[valid]

    exceedance = np.arange(0, 100 + resolution * 100, resolution * 100)
    exceedance = exceedance[exceedance <= 100]

    _, sim_fdc = flow_duration_curve(sim, exceedance=exceedance)
    _, obs_fdc = flow_duration_curve(obs, exceedance=exceedance)

    hq_idx = int(highQ_EP * 100 / (resolution * 100))
    lq_idx = int(lowQ_EP * 100 / (resolution * 100))

    hq_idx = min(hq_idx, len(sim_fdc) - 1)
    lq_idx = min(lq_idx, len(sim_fdc) - 1)

    sim_seg = sim_fdc[hq_idx:lq_idx + 1]
    obs_seg = obs_fdc[hq_idx:lq_idx + 1]

    obs_sum = np.sum(obs_seg)
    if obs_sum == 0:
        return np.nan

    result = (np.sum(sim_seg) - obs_sum) / obs_sum * 100

    if plot:
        from hydroswat.plotting import plot_fdc
        plot_fdc(simulated, observed, **kwargs)

    return result


def gof_metrics(obs, sim, metric=None, minimize=False, all_metrics=False, digits=4):
    """
    Compute goodness-of-fit metrics.

    Matches R: gof_metrics(obs, sim, metric, minimize, all_metrics, digits)

    Parameters
    ----------
    obs : array-like
        Observed values.
    sim : array-like
        Simulated values.
    metric : str or list of str, optional
        Specific metric(s) to compute. Options: 'nse', 'kge', 'pbias',
        'rsr', 'r_squared', 'rmse', 'mae', 'trmse'.
        If None and all_metrics=False, returns NSE and PBIAS.
    minimize : bool
        If True, return metrics as minimization objectives
        (1-NSE, |PBIAS|, etc.). Default: False.
    all_metrics : bool
        If True, compute all available metrics. Default: False.
    digits : int
        Number of decimal places for rounding. Default: 4.

    Returns
    -------
    dict or float
        Dictionary of metrics, or single value if one metric requested.
    """
    sim_arr, obs_arr = _validate_inputs(sim, obs)

    if all_metrics or (metric is None and not all_metrics):
        if all_metrics:
            metrics = {
                'nse': round(nse(sim_arr, obs_arr), digits),
                'kge': round(kge(sim_arr, obs_arr)['kge'], digits),
                'pbias': round(pbias(sim_arr, obs_arr), digits),
                'rsr': round(rsr(sim_arr, obs_arr), digits),
                'r_squared': round(r_squared(sim_arr, obs_arr), digits),
                'rmse': round(rmse(sim_arr, obs_arr), digits),
                'mae': round(mae(sim_arr, obs_arr), digits),
                'trmse': round(trmse(sim_arr, obs_arr), digits),
            }
        else:
            metrics = {
                'nse': round(nse(sim_arr, obs_arr), digits),
                'pbias': round(pbias(sim_arr, obs_arr), digits),
            }
    else:
        if isinstance(metric, str):
            metric = [metric]

        metrics = {}
        for m in metric:
            m = m.lower()
            if m == 'nse':
                metrics['nse'] = round(nse(sim_arr, obs_arr), digits)
            elif m == 'kge':
                metrics['kge'] = round(kge(sim_arr, obs_arr)['kge'], digits)
            elif m == 'pbias':
                metrics['pbias'] = round(pbias(sim_arr, obs_arr), digits)
            elif m == 'rsr':
                metrics['rsr'] = round(rsr(sim_arr, obs_arr), digits)
            elif m == 'r_squared' or m == 'r2':
                metrics['r_squared'] = round(r_squared(sim_arr, obs_arr), digits)
            elif m == 'rmse':
                metrics['rmse'] = round(rmse(sim_arr, obs_arr), digits)
            elif m == 'mae':
                metrics['mae'] = round(mae(sim_arr, obs_arr), digits)
            elif m == 'trmse':
                metrics['trmse'] = round(trmse(sim_arr, obs_arr), digits)

    if minimize:
        minimized = {}
        for k, v in metrics.items():
            if k == 'nse':
                minimized[k] = round(1.0 - v, digits)
            elif k == 'kge':
                minimized[k] = round(1.0 - v, digits)
            elif k == 'r_squared':
                minimized[k] = round(1.0 - v, digits)
            elif k == 'pbias':
                minimized[k] = round(abs(v), digits)
            elif k == 'rsr':
                minimized[k] = v
            else:
                minimized[k] = v
        metrics = minimized

    if len(metrics) == 1:
        return list(metrics.values())[0]

    return metrics
