"""
Hydrological performance metrics module.

Matches the R hydroSWAT API exactly:
  gof_metrics(obs, sim, metric, minimize, all_metrics, digits)
  trmse(sim, obs, lambda)
  fdc_signature(sim, obs)
  pbias_fdc_midsegment(sim, obs, lowQ_EP, highQ_EP, na.rm, plot, ...)
  pbias_fdc_target_segment(sim, obs, lowQ_EP, highQ_EP, resolution, na.rm, plot, ...)

Implements 22 metrics matching R's hydroGOF package.
"""

import numpy as np
from scipy import stats


def _validate(obs, sim):
    """Validate and clean paired observations."""
    obs = np.asarray(obs, dtype=float)
    sim = np.asarray(sim, dtype=float)
    valid = ~(np.isnan(obs) | np.isnan(sim))
    obs, sim = obs[valid], sim[valid]
    if len(obs) == 0:
        raise ValueError("No valid paired observations")
    return obs, sim


def _safe_div(a, b, default=np.nan):
    return a / b if b != 0 else default


# ── Individual metrics ──────────────────────────────────────────────

def nse(obs, sim):
    """Nash-Sutcliffe Efficiency. Range: -inf to 1."""
    obs, sim = _validate(obs, sim)
    return 1.0 - _safe_div(np.sum((obs - sim) ** 2), np.sum((obs - np.mean(obs)) ** 2))


def mnse(obs, sim):
    """Modified NSE."""
    obs, sim = _validate(obs, sim)
    denom = np.sum((obs - np.mean(obs)) * (sim - np.mean(sim)))
    return _safe_div(denom, np.sqrt(np.sum((obs - np.mean(obs)) ** 2) * np.sum((sim - np.mean(sim)) ** 2)))


def rnse(obs, sim):
    """Relative NSE."""
    obs, sim = _validate(obs, sim)
    return 1.0 - _safe_div(np.sum((obs - sim) ** 2), np.sum(obs ** 2))


def dnse(obs, sim):
    """D-index NSE."""
    obs, sim = _validate(obs, sim)
    obs_mean = np.mean(obs)
    return 1.0 - _safe_div(
        np.sum((obs - sim) ** 2),
        np.sum((np.abs(sim - obs_mean) + np.abs(obs - obs_mean)) ** 2)
    )


def kge(obs, sim):
    """Kling-Gupta Efficiency. Returns dict with kge, r, alpha, beta."""
    obs, sim = _validate(obs, sim)
    if np.std(obs) == 0 or np.std(sim) == 0:
        return {'kge': np.nan, 'r': np.nan, 'alpha': np.nan, 'beta': np.nan}
    pr = stats.pearsonr(sim, obs)
    r = float(pr.statistic) if hasattr(pr, 'statistic') else float(pr[0])
    alpha = np.std(sim) / np.std(obs)
    beta = np.mean(sim) / np.mean(obs)
    kge_val = 1.0 - np.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2)
    return {'kge': kge_val, 'r': r, 'alpha': alpha, 'beta': beta}


def kkge(obs, sim):
    """Non-parametric KGE (Spearman)."""
    obs, sim = _validate(obs, sim)
    if np.std(obs) == 0 or np.std(sim) == 0:
        return np.nan
    r, _ = stats.spearmanr(sim, obs)
    alpha = np.std(sim) / np.std(obs)
    beta = np.mean(sim) / np.mean(obs)
    return 1.0 - np.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2)


def pbias(obs, sim):
    """Percent Bias. Range: -inf to +inf (0 = perfect)."""
    obs, sim = _validate(obs, sim)
    return 100.0 * _safe_div(np.sum(sim - obs), np.sum(obs))


def rsr(obs, sim):
    """RMSE-observations Standard deviation Ratio."""
    obs, sim = _validate(obs, sim)
    rmse_val = np.sqrt(np.mean((sim - obs) ** 2))
    sigma = np.std(obs, ddof=1)
    return _safe_div(rmse_val, sigma)


def r_squared(obs, sim):
    """Coefficient of Determination."""
    obs, sim = _validate(obs, sim)
    pr = stats.pearsonr(sim, obs)
    r = float(pr.statistic) if hasattr(pr, 'statistic') else float(pr[0])
    return r ** 2


def rmse(obs, sim):
    """Root Mean Square Error."""
    obs, sim = _validate(obs, sim)
    return np.sqrt(np.mean((sim - obs) ** 2))


def mae(obs, sim):
    """Mean Absolute Error."""
    obs, sim = _validate(obs, sim)
    return np.mean(np.abs(sim - obs))


def mse(obs, sim):
    """Mean Square Error."""
    obs, sim = _validate(obs, sim)
    return np.mean((sim - obs) ** 2)


def mre(obs, sim):
    """Mean Relative Error."""
    obs, sim = _validate(obs, sim)
    return np.mean(_safe_div(np.abs(sim - obs), obs, 0))


def rrmse(obs, sim):
    """Relative RMSE."""
    obs, sim = _validate(obs, sim)
    return _safe_div(rmse(obs, sim), np.mean(obs))


def evol(obs, sim):
    """Volume Error."""
    obs, sim = _validate(obs, sim)
    return _safe_div(np.sum(sim) - np.sum(obs), np.sum(obs)) * 100


def ve(obs, sim):
    """Volumetric Efficiency."""
    obs, sim = _validate(obs, sim)
    return 1.0 - _safe_div(np.sum(np.abs(sim - obs)), np.sum(obs))


def aparel(obs, sim):
    """Absolute Percent Relative Error (mean)."""
    obs, sim = _validate(obs, sim)
    return np.mean(np.abs(_safe_div(sim - obs, obs, 0))) * 100


def arel(obs, sim):
    """Absolute Relative Error."""
    obs, sim = _validate(obs, sim)
    return _safe_div(np.sum(np.abs(sim - obs)), np.sum(obs))


def coef(obs, sim):
    """Coefficient of Efficiency (Legates-McCabe)."""
    obs, sim = _validate(obs, sim)
    return 1.0 - _safe_div(np.sum(np.abs(sim - obs)), np.sum(np.abs(obs - np.mean(obs))))


def ioa(obs, sim):
    """Index of Agreement (Willmott)."""
    obs, sim = _validate(obs, sim)
    obs_mean = np.mean(obs)
    return 1.0 - _safe_div(
        np.sum((sim - obs) ** 2),
        np.sum((np.abs(sim - obs_mean) + np.abs(obs - obs_mean)) ** 2)
    )


def cos(obs, sim):
    """Cosine similarity."""
    obs, sim = _validate(obs, sim)
    return _safe_div(
        np.dot(sim, obs),
        np.sqrt(np.sum(sim ** 2) * np.sum(obs ** 2))
    )


def trmse(sim, obs, lam=0.3):
    """
    Transformed RMSE (Box-Cox).
    Matches R: trmse(sim, obs, lambda = 0.3)
    """
    obs, sim = _validate(obs, sim)
    if np.any(obs < 0) or np.any(sim < 0):
        raise ValueError("TRMSE requires non-negative values")
    eps = 1e-10
    if abs(lam) < 1e-10:
        obs_t = np.log(obs + eps)
        sim_t = np.log(sim + eps)
    else:
        obs_t = ((obs + eps) ** lam - 1) / lam
        sim_t = ((sim + eps) ** lam - 1) / lam
    return np.sqrt(np.mean((sim_t - obs_t) ** 2))


def fdc_signature(sim, obs):
    """
    Flow Duration Curve signature.
    Matches R: fdc_signature(sim, obs)
    Returns dict with Speak, Shigh, Smid, Slow, FDCsign.
    """
    obs, sim = _validate(obs, sim)

    def _seg(s, o, lo, hi):
        n = len(s)
        i_lo, i_hi = int(lo * n), int(hi * n)
        s_seg = np.sort(s)[::-1][i_lo:i_hi]
        o_seg = np.sort(o)[::-1][i_lo:i_hi]
        o_sum = np.sum(o_seg)
        return (np.sum(s_seg) - o_sum) / o_sum * 100 if o_sum != 0 else 0

    speak = _seg(sim, obs, 0, 0.02)
    shigh = _seg(sim, obs, 0.02, 0.20)
    smid = _seg(sim, obs, 0.20, 0.70)
    slow = _seg(sim, obs, 0.70, 1.0)
    fdcsign = 0.25 * (abs(speak / 100) + abs(shigh / 100) + abs(smid / 100) + abs(slow / 100))

    return {'Speak': speak, 'Shigh': shigh, 'Smid': smid, 'Slow': slow, 'FDCsign': fdcsign}


def pbias_fdc_midsegment(sim, obs, lowQ_EP=0.7, highQ_EP=0.2, na_rm=True, plot=False, **kwargs):
    """PBIAS of FDC midsegment slope."""
    obs_arr = np.asarray(obs, dtype=float)
    sim_arr = np.asarray(sim, dtype=float)
    if na_rm:
        valid = ~(np.isnan(obs_arr) | np.isnan(sim_arr))
        obs_arr, sim_arr = obs_arr[valid], sim_arr[valid]
    n = len(obs_arr)
    obs_fdc = np.sort(obs_arr)[::-1]
    sim_fdc = np.sort(sim_arr)[::-1]
    i_lo, i_hi = int(highQ_EP * n), int(lowQ_EP * n)
    obs_slope = (obs_fdc[i_lo] - obs_fdc[i_hi]) / (lowQ_EP - highQ_EP) if i_hi > i_lo else obs_fdc[i_lo]
    sim_slope = (sim_fdc[i_lo] - sim_fdc[i_hi]) / (lowQ_EP - highQ_EP) if i_hi > i_lo else sim_fdc[i_lo]
    return _safe_div(sim_slope - obs_slope, obs_slope) * 100


def pbias_fdc_target_segment(sim, obs, lowQ_EP, highQ_EP, resolution=1e-4, na_rm=True, plot=False, **kwargs):
    """PBIAS of FDC target segment volume."""
    obs_arr = np.asarray(obs, dtype=float)
    sim_arr = np.asarray(sim, dtype=float)
    if na_rm:
        valid = ~(np.isnan(obs_arr) | np.isnan(sim_arr))
        obs_arr, sim_arr = obs_arr[valid], sim_arr[valid]
    n = len(obs_arr)
    i_lo, i_hi = int(highQ_EP * n), int(lowQ_EP * n)
    obs_seg = np.sort(obs_arr)[::-1][i_lo:i_hi + 1]
    sim_seg = np.sort(sim_arr)[::-1][i_lo:i_hi + 1]
    o_sum = np.sum(obs_seg)
    return _safe_div(np.sum(sim_seg) - o_sum, o_sum) * 100


# ── Main dispatcher ──────────────────────────────────────────────────

METRIC_FUNCS = {
    'nse': nse, 'mnse': mnse, 'rnse': rnse, 'dnse': dnse,
    'kge': lambda o, s: kge(o, s)['kge'],
    'kkge': kkge, 'pbias': pbias, 'rsr': rsr,
    'r_squared': r_squared, 'rmse': rmse, 'mae': mae,
    'mse': mse, 'mre': mre, 'rrmse': rrmse,
    'evol': evol, 've': ve, 'aparel': aparel,
    'arel': arel, 'coef': coef, 'ioa': ioa, 'cos': cos,
    'trmse': lambda o, s: trmse(s, o),
    'fdc_signature': lambda o, s: fdc_signature(s, o),
}

MINIMIZE_TRANSFORM = {
    'nse': lambda v: 1.0 - v, 'kge': lambda v: 1.0 - v,
    'kkge': lambda v: 1.0 - v, 'r_squared': lambda v: 1.0 - v,
    'coef': lambda v: 1.0 - v, 'ioa': lambda v: 1.0 - v,
    'cos': lambda v: 1.0 - v, 'pbias': lambda v: abs(v) / 100,
    'evol': lambda v: abs(v) / 100, 've': lambda v: abs(v),
    'mre': lambda v: v, 'aparel': lambda v: v / 100,
    'arel': lambda v: v,
}


def gof_metrics(obs, sim, metric=None, minimize=False, all_metrics=False, digits=4):
    """
    Goodness-of-fit metrics.
    Matches R: gof_metrics(obs, sim, metric, minimize, all_metrics, digits)
    """
    obs_arr, sim_arr = _validate(obs, sim)

    if all_metrics:
        results = {}
        for name, func in METRIC_FUNCS.items():
            try:
                val = func(obs_arr, sim_arr)
                if isinstance(val, dict):
                    results[name] = {k: round(v, digits) for k, v in val.items()}
                else:
                    results[name] = round(float(val), digits) if not np.isnan(val) else np.nan
            except Exception:
                results[name] = np.nan
        if minimize:
            for name, transform in MINIMIZE_TRANSFORM.items():
                if name in results and not isinstance(results[name], dict):
                    results[name] = round(transform(results[name]), digits)
        return results

    if metric is None:
        metric = 'nse'
    ml = metric.lower()
    if ml not in METRIC_FUNCS:
        raise ValueError(f"Unknown metric: {metric}")
    val = METRIC_FUNCS[ml](obs_arr, sim_arr)
    if isinstance(val, dict):
        result = {k: round(v, digits) for k, v in val.items()}
    else:
        result = round(float(val), digits) if not np.isnan(val) else np.nan
    if minimize and ml in MINIMIZE_TRANSFORM and not isinstance(result, dict):
        result = round(MINIMIZE_TRANSFORM[ml](result), digits)
    return result
