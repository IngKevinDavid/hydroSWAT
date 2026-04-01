"""
Visualization module for SWAT model outputs.

Implements time series plots, flow duration curves, and mean annual
cycle visualizations for model evaluation.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns

from hydroswat.metrics import flow_duration_curve


def plot_timeseries(simulated, observed, dates=None, title=None,
                    xlabel='Date', ylabel='Streamflow',
                    sim_label='Simulated', obs_label='Observed',
                    figsize=(12, 5), style='default',
                    save_path=None):
    """
    Plot time series of simulated and observed data.

    Parameters
    ----------
    simulated : array-like
        Simulated values.
    observed : array-like
        Observed values.
    dates : array-like, optional
        Date values for x-axis. If None, uses integer indices.
    title : str, optional
        Plot title.
    xlabel : str
        X-axis label.
    ylabel : str
        Y-axis label.
    sim_label : str
        Label for simulated data line.
    obs_label : str
        Label for observed data points.
    figsize : tuple
        Figure size (width, height).
    style : str
        Matplotlib style name.
    save_path : str or Path, optional
        Path to save the figure.

    Returns
    -------
    Figure
        Matplotlib figure object.
    """
    plt.style.use(style)

    sim = np.asarray(simulated, dtype=float)
    obs = np.asarray(observed, dtype=float)

    if dates is not None:
        dates = pd.to_datetime(dates)
        x = dates
    else:
        x = np.arange(len(sim))

    fig, ax = plt.subplots(figsize=figsize)

    ax.plot(x, sim, label=sim_label, color='blue', linewidth=1.5, alpha=0.8)
    ax.scatter(x, obs, label=obs_label, color='red', s=10, alpha=0.6, zorder=3)

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)

    if title:
        ax.set_title(title)

    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)

    if dates is not None:
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        fig.autofmt_xdate()

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')

    return fig


def plot_fdc(simulated, observed, title=None,
             sim_label='Simulated', obs_label='Observed',
             figsize=(10, 6), style='default',
             log_y=True, save_path=None):
    """
    Plot flow duration curve (FDC) by evaluation periods.

    Parameters
    ----------
    simulated : array-like
        Simulated streamflow values.
    observed : array-like
        Observed streamflow values.
    title : str, optional
        Plot title.
    sim_label : str
        Label for simulated FDC.
    obs_label : str
        Label for observed FDC.
    figsize : tuple
        Figure size (width, height).
    style : str
        Matplotlib style name.
    log_y : bool
        Whether to use logarithmic y-axis.
    save_path : str or Path, optional
        Path to save the figure.

    Returns
    -------
    Figure
        Matplotlib figure object.
    """
    plt.style.use(style)

    sim = np.asarray(simulated, dtype=float)
    obs = np.asarray(observed, dtype=float)

    exc_sim, fdc_sim = flow_duration_curve(sim)
    exc_obs, fdc_obs = flow_duration_curve(obs)

    fig, ax = plt.subplots(figsize=figsize)

    ax.plot(exc_sim, fdc_sim, label=sim_label, color='blue', linewidth=1.5)
    ax.plot(exc_obs, fdc_obs, label=obs_label, color='red', linewidth=1.5, linestyle='--')

    ax.set_xlabel('Exceedance Probability (%)')
    ax.set_ylabel('Streamflow')

    if title:
        ax.set_title(title)

    if log_y:
        ax.set_yscale('log')

    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)

    ax.axvline(x=20, color='gray', linestyle=':', alpha=0.5, linewidth=0.8)
    ax.axvline(x=70, color='gray', linestyle=':', alpha=0.5, linewidth=0.8)

    ax.text(10, ax.get_ylim()[1] * 0.9, 'High flows', ha='center', fontsize=9, color='gray')
    ax.text(45, ax.get_ylim()[1] * 0.9, 'Mid flows', ha='center', fontsize=9, color='gray')
    ax.text(85, ax.get_ylim()[1] * 0.9, 'Low flows', ha='center', fontsize=9, color='gray')

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')

    return fig


def plot_mean_annual_cycle(simulated, observed, dates=None, title=None,
                           sim_label='Simulated', obs_label='Observed',
                           figsize=(10, 6), style='default',
                           error_bars=True, save_path=None):
    """
    Plot mean annual cycle by evaluation periods.

    Parameters
    ----------
    simulated : array-like or DataFrame
        Simulated streamflow values. If DataFrame with 'date' column,
        extracts monthly means automatically.
    observed : array-like or DataFrame
        Observed streamflow values.
    dates : array-like, optional
        Date values. If None and inputs are DataFrames with 'date' column,
        uses those dates.
    title : str, optional
        Plot title.
    sim_label : str
        Label for simulated data.
    obs_label : str
        Label for observed data.
    figsize : tuple
        Figure size (width, height).
    style : str
        Matplotlib style name.
    error_bars : bool
        Whether to show error bars (std).
    save_path : str or Path, optional
        Path to save the figure.

    Returns
    -------
    Figure
        Matplotlib figure object.
    """
    plt.style.use(style)

    months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
              'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
    x = np.arange(1, 13)

    def compute_monthly_stats(values, date_index):
        df = pd.DataFrame({'date': pd.to_datetime(date_index), 'value': values})
        df['month'] = df['date'].dt.month
        monthly = df.groupby('month')['value'].agg(['mean', 'std', 'count'])
        return monthly.reindex(range(1, 13))

    if isinstance(simulated, pd.DataFrame) and 'date' in simulated.columns:
        date_col = 'date'
        flow_col = 'flow' if 'flow' in simulated.columns else simulated.select_dtypes(include=[np.number]).columns[0]
        sim_stats = compute_monthly_stats(simulated[flow_col].values, simulated[date_col].values)
    elif dates is not None:
        sim_stats = compute_monthly_stats(simulated, dates)
    else:
        sim_stats = pd.DataFrame({'mean': simulated, 'std': 0, 'count': 1}, index=x)

    if isinstance(observed, pd.DataFrame) and 'date' in observed.columns:
        date_col = 'date'
        flow_col = 'flow' if 'flow' in observed.columns else observed.select_dtypes(include=[np.number]).columns[0]
        obs_stats = compute_monthly_stats(observed[flow_col].values, observed[date_col].values)
    elif dates is not None:
        obs_stats = compute_monthly_stats(observed, dates)
    else:
        obs_stats = pd.DataFrame({'mean': observed, 'std': 0, 'count': 1}, index=x)

    fig, ax = plt.subplots(figsize=figsize)

    width = 0.35
    ax.bar(x - width / 2, sim_stats['mean'], width, label=sim_label,
           color='steelblue', alpha=0.8, edgecolor='white')
    ax.bar(x + width / 2, obs_stats['mean'], width, label=obs_label,
           color='coral', alpha=0.8, edgecolor='white')

    if error_bars:
        ax.errorbar(x - width / 2, sim_stats['mean'], yerr=sim_stats['std'],
                    fmt='none', color='steelblue', capsize=3, alpha=0.6)
        ax.errorbar(x + width / 2, obs_stats['mean'], yerr=obs_stats['std'],
                    fmt='none', color='coral', capsize=3, alpha=0.6)

    ax.set_xticks(x)
    ax.set_xticklabels(months)
    ax.set_xlabel('Month')
    ax.set_ylabel('Mean Streamflow')

    if title:
        ax.set_title(title)

    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')

    return fig
