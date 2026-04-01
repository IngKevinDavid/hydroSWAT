"""
Visualization module for SWAT model outputs.

Matches the R hydroSWAT API:
  plot_timeseries(data, x_label, y_label, show_legend)
  plot_fdc(data, exceedance_thresholds, x_label, y_label, epsilon_value, show_legend)
  plot_mean_annual_cycle(data, water_year, water_year_start, x_label, y_label, show_legend)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates


def _prepare_data(data):
    """Convert various data formats to DataFrame with date/value/source columns."""
    if isinstance(data, pd.DataFrame):
        df = data.copy()
        if 'date' not in df.columns and 'Date' in df.columns:
            df = df.rename(columns={'Date': 'date'})
        if 'value' not in df.columns and 'Value' in df.columns:
            df = df.rename(columns={'Value': 'value'})
        if 'source' not in df.columns and 'Source' in df.columns:
            df = df.rename(columns={'Source': 'source'})
        if 'date' in df.columns:
            df['date'] = pd.to_datetime(df['date'])
        return df
    return data


def plot_timeseries(data, x_label="Time", y_label="Q [m3/s]", show_legend=True):
    """
    Plot time series of observed and simulated data.

    Matches R: plot_timeseries(data, x_label, y_label, show_legend)

    Parameters
    ----------
    data : DataFrame
        Must have columns: date, value, source (obs/sim).
    x_label : str
        X-axis label. Default: "Time".
    y_label : str
        Y-axis label. Default: "Q [m3/s]".
    show_legend : bool
        Show legend. Default: True.

    Returns
    -------
    Figure
        Matplotlib figure object.
    """
    df = _prepare_data(data)
    if not isinstance(df, pd.DataFrame):
        raise TypeError("data must be a DataFrame with date, value, source columns")

    fig, ax = plt.subplots(figsize=(10, 5))

    sources = df['source'].unique() if 'source' in df.columns else ['observed', 'simulated']
    colors = {'observed': '#1f77b4', 'simulated': '#d62728', 'obs': '#1f77b4', 'sim': '#d62728'}

    for src in sources:
        subset = df[df['source'] == src] if 'source' in df.columns else df
        color = colors.get(src, None)
        if 'source' not in df.columns:
            ax.plot(subset['date'], subset['value'], label=src, color=color, linewidth=1.2)
        else:
            ax.plot(subset['date'], subset['value'], label=src, color=color, linewidth=1.2)

    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    if show_legend:
        ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)
    fig.autofmt_xdate()
    plt.tight_layout()

    return fig


def plot_fdc(data, exceedance_thresholds=None,
             x_label="% of time flow is equaled or exceeded",
             y_label="Q [m3/s]", epsilon_value=0.01, show_legend=True):
    """
    Plot flow duration curve.

    Matches R: plot_fdc(data, exceedance_thresholds, x_label, y_label, epsilon_value, show_legend)

    Parameters
    ----------
    data : DataFrame
        Must have columns: source, date, value, period.
    exceedance_thresholds : list, optional
        Vertical threshold lines (e.g., [20, 70]).
    x_label : str
        X-axis label.
    y_label : str
        Y-axis label.
    epsilon_value : float
        Small value for log transform. Default: 0.01.
    show_legend : bool
        Show legend. Default: True.

    Returns
    -------
    Figure
        Matplotlib figure object.
    """
    df = _prepare_data(data)
    if not isinstance(df, pd.DataFrame):
        raise TypeError("data must be a DataFrame")

    fig, ax = plt.subplots(figsize=(10, 6))

    sources = df['source'].unique() if 'source' in df.columns else ['observed', 'simulated']
    periods = df['period'].unique() if 'period' in df.columns else [None]
    colors = {'observed': '#1f77b4', 'simulated': '#d62728', 'obs': '#1f77b4', 'sim': '#d62728'}

    for period in periods:
        for src in sources:
            subset = df[df['source'] == src]
            if period is not None and 'period' in df.columns:
                subset = subset[subset['period'] == period]

            values = subset['value'].values
            values = values[~np.isnan(values)]
            if len(values) == 0:
                continue

            sorted_vals = np.sort(values)[::-1]
            n = len(sorted_vals)
            ep = np.arange(1, n + 1) / (n + 1) * 100

            label = src if period is None else f"{src} ({period})"
            color = colors.get(src, None)
            ax.plot(ep, sorted_vals + epsilon_value, label=label, color=color, linewidth=1.2)

    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.set_yscale('log')
    if show_legend:
        ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)

    if exceedance_thresholds:
        for thr in exceedance_thresholds:
            ax.axvline(x=thr, color='gray', linestyle=':', alpha=0.5)

    plt.tight_layout()
    return fig


def plot_mean_annual_cycle(data, water_year=False, water_year_start=None,
                           x_label="Month", y_label="Q [m3/s]", show_legend=True):
    """
    Plot mean annual cycle.

    Matches R: plot_mean_annual_cycle(data, water_year, water_year_start, x_label, y_label, show_legend)

    Parameters
    ----------
    data : DataFrame
        Must have columns: source, period, month, value.
    water_year : bool
        Use water year ordering. Default: False.
    water_year_start : int, optional
        Month when water year starts.
    x_label : str
        X-axis label.
    y_label : str
        Y-axis label.
    show_legend : bool
        Show legend. Default: True.

    Returns
    -------
    Figure
        Matplotlib figure object.
    """
    df = _prepare_data(data)
    if not isinstance(df, pd.DataFrame):
        raise TypeError("data must be a DataFrame")

    months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
              'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']

    if water_year and water_year_start is not None:
        month_order = list(range(water_year_start, 13)) + list(range(1, water_year_start))
        month_labels = [months[m - 1] for m in month_order]
    else:
        month_order = list(range(1, 13))
        month_labels = months

    fig, ax = plt.subplots(figsize=(10, 6))

    sources = df['source'].unique() if 'source' in df.columns else ['observed', 'simulated']
    periods = df['period'].unique() if 'period' in df.columns else [None]
    colors = {'observed': '#1f77b4', 'simulated': '#d62728', 'obs': '#1f77b4', 'sim': '#d62728'}

    for period in periods:
        for src in sources:
            subset = df[df['source'] == src]
            if period is not None and 'period' in df.columns:
                subset = subset[subset['period'] == period]

            if 'month' in subset.columns:
                monthly = subset.groupby('month')['value'].mean()
                x_vals = [month_order.index(m) if m in month_order else -1 for m in monthly.index]
                y_vals = [monthly.get(m, np.nan) for m in month_order]
            else:
                x_vals = list(range(12))
                y_vals = subset['value'].values[:12]

            label = src if period is None else f"{src} ({period})"
            color = colors.get(src, None)
            ax.plot(x_vals, y_vals, label=label, color=color, linewidth=1.5, marker='o', markersize=4)

    ax.set_xticks(range(12))
    ax.set_xticklabels(month_labels)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    if show_legend:
        ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    return fig
