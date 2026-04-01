"""
I/O module for reading and writing SWAT model files.

Matches the R hydroSWAT API:
  read_pcp(pcp)
  read_tmp(tmp)
  pcp2swat(x, pcp, output_dir)
  tmp2swat(tmax, tmin, tmp, output_dir)
  pcp2swat_editor(grid, subs1, start_date, ...)
  tmp2swat_editor(grid_tmax, grid_tmin, subs1, start_date, ...)
  output_rch(file, variable, target_id, time_step, output_start_date)
  output_hru(file, variable, target_id, time_step, output_start_date)
  output_sub(file, variable, target_id, time_step, output_start_date)
  get_swat_vars(type)
  summarize_swat_output(swat_output, water_year, water_year_start)
"""

import re
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime


def read_pcp(pcp):
    """
    Read precipitation data from SWAT .pcp file.

    Matches R: read_pcp(pcp)

    Parameters
    ----------
    pcp : str or Path
        Path to the .pcp file.

    Returns
    -------
    dict
        Dictionary with keys:
        - 'metadata': dict with nbyr, tstep, lat, lon, elev
        - 'data': DataFrame with columns year, jday, pcp, date
        - 'header': header line text
    """
    pcp = Path(pcp)
    with open(pcp, 'r') as f:
        lines = f.readlines()

    header = lines[0].strip()
    meta_parts = lines[2].strip().split()
    metadata = {
        'nbyr': int(meta_parts[0]),
        'tstep': int(meta_parts[1]),
        'lat': float(meta_parts[2]),
        'lon': float(meta_parts[3]),
        'elev': float(meta_parts[4]),
    }

    data_lines = lines[3:]
    records = []
    for line in data_lines:
        parts = line.strip().split()
        if len(parts) >= 3:
            records.append({
                'year': int(parts[0]),
                'jday': int(parts[1]),
                'pcp': float(parts[2]),
            })

    df = pd.DataFrame(records)
    if len(df) > 0:
        df['date'] = pd.to_datetime(
            df['year'].astype(str) + df['jday'].astype(str).str.zfill(3),
            format='%Y%j'
        )

    return {'metadata': metadata, 'data': df, 'header': header}


def read_tmp(tmp):
    """
    Read temperature data from SWAT .tmp file.

    Matches R: read_tmp(tmp)

    Parameters
    ----------
    tmp : str or Path
        Path to the .tmp file.

    Returns
    -------
    dict
        Dictionary with keys:
        - 'metadata': dict with nbyr, tstep, lat, lon, elev
        - 'data': DataFrame with columns year, jday, tmpmax, tmpmin, date
        - 'header': header line text
    """
    tmp = Path(tmp)
    with open(tmp, 'r') as f:
        lines = f.readlines()

    header = lines[0].strip()
    meta_parts = lines[2].strip().split()
    metadata = {
        'nbyr': int(meta_parts[0]),
        'tstep': int(meta_parts[1]),
        'lat': float(meta_parts[2]),
        'lon': float(meta_parts[3]),
        'elev': float(meta_parts[4]),
    }

    data_lines = lines[3:]
    records = []
    for line in data_lines:
        parts = line.strip().split()
        if len(parts) >= 4:
            records.append({
                'year': int(parts[0]),
                'jday': int(parts[1]),
                'tmpmax': float(parts[2]),
                'tmpmin': float(parts[3]),
            })

    df = pd.DataFrame(records)
    if len(df) > 0:
        df['date'] = pd.to_datetime(
            df['year'].astype(str) + df['jday'].astype(str).str.zfill(3),
            format='%Y%j'
        )

    return {'metadata': metadata, 'data': df, 'header': header}


def pcp2swat(x, pcp, output_dir=None):
    """
    Generate precipitation input files for SWAT.

    Matches R: pcp2swat(x, pcp, output_dir = getwd())

    Parameters
    ----------
    x : DataFrame
        Station metadata with columns: station_id, lat, lon, elev.
    pcp : DataFrame
        Precipitation data with columns: station_id, date (or year+jday), pcp.
    output_dir : str or Path, optional
        Directory to write .pcp files. Default: current working directory.

    Returns
    -------
    list
        Paths to generated .pcp files.
    """
    if output_dir is None:
        output_dir = Path.cwd()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if 'date' in pcp.columns:
        pcp = pcp.copy()
        pcp['year'] = pd.to_datetime(pcp['date']).dt.year
        pcp['jday'] = pd.to_datetime(pcp['date']).dt.dayofyear

    station_ids = pcp['station_id'].unique() if 'station_id' in pcp.columns else x['station_id'].unique()
    generated = []

    for station_id in station_ids:
        stn_pcp = pcp[pcp['station_id'] == station_id] if 'station_id' in pcp.columns else pcp
        stn_meta = x[x['station_id'] == station_id].iloc[0] if 'station_id' in x.columns else x.iloc[0]

        nbyr = stn_pcp['year'].nunique() if 'year' in stn_pcp.columns else 1
        tstep = 1

        filepath = output_dir / f"{station_id}.pcp"
        with open(filepath, 'w') as f:
            f.write("Precipitation data\n")
            f.write("nbyr tstep   lat      lon     elev\n")
            lat = stn_meta.get('lat', 0.0)
            lon = stn_meta.get('lon', 0.0)
            elev = stn_meta.get('elev', 0.0)
            f.write(f"{nbyr:4d} {tstep:4d} {float(lat):8.3f} {float(lon):8.3f} {float(elev):8.1f}\n")
            for _, row in stn_pcp.iterrows():
                pcp_val = row['pcp'] if 'pcp' in row and pd.notna(row['pcp']) else -99.0
                yr = int(row['year']) if 'year' in row else 2000
                jd = int(row['jday']) if 'jday' in row else 1
                f.write(f"{yr:6d} {jd:4d} {pcp_val:8.1f}\n")
        generated.append(filepath)

    return generated


def tmp2swat(tmax=None, tmin=None, tmp=None, output_dir=None):
    """
    Generate temperature input files for SWAT.

    Matches R: tmp2swat(tmax, tmin, tmp, output_dir = getwd())

    Parameters
    ----------
    tmax : DataFrame, optional
        Maximum temperature data.
    tmin : DataFrame, optional
        Minimum temperature data.
    tmp : DataFrame, optional
        Combined temperature data with tmpmax and tmpmin columns.
    output_dir : str or Path, optional
        Directory to write .tmp files. Default: current working directory.

    Returns
    -------
    list
        Paths to generated .tmp files.
    """
    if output_dir is None:
        output_dir = Path.cwd()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if tmp is not None:
        df = tmp.copy()
    elif tmax is not None and tmin is not None:
        df = tmax.merge(tmin, on=['station_id', 'date'], suffixes=('_tmax', '_tmin'))
    else:
        raise ValueError("Provide either 'tmp' or both 'tmax' and 'tmin'.")

    if 'date' in df.columns:
        df['year'] = pd.to_datetime(df['date']).dt.year
        df['jday'] = pd.to_datetime(df['date']).dt.dayofyear

    station_ids = df['station_id'].unique() if 'station_id' in df.columns else [None]
    generated = []

    for station_id in station_ids:
        stn_tmp = df[df['station_id'] == station_id] if 'station_id' in df.columns else df

        nbyr = stn_tmp['year'].nunique() if 'year' in stn_tmp.columns else 1
        tstep = 1

        fname = f"{station_id}.tmp" if station_id else "temperature.tmp"
        filepath = output_dir / fname

        tmax_col = 'tmpmax' if 'tmpmax' in stn_tmp.columns else 'tmax'
        tmin_col = 'tmpmin' if 'tmpmin' in stn_tmp.columns else 'tmin'

        with open(filepath, 'w') as f:
            f.write("Temperature data\n")
            f.write("nbyr tstep   lat      lon     elev\n")
            lat = stn_tmp.get('lat', 0.0).iloc[0] if 'lat' in stn_tmp.columns else 0.0
            lon = stn_tmp.get('lon', 0.0).iloc[0] if 'lon' in stn_tmp.columns else 0.0
            elev = stn_tmp.get('elev', 0.0).iloc[0] if 'elev' in stn_tmp.columns else 0.0
            f.write(f"{nbyr:4d} {tstep:4d} {float(lat):8.3f} {float(lon):8.3f} {float(elev):8.1f}\n")
            for _, row in stn_tmp.iterrows():
                tmax_val = row[tmax_col] if tmax_col in row and pd.notna(row[tmax_col]) else -99.0
                tmin_val = row[tmin_col] if tmin_col in row and pd.notna(row[tmin_col]) else -99.0
                yr = int(row['year']) if 'year' in row else 2000
                jd = int(row['jday']) if 'jday' in row else 1
                f.write(f"{yr:6d} {jd:4d} {tmax_val:8.1f} {tmin_val:8.1f}\n")
        generated.append(filepath)

    return generated


def pcp2swat_editor(grid, subs1, start_date, time_step="day", unit="mm",
                    cores=1, grid_file=None, output_dir=None):
    """
    Generate precipitation input files for SWAT editor from gridded data.

    Matches R: pcp2swat_editor(grid, subs1, start_date, time_step, unit, cores, grid_file, output_dir)

    Parameters
    ----------
    grid : DataFrame or array
        Gridded precipitation data (time x space).
    subs1 : DataFrame
        Subbasin centroid coordinates or mapping.
    start_date : str or datetime
        Start date of the time series.
    time_step : str
        Time step: "day" or "month". Default: "day".
    unit : str
        Unit of precipitation. Default: "mm".
    cores : int
        Number of cores for parallel processing. Default: 1.
    grid_file : str or Path, optional
        Path to grid file (e.g., NetCDF, GeoTIFF).
    output_dir : str or Path, optional
        Output directory. Default: current working directory.

    Returns
    -------
    list
        Paths to generated .pcp files.
    """
    if output_dir is None:
        output_dir = Path.cwd()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    start_date = pd.to_datetime(start_date)

    if grid_file is not None:
        grid_file = Path(grid_file)
        if grid_file.suffix in ('.nc', '.nc4'):
            import xarray as xr
            ds = xr.open_dataset(grid_file)
            var_name = [v for v in ds.data_vars if 'precip' in v.lower() or 'pcp' in v.lower()]
            var_name = var_name[0] if var_name else list(ds.data_vars)[0]
            grid_data = ds[var_name].values
            lats = ds['lat'].values if 'lat' in ds.coords else ds['latitude'].values
            lons = ds['lon'].values if 'lon' in ds.coords else ds['longitude'].values
        elif grid_file.suffix in ('.tif', '.tiff'):
            import rasterio
            with rasterio.open(grid_file) as src:
                grid_data = src.read(1)
        else:
            raise ValueError(f"Unsupported grid file format: {grid_file.suffix}")

    if isinstance(grid, pd.DataFrame):
        dates = pd.date_range(start=start_date, periods=len(grid), freq='D' if time_step == 'day' else 'MS')
        grid = grid.copy()
        grid['date'] = dates

    generated = []
    for _, sub in subs1.iterrows():
        sid = sub.get('subbasin_id', sub.name)
        lat = sub.get('lat', 0.0)
        lon = sub.get('lon', 0.0)
        elev = sub.get('elev', 0.0)

        if isinstance(grid, pd.DataFrame):
            vals = grid.iloc[:, 0].values if grid.shape[1] > 0 else np.zeros(len(grid))
        else:
            vals = np.asarray(grid).flatten() if grid is not None else np.zeros(365)

        filepath = output_dir / f"{sid}.pcp"
        nbyr = len(vals) // 365 if len(vals) > 365 else 1

        with open(filepath, 'w') as f:
            f.write("Precipitation from gridded data\n")
            f.write("nbyr tstep   lat      lon     elev\n")
            f.write(f"{nbyr:4d} {1:4d} {float(lat):8.3f} {float(lon):8.3f} {float(elev):8.1f}\n")
            for i, v in enumerate(vals):
                d = start_date + pd.Timedelta(days=i)
                f.write(f"{d.year:6d} {d.dayofyear:4d} {float(v):8.1f}\n")
        generated.append(filepath)

    return generated


def tmp2swat_editor(grid_tmax, grid_tmin, subs1, start_date, time_step="day",
                    unit="C", cores=1, grid_tmax_file=None, grid_tmin_file=None,
                    output_dir=None):
    """
    Generate temperature input files for SWAT editor from gridded data.

    Matches R: tmp2swat_editor(grid_tmax, grid_tmin, subs1, start_date, ...)

    Parameters
    ----------
    grid_tmax : DataFrame or array
        Gridded maximum temperature data.
    grid_tmin : DataFrame or array
        Gridded minimum temperature data.
    subs1 : DataFrame
        Subbasin centroid coordinates or mapping.
    start_date : str or datetime
        Start date of the time series.
    time_step : str
        Time step: "day" or "month". Default: "day".
    unit : str
        Unit of temperature. Default: "C".
    cores : int
        Number of cores for parallel processing. Default: 1.
    grid_tmax_file : str or Path, optional
        Path to max temperature grid file.
    grid_tmin_file : str or Path, optional
        Path to min temperature grid file.
    output_dir : str or Path, optional
        Output directory. Default: current working directory.

    Returns
    -------
    list
        Paths to generated .tmp files.
    """
    if output_dir is None:
        output_dir = Path.cwd()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    start_date = pd.to_datetime(start_date)

    if isinstance(grid_tmax, pd.DataFrame):
        tmax_vals = grid_tmax.iloc[:, 0].values if grid_tmax.shape[1] > 0 else np.zeros(len(grid_tmax))
        tmin_vals = grid_tmin.iloc[:, 0].values if grid_tmin.shape[1] > 0 else np.zeros(len(grid_tmin))
    else:
        tmax_vals = np.asarray(grid_tmax).flatten() if grid_tmax is not None else np.zeros(365)
        tmin_vals = np.asarray(grid_tmin).flatten() if grid_tmin is not None else np.zeros(365)

    generated = []
    for _, sub in subs1.iterrows():
        sid = sub.get('subbasin_id', sub.name)
        lat = sub.get('lat', 0.0)
        lon = sub.get('lon', 0.0)
        elev = sub.get('elev', 0.0)

        filepath = output_dir / f"{sid}.tmp"
        nbyr = len(tmax_vals) // 365 if len(tmax_vals) > 365 else 1

        with open(filepath, 'w') as f:
            f.write("Temperature from gridded data\n")
            f.write("nbyr tstep   lat      lon     elev\n")
            f.write(f"{nbyr:4d} {1:4d} {float(lat):8.3f} {float(lon):8.3f} {float(elev):8.1f}\n")
            for i in range(len(tmax_vals)):
                d = start_date + pd.Timedelta(days=i)
                f.write(f"{d.year:6d} {d.dayofyear:4d} {float(tmax_vals[i]):8.1f} {float(tmin_vals[i]):8.1f}\n")
        generated.append(filepath)

    return generated


def _parse_fixed_width_output(filepath, col_widths, col_names, skip_rows=9):
    """Parse a SWAT fixed-width output file (.rch, .hru, .sub)."""
    filepath = Path(filepath)
    records = []

    with open(filepath, 'r') as f:
        lines = f.readlines()

    for line in lines[skip_rows:]:
        if len(line.strip()) == 0:
            continue
        values = []
        pos = 0
        valid = True
        for width in col_widths:
            field = line[pos:pos + width].strip()
            pos += width
            if field == '' or field == '-':
                values.append(np.nan)
            else:
                try:
                    values.append(float(field))
                except ValueError:
                    values.append(np.nan)
                    valid = False
        if valid and len(values) == len(col_names):
            records.append(values)

    return pd.DataFrame(records, columns=col_names)


def _add_date_column(df, output_start_date, time_step="daily"):
    """Add a date column to SWAT output DataFrame based on MON and start date."""
    if output_start_date is None:
        return df

    start = pd.to_datetime(output_start_date)
    dates = []
    for _, row in df.iterrows():
        mon = row.get('MON', 1)
        if mon <= 12:
            if time_step == "daily":
                dates.append(start + pd.DateOffset(months=int(mon) - 1))
            else:
                dates.append(start + pd.DateOffset(months=int(mon) - 1))
        else:
            dates.append(start + pd.DateOffset(years=int(mon) - 12))
    df = df.copy()
    df['date'] = dates
    return df


def output_rch(file="output.rch", variable=None, target_id=None,
               time_step="daily", output_start_date=None):
    """
    Read SWAT reach output file (.rch).

    Matches R: output_rch(file, variable, target_id, time_step, output_start_date)

    Parameters
    ----------
    file : str or Path
        Path to the .rch file. Default: "output.rch".
    variable : str or list of str, optional
        Variable names to extract. If None, returns all variables.
    target_id : int or list of int, optional
        Reach ID(s) to filter. If None, returns all reaches.
    time_step : str
        Time step: "daily", "monthly", or "annual". Default: "daily".
    output_start_date : str or datetime, optional
        Start date for the output time series.

    Returns
    -------
    DataFrame
        Reach output data.
    """
    col_widths = [4, 9, 6] + [12] * 43
    col_names = [
        'RCH', 'GIS', 'MON', 'DrAREAkm2', 'FLOW_INcms', 'FLOW_OUTcms',
        'EVAPcms', 'TLOSScms', 'SED_INtons', 'SED_OUTtons', 'SEDCONC',
        'ORGN_INkg', 'ORGN_OUTkg', 'ORGP_INkg', 'ORGP_OUTkg',
        'NO3_INkg', 'NO3_OUTkg', 'NH4_INkg', 'NH4_OUTkg',
        'NO2_INkg', 'NO2_OUTkg', 'MINP_INkg', 'MINP_OUTkg',
        'Algae_INkg', 'Algae_OUTkg', 'CBOD_INkg', 'CBOD_OUTkg',
        'DISOX_INkg', 'DISOX_OUTkg',
        'SOLPST_INmg', 'SOLPST_OUTmg', 'SORPST_INmg', 'SORPST_OUTmg',
        'REACTPSTmg', 'VOLPSTmg', 'SETTLPSTmg', 'RESUSP_PSTmg',
        'DIFFUSEPSTmg', 'REACBEDPSTmg', 'BURYPSTmg', 'BED_PSTmg',
        'BACTP_OUTct', 'BACTLP_OUTct',
        'CMETAL1kg', 'CMETAL2kg', 'CMETAL3kg',
    ]

    df = _parse_fixed_width_output(file, col_widths, col_names)

    if time_step == "monthly":
        df = df[df['MON'] <= 12]
    elif time_step == "annual":
        df = df[df['MON'] > 12]

    if target_id is not None:
        if isinstance(target_id, (list, tuple)):
            df = df[df['RCH'].isin(target_id)]
        else:
            df = df[df['RCH'] == target_id]

    if variable is not None:
        if isinstance(variable, str):
            variable = [variable]
        keep_cols = ['RCH', 'GIS', 'MON'] + [v for v in variable if v in df.columns]
        df = df[[c for c in keep_cols if c in df.columns]]

    if output_start_date is not None:
        df = _add_date_column(df, output_start_date, time_step)

    return df


def output_hru(file="output.hru", variable=None, target_id=None,
               time_step="daily", output_start_date=None):
    """
    Read SWAT HRU output file (.hru).

    Matches R: output_hru(file, variable, target_id, time_step, output_start_date)

    Parameters
    ----------
    file : str or Path
        Path to the .hru file. Default: "output.hru".
    variable : str or list of str, optional
        Variable names to extract. If None, returns all variables.
    target_id : int or list of int, optional
        HRU ID(s) to filter. If None, returns all HRUs.
    time_step : str
        Time step: "daily", "monthly", or "annual". Default: "daily".
    output_start_date : str or datetime, optional
        Start date for the output time series.

    Returns
    -------
    DataFrame
        HRU output data.
    """
    col_widths = [4, 9, 6, 6, 6, 6] + [10] * 77
    col_names = [
        'LULC', 'HRU', 'GIS', 'SUB', 'MGT', 'MON',
        'AREAha', 'PRECIPmm', 'SNOWFALLmm', 'SNOMELTmm', 'IRRmm',
        'PETmm', 'ETmm', 'SW_INITmm', 'SW_ENDmm', 'PERCmm',
        'GW_RCHGmm', 'DA_RCHGmm', 'REVAPmm', 'SA_IRRmm',
        'DA_IRRmm', 'SA_STmm', 'DA_STmm', 'SURQ_GENmm',
        'SURQ_CNTmm', 'TLOSSmm', 'LATQmm', 'GW_Qmm',
        'WYLDmm', 'DAILYCN', 'TMP_AVdegC', 'TMP_MXdegC', 'TMP_MNdegC',
        'SOLARrad', 'SYLDt_ha', 'USLEt', 'N_APPkg', 'P_APPkg',
        'BIOMt_ha', 'LAI', 'YLDt_ha', 'SNO_HRUmm',
    ]

    df = _parse_fixed_width_output(file, col_widths, col_names)

    if time_step == "monthly":
        df = df[df['MON'] <= 12]
    elif time_step == "annual":
        df = df[df['MON'] > 12]

    if target_id is not None:
        if isinstance(target_id, (list, tuple)):
            df = df[df['HRU'].isin(target_id)]
        else:
            df = df[df['HRU'] == target_id]

    if variable is not None:
        if isinstance(variable, str):
            variable = [variable]
        keep_cols = ['HRU', 'SUB', 'MON'] + [v for v in variable if v in df.columns]
        df = df[[c for c in keep_cols if c in df.columns]]

    if output_start_date is not None:
        df = _add_date_column(df, output_start_date, time_step)

    return df


def output_sub(file="output.sub", variable=None, target_id=None,
               time_step="daily", output_start_date=None):
    """
    Read SWAT subbasin output file (.sub).

    Matches R: output_sub(file, variable, target_id, time_step, output_start_date)

    Parameters
    ----------
    file : str or Path
        Path to the .sub file. Default: "output.sub".
    variable : str or list of str, optional
        Variable names to extract. If None, returns all variables.
    target_id : int or list of int, optional
        Subbasin ID(s) to filter. If None, returns all subbasins.
    time_step : str
        Time step: "daily", "monthly", or "annual". Default: "daily".
    output_start_date : str or datetime, optional
        Start date for the output time series.

    Returns
    -------
    DataFrame
        Subbasin output data.
    """
    col_widths = [4, 9, 6] + [12] * 30
    col_names = [
        'SUB', 'GIS', 'MON', 'PRECIPmm', 'SNOWFALLmm', 'SNOWMELTmm',
        'PETmm', 'ETmm', 'SURQmm', 'WYLDmm', 'LATQmm', 'GW_Qmm',
        'SYLDt_ha', 'ORGNkg_ha', 'ORGPkg_ha', 'NO3kg_ha',
        'MINPkg_ha', 'FLOW_OUTcms', 'SED_OUTtons', 'FLOW_INcms',
        'SED_INtons', 'EVAPmm', 'TLOSSmm',
    ]

    df = _parse_fixed_width_output(file, col_widths, col_names)

    if time_step == "monthly":
        df = df[df['MON'] <= 12]
    elif time_step == "annual":
        df = df[df['MON'] > 12]

    if target_id is not None:
        if isinstance(target_id, (list, tuple)):
            df = df[df['SUB'].isin(target_id)]
        else:
            df = df[df['SUB'] == target_id]

    if variable is not None:
        if isinstance(variable, str):
            variable = [variable]
        keep_cols = ['SUB', 'GIS', 'MON'] + [v for v in variable if v in df.columns]
        df = df[[c for c in keep_cols if c in df.columns]]

    if output_start_date is not None:
        df = _add_date_column(df, output_start_date, time_step)

    return df


def get_swat_vars(type="all"):
    """
    Retrieve available output variables from SWAT output files.

    Matches R: get_swat_vars(type = c("all", "rch", "sub", "hru"))

    Parameters
    ----------
    type : str
        Type of output variables: "all", "rch", "sub", or "hru".
        Default: "all".

    Returns
    -------
    dict or list
        Dictionary of variable names by type, or list if a specific type is requested.
    """
    var_map = {
        'rch': ['RCH', 'GIS', 'MON', 'DrAREAkm2', 'FLOW_INcms', 'FLOW_OUTcms',
                 'EVAPcms', 'TLOSScms', 'SED_INtons', 'SED_OUTtons', 'SEDCONC',
                 'ORGN_INkg', 'ORGN_OUTkg', 'ORGP_INkg', 'ORGP_OUTkg',
                 'NO3_INkg', 'NO3_OUTkg', 'NH4_INkg', 'NH4_OUTkg',
                 'NO2_INkg', 'NO2_OUTkg', 'MINP_INkg', 'MINP_OUTkg',
                 'Algae_INkg', 'Algae_OUTkg', 'CBOD_INkg', 'CBOD_OUTkg',
                 'DISOX_INkg', 'DISOX_OUTkg'],
        'hru': ['LULC', 'HRU', 'GIS', 'SUB', 'MGT', 'MON', 'AREAha',
                 'PRECIPmm', 'SNOWFALLmm', 'SNOMELTmm', 'IRRmm',
                 'PETmm', 'ETmm', 'SW_INITmm', 'SW_ENDmm', 'PERCmm',
                 'GW_RCHGmm', 'DA_RCHGmm', 'REVAPmm', 'SURQ_GENmm',
                 'SURQ_CNTmm', 'TLOSSmm', 'LATQmm', 'GW_Qmm',
                 'WYLDmm', 'DAILYCN', 'TMP_AVdegC', 'TMP_MXdegC', 'TMP_MNdegC',
                 'SOLARrad', 'SYLDt_ha', 'USLEt', 'N_APPkg', 'P_APPkg',
                 'BIOMt_ha', 'LAI', 'YLDt_ha', 'SNO_HRUmm'],
        'sub': ['SUB', 'GIS', 'MON', 'PRECIPmm', 'SNOWFALLmm', 'SNOWMELTmm',
                 'PETmm', 'ETmm', 'SURQmm', 'WYLDmm', 'LATQmm', 'GW_Qmm',
                 'SYLDt_ha', 'ORGNkg_ha', 'ORGPkg_ha', 'NO3kg_ha',
                 'MINPkg_ha', 'FLOW_OUTcms', 'SED_OUTtons', 'FLOW_INcms',
                 'SED_INtons', 'EVAPmm', 'TLOSSmm'],
    }

    type = type.lower()
    if type == "all":
        return var_map
    return var_map.get(type, [])


def summarize_swat_output(swat_output, water_year=False, water_year_start=9):
    """
    Summarize SWAT output data.

    Matches R: summarize_swat_output(swat_output, water_year, water_year_start)

    Parameters
    ----------
    swat_output : DataFrame
        SWAT output DataFrame (from output_rch, output_hru, or output_sub).
    water_year : bool
        Whether to aggregate by water year instead of calendar year.
        Default: False.
    water_year_start : int
        Month when the water year starts (1-12). Default: 9 (October).

    Returns
    -------
    DataFrame
        Summarized output data aggregated by time period.
    """
    df = swat_output.copy()

    if 'MON' not in df.columns:
        return df

    monthly = df[df['MON'] <= 12]
    annual = df[df['MON'] > 12]

    if water_year and len(monthly) > 0:
        monthly = monthly.copy()
        monthly['water_year'] = monthly['MON'].apply(
            lambda m: 'WY' if m >= water_year_start else 'WY_prev'
        )

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    id_cols = [c for c in df.columns[:3] if c in df.columns]
    agg_cols = [c for c in numeric_cols if c not in id_cols]

    if len(annual) > 0:
        result = annual.groupby(id_cols)[agg_cols].mean().reset_index()
    elif len(monthly) > 0:
        result = monthly.groupby(id_cols)[agg_cols].mean().reset_index()
    else:
        result = df.groupby(id_cols)[agg_cols].mean().reset_index()

    return result
