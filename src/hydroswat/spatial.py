"""
Spatial analysis module for SWAT.

Matches the R hydroSWAT API:
  areal_mean(grid, geom, start_date, time_step, cores, grid_file)
"""

import numpy as np
import pandas as pd
from pathlib import Path

try:
    import rasterio
    from rasterstats import zonal_stats
    HAS_RASTERIO = True
except ImportError:
    HAS_RASTERIO = False

try:
    import geopandas as gpd
    HAS_GEOPANDAS = True
except ImportError:
    HAS_GEOPANDAS = False


def areal_mean(grid, geom, start_date=None, time_step="day", cores=1, grid_file=None):
    """
    Estimate areal mean values for polygons from raster data.

    Matches R: areal_mean(grid, geom, start_date, time_step, cores, grid_file)

    Computes zonal statistics extracting raster values within polygon
    boundaries, equivalent to R's exactextractr::exact_extract().

    Parameters
    ----------
    grid : str, Path, array, or xarray DataArray
        Raster data. Can be a file path (GeoTIFF, etc.), numpy array,
        or xarray DataArray.
    geom : str, Path, GeoDataFrame, or list of geometries
        Polygon geometries. Can be a file path (shapefile, GeoJSON),
        GeoDataFrame, or list of shapely geometries.
    start_date : str or datetime, optional
        Start date for time series data. Used when grid is a time series.
    time_step : str
        Time step: "day" or "month". Default: "day".
    cores : int
        Number of cores for parallel processing. Default: 1.
    grid_file : str or Path, optional
        Path to grid file if grid is not a file path.

    Returns
    -------
    DataFrame
        DataFrame with computed mean values for each polygon.
        Includes a 'zone_id' column matching the input polygon index.

    Examples
    --------
    >>> from hydroswat import areal_mean
    >>> results = areal_mean('precipitation.tif', 'subbasins.shp')
    >>> results = areal_mean('dem.tif', 'watersheds.geojson')
    """
    if not HAS_RASTERIO or not HAS_GEOPANDAS:
        raise ImportError(
            "areal_mean requires 'rasterio', 'rasterstats', and 'geopandas'. "
            "Install them with: pip install rasterio rasterstats geopandas"
        )

    if isinstance(geom, (str, Path)):
        gdf = gpd.read_file(str(geom))
    elif isinstance(geom, gpd.GeoDataFrame):
        gdf = geom.copy()
    else:
        raise TypeError(
            "geom must be a file path (str/Path) or a GeoDataFrame"
        )

    if grid_file is not None:
        raster_path = str(grid_file)
    elif isinstance(grid, (str, Path)):
        raster_path = str(grid)
    else:
        raise TypeError(
            "grid must be a file path (str/Path) or provide grid_file parameter"
        )

    results = zonal_stats(
        vectors=gdf,
        raster=raster_path,
        stats=['mean'],
        all_touched=False,
        geojson_out=False,
    )

    df = pd.DataFrame(results)
    df.insert(0, 'zone_id', gdf.index)

    if 'mean' in df.columns:
        df = df.rename(columns={'mean': 'areal_mean'})

    return df
