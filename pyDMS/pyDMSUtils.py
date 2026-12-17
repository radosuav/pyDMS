# -*- coding: utf-8 -*-
"""
@author: Radoslaw Guzinski
Copyright: (C) 2017, Radoslaw Guzinski
"""

import math
import os

import numpy as np
import scipy.ndimage as ndi
from numba import njit, stencil
from affine import Affine
from pyproj import Transformer
from rasterio.enums import Resampling
import rioxarray  # noqa: F401 (registers the .rio accessor)
import xarray as xr


def isXarray(obj):
    ''' True if obj is an xarray DataArray or Dataset. '''
    return isinstance(obj, (xr.DataArray, xr.Dataset))


def _standardizeXarray(da):
    ''' Return a (band, y, x) DataArray with y descending and x ascending (north-up),
    which is the layout assumed throughout pyDMS (negative geotransform[5]).
    Datasets are converted to DataArrays with one band per data variable, 2D
    arrays get a band dimension and the band dimension is always called "band". '''

    if isinstance(da, xr.Dataset):
        # Each data variable becomes one band
        da = da.to_array(dim="band")
    xDim, yDim = da.rio.x_dim, da.rio.y_dim
    if da.ndim == 2:
        da = da.expand_dims("band")
    elif da.ndim == 3:
        bandDim = [d for d in da.dims if d not in (xDim, yDim)][0]
        da = da.transpose(bandDim, yDim, xDim)
        if bandDim != "band":
            da = da.rename({bandDim: "band"})
    else:
        raise ValueError("Raster input must be 2D (y, x) or 3D (band, y, x), got dims %s"
                         % (da.dims,))
    flipped = False
    if da.sizes[yDim] > 1 and da[yDim].values[0] < da[yDim].values[-1]:
        da = da.isel({yDim: slice(None, None, -1)})
        flipped = True
    if da.sizes[xDim] > 1 and da[xDim].values[0] > da[xDim].values[-1]:
        da = da.isel({xDim: slice(None, None, -1)})
        flipped = True
    if flipped:
        # The stored transform no longer matches the coordinates
        da = da.rio.write_transform(da.rio.transform(recalc=True))
    return da


def _asList(inputs):
    ''' Wrap a single input (path or xarray object) in a list. Needed because
    len() of a DataArray silently returns the size of its first dimension. '''
    if inputs is None:
        return []
    if isinstance(inputs, (list, tuple)):
        return list(inputs)
    return [inputs]


def _isEmpty(item):
    ''' Placeholder for "no file". Explicit type check because "xarray == ''"
    is an element-wise comparison. '''
    return item is None or (isinstance(item, str) and item == "")


def _resampling(resampleAlg):
    ''' Resampling method given by name (e.g. "nearest", "cubic") or as a
    rasterio.enums.Resampling value. '''
    if isinstance(resampleAlg, Resampling):
        return resampleAlg
    try:
        return Resampling[resampleAlg]
    except KeyError:
        raise ValueError("Unknown resampling method '%s'. Valid options: %s"
                         % (resampleAlg, ", ".join(r.name for r in Resampling)))


def openRaster(raster, masked=True):
    ''' Return a north-up (band, y, x) DataArray, loaded into memory, for a
    file path (str or pathlib.Path) or an xarray DataArray/Dataset. South-up
    inputs (e.g. netCDF grids with ascending latitude) are flipped, so all
    pyDMS outputs are north-up.

    Parameters
    ----------
    raster: str, pathlib.Path, xarray.DataArray or xarray.Dataset
        The raster to open. xarray inputs must be georeferenced with rioxarray
        (i.e. have a CRS).

    masked: boolean (optional, default: True)
        If True, nodata values are replaced by NaN. Use False for quality or
        classification rasters where the raw values are needed.
    '''
    if isXarray(raster):
        da = raster
        if isinstance(da, xr.Dataset):
            da = da.to_array(dim="band")
        noData = da.rio.nodata
        if masked and noData is not None and not np.isnan(noData):
            da = da.where(da != noData)
    elif hasattr(raster, "GetGeoTransform"):
        raise TypeError("GDAL datasets are not supported as input. Pass a file path or a "
                        "georeferenced (rioxarray) DataArray or Dataset instead.")
    else:
        da = rioxarray.open_rasterio(str(raster), masked=masked)
        if isinstance(da, list):
            raise ValueError("%s contains several subdatasets; open the one to use with "
                             "rioxarray and pass it as a DataArray." % raster)
    if da.rio.crs is None:
        raise ValueError("Raster input has no CRS. Set it with da.rio.write_crs(...).")
    return _standardizeXarray(da).load()


def firstBand(da):
    ''' Return the first band of a (band, y, x) DataArray as a 2D DataArray. '''
    if "band" in da.dims:
        return da.isel(band=0, drop=True)
    return da


def arrayToDataArray(data, template, name=None, dtype=np.float32):
    ''' Wrap a 2D numpy array on the grid of a template DataArray (same shape),
    with the template's coordinates, CRS and transform and NaN as nodata. '''
    template = firstBand(template)
    da = xr.DataArray(np.asarray(data, dtype=dtype), dims=template.dims,
                      coords=template.coords, name=name)
    da = da.rio.write_crs(template.rio.crs)
    da = da.rio.write_transform(template.rio.transform())
    return da.rio.write_nodata(np.nan, encoded=False)


def saveImg(data, outPath, fieldNames=None):
    ''' Save a georeferenced DataArray to file. Files with .nc extension are
    saved as netCDF, everything else as Cloud Optimized GeoTIFF.

    Parameters
    ----------
    data: xarray.DataArray
        2D (y, x) or 3D (band, y, x) georeferenced data.

    outPath: str or pathlib.Path
        Output file path.

    fieldNames: list of strings (optional, default: None)
        netCDF only: variable names for each band.

    Returns
    -------
    data: xarray.DataArray
        The input data.
    '''
    outPath = str(outPath)
    ext = os.path.splitext(outPath)[1]
    if ext.lower() == ".nc":
        if data.ndim == 3:
            names = fieldNames or ["Band%i" % (i + 1) for i in range(data.sizes["band"])]
            ds = xr.Dataset({name: data.isel(band=i, drop=True) for i, name in enumerate(names)})
        else:
            names = fieldNames or [data.name or "Band1"]
            ds = data.to_dataset(name=names[0])
        ds.to_netcdf(outPath)
    else:
        data.rio.to_raster(outPath, driver="COG", compress="DEFLATE", predictor="YES",
                           bigtiff="IF_SAFER")
    print('Saved ' + outPath)
    return data


def binomialSmoother(data):
    def filterFunction(footprint):
        weight = [1, 2, 1, 2, 4, 2, 1, 2, 1]
        # Don't smooth land and invalid pixels
        if np.isnan(footprint[4]):
            return footprint[4]

        footprintSum = 0
        weightSum = 0
        for i in range(len(weight)):
            # Don't use land and invalid pixels in smoothing of other pixels
            if not np.isnan(footprint[i]):
                footprintSum = footprintSum + weight[i] * footprint[i]
                weightSum = weightSum + weight[i]
        try:
            ans = footprintSum/weightSum
        except ZeroDivisionError:
            ans = footprint[4]
        return ans

    smoothedData = ndi.filters.generic_filter(data, filterFunction, 3)

    return smoothedData


def appendNpArray(array, data, axis=None):
    if array is None or array.size == 0:
        array = data
    else:
        array = np.append(array, data, axis=axis)
    return array


# Reproject and subset the given low resolution datasets to high resolution
# scene projection and extent
def reprojectSubsetLowResScene(highResScene, lowResScene, resampleAlg="nearest"):
    ''' Reproject a low-resolution DataArray to the projection of the
    high-resolution DataArray and subset it to the high-resolution extent.
    The low-resolution pixel size in the new
    projection is taken from the pixel in the middle of the low-resolution
    scene and the output grid is anchored at the low-resolution scene's upper-left
    corner, so that low-resolution pixels are not split or shifted. The subset
    consists of the whole low-resolution pixels which overlap the
    high-resolution extent; where the high-resolution scene extends beyond the
    low-resolution scene the subset is smaller than the high-resolution extent,
    since there is no low-resolution data to train with there.

    Parameters
    ----------
    highResScene: xarray.DataArray
        The high-resolution scene, defining the target projection and extent.

    lowResScene: xarray.DataArray
        The low-resolution scene to reproject and subset.

    resampleAlg: str or rasterio.enums.Resampling (optional, default: "nearest")
        Resampling method, e.g. "nearest", "bilinear", "cubic" or "average" (see
        rasterio.enums.Resampling). Quality and classification layers should
        always use "nearest".

    Returns
    -------
    subset: xarray.DataArray
        The reprojected and subsetted low-resolution scene.
    '''

    highRes = firstBand(highResScene)
    lowRes = firstBand(lowResScene)
    transform_LR = lowRes.rio.transform()
    ysize_LR, xsize_LR = lowRes.shape
    transformer = Transformer.from_crs(lowRes.rio.crs, highRes.rio.crs, always_xy=True)

    # Transform "middle pixel" and "middle pixel + 1" between LR and HR projections
    # to obtain LR resolution in HR projection. This method can handle different
    # x and y resolution
    midCol, midRow = int(xsize_LR/2), int(ysize_LR/2)
    x1, y1 = transformer.transform(*(transform_LR * (midCol, midRow)))
    x2, y2 = transformer.transform(*(transform_LR * (midCol + 1, midRow + 1)))
    xRes_LR_proj = x2 - x1
    yRes_LR_proj = y2 - y1
    # Anchor the new grid at the LR scene's upper-left corner in the HR projection
    UL_x, UL_y = transformer.transform(transform_LR.c, transform_LR.f)
    transform = Affine(xRes_LR_proj, 0, UL_x, 0, yRes_LR_proj, UL_y)
    # Grid size needed to cover the whole LR scene
    _, bottom, right, _ = lowRes.rio.transform_bounds(highRes.rio.crs)
    shape = (math.ceil((bottom - UL_y) / yRes_LR_proj), math.ceil((right - UL_x) / xRes_LR_proj))

    noData = lowRes.rio.nodata
    if noData is None:
        noData = 0
    reprojected = lowRes.rio.reproject(highRes.rio.crs, transform=transform, shape=shape,
                                       resampling=_resampling(resampleAlg), nodata=noData)
    # Cut out the whole LR pixels overlapping the HR extent
    return reprojected.rio.clip_box(*highRes.rio.bounds())


def alignToGrid(lowResScene, gridScene):
    ''' Put a low-resolution DataArray whose pixel grid coincides with that of
    gridScene, but whose extent may differ (e.g. a quality layer subsetted with
    reprojectSubsetLowResScene, like the low-resolution scene), onto exactly the
    pixels of gridScene. Pixels of gridScene not covered get the nodata value of
    lowResScene, or 0 if it has none. If lowResScene is already on the grid of
    gridScene (the usual case), it is returned unchanged. '''
    # Already aligned: same size and same pixel grid
    if lowResScene.shape == gridScene.shape and \
            lowResScene.rio.transform().almost_equals(gridScene.rio.transform()):
        return lowResScene

    xDim, yDim = gridScene.rio.x_dim, gridScene.rio.y_dim
    xRes, yRes = gridScene.rio.resolution()
    noData = lowResScene.rio.nodata
    if noData is None:
        noData = 0
    aligned = lowResScene.reindex({xDim: gridScene[xDim]}, method="nearest",
                                  tolerance=abs(xRes) / 2, fill_value=noData)
    aligned = aligned.reindex({yDim: gridScene[yDim]}, method="nearest",
                              tolerance=abs(yRes) / 2, fill_value=noData)
    aligned = aligned.assign_coords({xDim: gridScene[xDim], yDim: gridScene[yDim]})
    return aligned.rio.write_transform(gridScene.rio.transform())


# Resample high res scene to low res pixel while extracting homogeneity
# statistics. It is assumed that both scenes have the same projection and extent.
def resampleHighResToLowRes(highResScene, lowResScene):
    ''' Aggregate each band of a high-resolution DataArray to the pixels of a
    low-resolution DataArray in the same projection, returning the mean and the
    standard deviation of the high-resolution pixels in each low-resolution
    pixel, as arrays of shape (y_LR, x_LR, bands). '''

    highRes = highResScene if highResScene.ndim == 3 else highResScene.expand_dims("band")
    lowRes = firstBand(lowResScene)
    gt_HR = highRes.rio.transform().to_gdal()
    gt_LR = lowRes.rio.transform().to_gdal()
    ySize_LR, xSize_LR = lowRes.shape
    bands_HR = highRes.shape[0]
    xRes_HR = gt_HR[1]
    yRes_HR = abs(gt_HR[5])
    xRes_LR = gt_LR[1]
    yRes_LR = gt_LR[5]

    aggregatedMean = np.zeros((ySize_LR,
                               xSize_LR,
                               bands_HR))
    aggregatedStd = np.zeros(aggregatedMean.shape)

    # Go through all the high res bands and calculate mean and standard
    # deviation when aggregated to the low resolution. Nodata is already NaN.
    for band in range(bands_HR):
        bandData_HR = highRes.values[band].astype(np.float32)
        aggregatedMean[:, :, band], aggregatedStd[:, :, band] =\
            _resampleHighResToLowRes(bandData_HR, ySize_LR, yRes_LR, yRes_HR, xSize_LR, xRes_LR,
                                     xRes_HR, gt_HR, gt_LR)
    return aggregatedMean, aggregatedStd


@njit
def _resampleHighResToLowRes(bandData_HR, ySize_LR, yRes_LR, yRes_HR, xSize_LR, xRes_LR, xRes_HR,
                             gt_HR, gt_LR):
    aggregatedMean = np.zeros((ySize_LR, xSize_LR))
    aggregatedStd = np.zeros((ySize_LR, xSize_LR))
    for yPix_LR in range(ySize_LR):
        yPos_LR_min = gt_LR[3] + yPix_LR*yRes_LR
        yPix_HR_min = int(round(max(0, gt_HR[3] - yPos_LR_min) / yRes_HR))
        yPix_HR_max = int(round(max(0, gt_HR[3] - (yPos_LR_min + yRes_LR)) / yRes_HR))
        for xPix_LR in range(xSize_LR):
            xPos_LR_min = gt_LR[0] + xPix_LR*xRes_LR
            xPix_HR_min = int(round(max(0, xPos_LR_min - gt_HR[0]) / xRes_HR))
            xPix_HR_max = int(round(max(0, xPos_LR_min + xRes_LR - gt_HR[0]) / xRes_HR))
            aggregatedMean[yPix_LR, xPix_LR] =\
                np.nanmean(bandData_HR[yPix_HR_min:yPix_HR_max, xPix_HR_min:xPix_HR_max])
            aggregatedStd[yPix_LR, xPix_LR] =\
                np.nanstd(bandData_HR[yPix_HR_min:yPix_HR_max, xPix_HR_min:xPix_HR_max])
    return aggregatedMean, aggregatedStd


def resampleLowResToHighRes(lowResScene, highResScene, resampleAlg="cubic"):
    ''' Resample a low-resolution DataArray (in the high-resolution projection)
    to the high-resolution grid and return it as a 2D numpy array. '''

    lowRes = firstBand(lowResScene).rio.write_nodata(np.nan, encoded=False)
    highRes = firstBand(highResScene)
    resampled = lowRes.rio.reproject_match(highRes,
                                           resampling=_resampling(resampleAlg),
                                           num_threads=os.cpu_count() or 1)

    data = resampled.values.copy()
    # Sometimes there can be 1 HR pixel NaN border arond LR invalid pixels due to resampling.
    # Fuction below fixes this. Image border pixels are excluded due to numba stencil
    # limitations.
    data[1:-1, 1:-1] = removeEdgeNaNs(data)[1:-1, 1:-1]
    return data


@stencil(cval=1.0)
def _removeEdgeNaNsKernel(a):
    # Replace a NaN pixel with the mean of its non-NaN direct neighbours, if any.
    # (np.nanmean is not used because it makes the stencil fail on its first call.)
    if np.isnan(a[0, 0]):
        total = 0.0
        count = 0
        if not np.isnan(a[-1, 0]):
            total += a[-1, 0]
            count += 1
        if not np.isnan(a[1, 0]):
            total += a[1, 0]
            count += 1
        if not np.isnan(a[0, -1]):
            total += a[0, -1]
            count += 1
        if not np.isnan(a[0, 1]):
            total += a[0, 1]
            count += 1
        if count > 0:
            return total / count
    return a[0, 0]


@njit
def removeEdgeNaNs(a):
    # Calling a stencil directly from Python recompiles it on every call (~0.5 s);
    # inside an njit function it is compiled only once per input type.
    return _removeEdgeNaNsKernel(a)
