import numpy as np
import pytest
import xarray as xr
import rioxarray  # noqa: F401

from pyDMS.pyDMS import DecisionTreeSharpener
import pyDMS.pyDMSUtils as utils

CRS = "EPSG:32632"
X0, Y0 = 500000.0, 5600000.0
HR_RES, LR_RES = 20.0, 400.0  # 20 x 20 HR pixels per LR pixel
N_LR = 12
N_HR = N_LR * int(LR_RES / HR_RES)


def _grid(n, res):
    x = X0 + (np.arange(n) + 0.5) * res
    y = Y0 - (np.arange(n) + 0.5) * res
    return x, y


@pytest.fixture(scope="module")
def scenes():
    rng = np.random.default_rng(42)
    x, y = _grid(N_HR, HR_RES)
    hr = rng.random((3, N_HR, N_HR)).astype(np.float32)
    # Smooth spatial structure so the regression has something to learn
    hr += np.sin(np.linspace(0, 6, N_HR))[None, None, :]
    hr[:, :5, :5] = np.nan  # some nodata
    hr_da = xr.DataArray(hr, dims=("band", "y", "x"),
                         coords={"band": [1, 2, 3], "y": y, "x": x})
    hr_da = hr_da.rio.write_crs(CRS).rio.write_nodata(np.nan, encoded=False)

    # Low-res "truth" = block mean of a linear combination of HR bands
    target = 300 + 5 * hr[0] - 3 * hr[1] + 2 * hr[2]
    f = int(LR_RES / HR_RES)
    lr = np.nanmean(target.reshape(N_LR, f, N_LR, f), axis=(1, 3)).astype(np.float32)
    lx, ly = _grid(N_LR, LR_RES)
    lr_da = xr.DataArray(lr, dims=("y", "x"), coords={"y": ly, "x": lx})
    lr_da = lr_da.rio.write_crs(CRS).rio.write_nodata(np.nan, encoded=False)

    # Quality mask: 1 = good, 0 = bad (no nodata value, like many QA layers)
    q = np.ones((N_LR, N_LR), dtype=np.uint8)
    q[0, :3] = 0
    q_da = xr.DataArray(q, dims=("y", "x"), coords={"y": ly, "x": lx}).rio.write_crs(CRS)
    return hr_da, lr_da, q_da


def _run(hr, lr, q=None, **kw):
    s = DecisionTreeSharpener(hr, lr, lowResQualityFiles=[] if q is None else [q],
                              lowResGoodQualityFlags=[1], movingWindowSize=4,
                              minimumSampleNumber=5,
                              baggingRegressorOpt={"random_state": 0, "n_estimators": 5}, **kw)
    s.trainSharpener()
    out = s.applySharpener(hr, lr)
    res, corr = s.residualAnalysis(out, lr, q, doCorrection=True)
    return out, res, corr


def test_outputs_are_georeferenced_dataarrays(scenes):
    hr, lr, _ = scenes
    out, res, corr = _run(hr, lr)
    for da in (out, res, corr):
        assert isinstance(da, xr.DataArray)
        assert da.rio.crs is not None
    # Sharpened output is on exactly the input HR grid
    xr.testing.assert_equal(out.x, hr.x)
    xr.testing.assert_equal(out.y, hr.y)
    assert corr.shape == hr.shape[1:]
    assert np.isnan(out.values[:5, :5]).all()
    assert np.isfinite(out.values).mean() > 0.5


def test_paths_match_xarray(scenes, tmp_path):
    hr, lr, q = scenes
    paths = [tmp_path / "hr.tif", tmp_path / "lr.tif", tmp_path / "q.tif"]
    for da, p in zip((hr, lr, q), paths):
        da.rio.to_raster(p)

    out_x, res_x, corr_x = _run(hr, lr, q)
    out_p, res_p, corr_p = _run(*paths)                 # pathlib.Path inputs
    out_s, _, _ = _run(*[str(p) for p in paths])        # str inputs
    for a, b in ((out_x, out_p), (res_x, res_p), (corr_x, corr_p), (out_x, out_s)):
        assert isinstance(b, xr.DataArray)
        np.testing.assert_allclose(a.values, b.values, rtol=1e-5, equal_nan=True)


def test_quality_mask_is_used(scenes):
    hr, lr, q = scenes
    _, res, _ = _run(hr, lr, q)
    # LR pixels flagged as bad quality get no residual
    assert np.isnan(res.values[0, :3]).all()
    assert np.isfinite(res.values[1:, :]).any()


def test_temperature_mode_runs(scenes):
    hr, lr, _ = scenes
    out, res, corr = _run(hr, lr, disaggregatingTemperature=True)
    assert np.nanmin(out.values) > 250 and np.nanmax(out.values) < 350


def test_south_up_and_dataset_inputs(scenes):
    hr, lr, _ = scenes
    out_ref, _, _ = _run(hr, lr)
    # y ascending (south-up) input gives the same, north-up, result
    hr_flip = hr.isel(y=slice(None, None, -1))
    out_flip, _, corr_flip = _run(hr_flip, lr)
    xr.testing.assert_equal(out_flip.y, hr.y)
    np.testing.assert_allclose(out_flip.values, out_ref.values, rtol=1e-5, equal_nan=True)
    assert corr_flip.y.values[0] > corr_flip.y.values[-1]

    hr_ds = hr.to_dataset(dim="band").rename({1: "red", 2: "nir", 3: "swir"})
    out_ds, _, _ = _run(hr_ds, lr)
    np.testing.assert_allclose(out_ds.values, out_ref.values, rtol=1e-5, equal_nan=True)


def test_single_item_not_list(scenes):
    hr, lr, _ = scenes
    s = DecisionTreeSharpener(hr, lr)
    assert len(s.highResFiles) == 1 and len(s.lowResFiles) == 1
    assert not s.useQuality_LR


def test_gdal_dataset_input_rejected():
    class FakeGdalDataset:
        def GetGeoTransform(self):
            return (0, 1, 0, 0, 0, -1)
    with pytest.raises(TypeError, match="GDAL datasets are not supported"):
        utils.openRaster(FakeGdalDataset())


def test_save_img(scenes, tmp_path):
    hr, lr, _ = scenes
    out, _, _ = _run(hr, lr)
    utils.saveImg(out, tmp_path / "out.tif")
    utils.saveImg(out, tmp_path / "out.nc")
    back = rioxarray.open_rasterio(tmp_path / "out.tif", masked=True).squeeze("band", drop=True)
    np.testing.assert_allclose(back.values, out.values, equal_nan=True)
    assert back.rio.crs == out.rio.crs
    nc = xr.open_dataset(tmp_path / "out.nc")
    assert "sharpened" in nc.data_vars


def test_highres_extending_beyond_lowres(scenes):
    hr, lr, q = scenes
    # Low-res scene missing its top 3 rows and right 3 columns
    lr_crop = lr.isel(y=slice(3, None), x=slice(None, 9))
    sub = utils.reprojectSubsetLowResScene(hr, lr_crop)
    # The subset covers only the overlap, on exactly the low-res grid
    assert sub.shape == lr_crop.shape
    np.testing.assert_allclose(np.array(sub.rio.transform())[:6],
                               np.array(lr_crop.rio.transform())[:6], rtol=0, atol=1e-6)
    np.testing.assert_array_equal(sub.values, lr_crop.values)
    # and the full pipeline still runs, also with a quality mask covering more
    # than the low-res scene
    out, res, _ = _run(hr, lr_crop, q)
    assert np.isfinite(out.values).any()
    assert res.shape == lr_crop.shape


def test_subset_resampling_option(scenes):
    hr, lr, _ = scenes
    lr_geo = lr.rio.reproject("EPSG:4326")  # low-res scene in another projection
    near = utils.reprojectSubsetLowResScene(hr, lr_geo)
    bil = utils.reprojectSubsetLowResScene(hr, lr_geo, resampleAlg="bilinear")
    # Same grid, but the method is actually applied
    assert near.shape == bil.shape
    assert near.rio.transform() == bil.rio.transform()
    assert not np.array_equal(near.values, bil.values, equal_nan=True)
    # Nearest neighbour only returns values present in the input
    assert np.isin(near.values[np.isfinite(near.values)], lr_geo.values).all()
    from rasterio.enums import Resampling
    np.testing.assert_array_equal(
        utils.reprojectSubsetLowResScene(hr, lr_geo, resampleAlg=Resampling.bilinear).values,
        bil.values)
    with pytest.raises(ValueError, match="Unknown resampling method"):
        utils.reprojectSubsetLowResScene(hr, lr_geo, resampleAlg="bicubic-ish")
