[![PyPI version](https://img.shields.io/pypi/v/python_dms.svg?color=blue)](https://pypi.org/project/python_dms/)
[![Tests](https://github.com/radosuav/pyDMS/actions/workflows/tests.yml/badge.svg)](https://github.com/radosuav/pyDMS/actions/workflows/tests.yml)
[![Docs](https://img.shields.io/badge/docs-GitHub%20Pages-purple)](https://radosuav.github.io/pyDMS/)

Read the documentation for more details: [https://radosuav.github.io/pyDMS/](https://radosuav.github.io/pyDMS/)

# pyDMS
Python implementation of Data Mining Sharpener (DMS): a decision tree based algorithm for
sharpening (disaggregation) of low-resolution images using high-resolution images.
The implementation is mostly based on [Gao2012].

The DMS is trained with high-resolution data resampled to
    low resolution and low-resolution data and then applied
    directly to high-resolution data to obtain high-resolution representation
    of the low-resolution data.

The implementation includes selecting training data based on homogeneity
    statistics and using the homogeneity as weight factor ([Gao2012], section 2.2),
    performing linear regression with samples located within each regression
    tree leaf node ([Gao2012], section 2.1), using an ensemble of regression trees
    ([Gao2012], section 2.1), performing local (moving window) and global regressions and
    combining them based on residuals ([Gao2012] section 2.3) and performing residual
    analysis and bias correction ([Gao2012], section 2.4)

Additionally, the Decision Tree regressor can be replaced by Neural Network regressor.

## Installation
```python_dms``` reads and writes rasters with [rioxarray](https://corteva.github.io/rioxarray/), which is built on [rasterio](https://rasterio.readthedocs.io/). The rasterio packages on PyPI include GDAL, so no separate GDAL installation is needed.

Install with pip:
```
pip install python_dms
```

or download the project to your local system, enter the download directory and then type

`pip install .`

Inputs can be file paths (str or pathlib.Path) or georeferenced xarray objects (rioxarray DataArrays or Datasets). Outputs are xarray DataArrays, which can be written to file with `pyDMS.pyDMSUtils.saveImg` (Cloud Optimized GeoTIFF, or netCDF for `.nc` files).

## Usage
For usage template see [run_pyDMS.py](/run_pyDMS.py).

Copyright: (C) 2024 Radoslaw Guzinski and contributors.

## References

* [Gao2012] Gao, F., Kustas, W. P., & Anderson, M. C. (2012). A Data
       Mining Approach for Sharpening Thermal Satellite Imagery over Land.
       Remote Sensing, 4(11), 3287–3319. https://doi.org/10.3390/rs4113287

* [Guzinski2019] Guzinski, R., & Nieto, H. (2019). Evaluating the feasibility of using Sentinel-2 and Sentinel-3 satellites for high-resolution evapotranspiration estimations. Remote Sensing of Environment, 221, 157–172. https://doi.org/10.1016/j.rse.2018.11.019

* [Guzinski2023] Guzinski, R., Nieto, H., Ramo Sánchez, R., Sánchez, J.M., Jomaa, I., Zitouna-Chebbi, R., Roupsard, O., and López-Urrea, R. (2023). Improving field-scale crop actual evapotranspiration monitoring with Sentinel-3, Sentinel-2, and Landsat data fusion. International Journal of Applied Earth Observation and Geoinformation 125, 103587. https://doi.org/10.1016/j.jag.2023.103587


## License

pyDMS: a Python Data Mining Sharpener implementation

Copyright 2024 Radoslaw Guzinski and contributors.

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with this program.  If not, see <http://www.gnu.org/licenses/>.
