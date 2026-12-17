# Getting started

## Installation
```python_dms``` reads and writes rasters with [rioxarray](https://corteva.github.io/rioxarray/), which is built on [rasterio](https://rasterio.readthedocs.io/). The rasterio packages on PyPI include GDAL, so no separate GDAL installation is needed.

Install with pip:
```
pip install python_dms
```

If you use conda, you can also install the dependencies from conda-forge first:
```
conda install -c conda-forge rioxarray scikit-learn numba
```
