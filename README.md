# GNSS-InSAR interseismic velocity and strain rate

(Paper still in manuscript)

GNSS velocities are interpolated to a grid as a shared trend plus a residual interpolator, then combined with ascending and descending Sentinel-1 LOS velocities in a per-cell weighted least-squares 3-D decomposition (Shen & Liu, 2020, 2025). Strain rate is computed from the horizontal field. The three notebooks differ only in the residual interpolator:

| Notebook | Interpolator | Output tag |
|---|---|---|
| `1_GNSS_InSAR_RF.ipynb` | random forest | `AI_RF` |
| `1.5_GNSS_InSAR_ET.ipynb` | extra trees | `AI_ET` |
| `2_GNSS_InSAR_RK.ipynb` | regression kriging | `STAT_RK` |

`3_Compare_methods.ipynb` reads the three outputs and compares leave-one-station-out accuracy, uncertainty calibration and a synthetic strain test.

The code was written for the Siulak-Dikit area of the Sumatran fault. A synthetic data set for the same area is included, so the notebooks run without any download.

## Quick start

```bash
conda env create -f environment.yml
conda activate gnss-insar
jupyter lab
```

Run the notebooks in order: 1 → 1.5 → 2 → 3. They read `data/sample/` and write to `output/sample/`.

## Layout

```
gnss_insar.py        processing (trend, interpolators, InSAR binning, ramps, decomposition, strain, synthetic test); parameters in CFG
plots.py             maps and plots
make_sample_data.py  generates data/sample
data/sample/         synthetic GNSS and InSAR
data/faults/         fault trace (shapefile, from PuSGeN 2025)
output/              results and figures, created by the notebooks
baseline.json        expected numbers for the sample data
```

## Sample data

`data/sample/` is synthetic and has no physical meaning. It contains 31 GNSS stations and one ascending and one descending LOS velocity raster in LiCSBAS format (0.005° pixels, 10% coverage). The true field is an 18 mm/yr right-lateral dislocation locked to 15 km depth on the fault trace, plus a subsidence bowl of 10 mm/yr. Plate rotation, an offset, a linear ramp and noise are added to each raster. All values are set at the top of `make_sample_data.py`.

To check an installation, compare your numbers with `baseline.json`. The tree models depend on the scikit-learn version, so use the pinned one.

## Your own data

Put the files below in `data/`, then set `DATA_DIR = Path('data')` and `OUT_DIR = Path('output')` in the first code cell of notebooks 1, 1.5 and 2, and the same `OUT_DIR` in notebook 3.

`data/GNSS/GNSS_data.txt`: horizontal velocities in mm/yr relative to a fixed plate, tab-separated, one header line:

```
Site  Longitude  Latitude  Ve  Vn  Std e  Std N
```

`data/Asc/` and `data/Desc/`: LiCSBAS outputs, one frame each:

```
EQA.dem_par  vstd  E.geo  N.geo  U.geo
vel.filt     (ascending)
vel          (descending)
```

For another area, also change:

| What | Where |
|---|---|
| Fault trace (line shapefile) | `FAULT_FILE` in notebooks 1, 1.5 and 2 |
| Projection centre | `LON_C`, `LAT_C` in `gnss_insar.py` |
| Euler pole of the GNSS reference plate | `pole`, `omega` in `gnss_insar.CFG` |
| Velocity file per track | `FRAMES` in `gnss_insar.py` |
| Map extent | `REGION` in `plots.py` |

The Siulak-Dikit case uses Sunda-fixed GNSS velocities from Lubis et al. (2024) and Sentinel-1 LiCSAR tracks 069A and 091D. Neither is redistributed here.

## References

- Lubis, A. M., et al. (2024). GPS velocities and uniform slip rates across Siulak and Dikit segments: implication to segmentation and seismic moment deficits along Sumatran fault system. *Acta Geophysica*, 72(6), 3889–3902. https://doi.org/10.1007/s11600-024-01326-2
- Pusat Studi Gempa Nasional (PuSGeN). (2025). *Peta sumber dan bahaya gempa Indonesia tahun 2024* (M. Irsyam, S. Widiyantoro, & L. Faizal, Eds.). Kementerian Pekerjaan Umum dan Perumahan Rakyat.
- Shen, Z.-K., & Liu, Z. (2020). Integration of GPS and InSAR data for resolving 3-dimensional crustal deformation. *Earth and Space Science*, 7, e2019EA001036.
- Shen, Z.-K., & Liu, Z. (2025). GNSS and InSAR integration for 3-D crustal deformation in California and western Nevada. *Journal of Geophysical Research: Solid Earth*. https://doi.org/10.1029/2024JB030888

## License

Code: MIT, see `LICENSE`. Data in `data/` keep the terms of their sources.
