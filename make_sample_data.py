"""Write data/sample: synthetic GNSS and LiCSBAS-format InSAR with a known velocity field.

Truth: right-lateral screw dislocation on the fault trace (NE side fixed, SW side moving NW) plus one subsidence bowl.
Each LOS raster = projected truth + plate rotation + offset and linear ramp + spatially correlated and white noise.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

import gnss_insar as gi

OUT = Path('data/sample')
FAULT_FILE = Path('data/faults/Dikit_Siulak_Suliti_Sumani_Sianok.shp')
SLIP, DEPTH = 18.0, 15.0                         # slip rate (mm/yr), locking depth (km)
BOWL = (101.5, -0.5, 20.0, -10.0)                # lon, lat (deg), radius (km), peak Vu (mm/yr)
N_GNSS, GNSS_BOX = 31, (99.8, 103.2, -2.7, 0.8)  # stations; lon min, lon max, lat min, lat max
STEP, HEADING = 0.005, np.radians(12.0)          # pixel size (deg), track azimuth from north
COVERAGE = 0.1                                   # fraction of coherent pixels, mostly the same area in both tracks
TRACKS = {  # look: +1 satellite to the west (ascending), -1 to the east; ramp: offset (mm/yr), E and N slope (mm/yr/deg)
    'asc': dict(look=1, lon0=100.24, lat0=0.32, shape=(558, 554), ramp=(4.0, 6.0, -4.0), sigma=1.8),
    'desc': dict(look=-1, lon0=100.02, lat0=0.51, shape=(555, 542), ramp=(-3.0, -2.0, 3.0), sigma=0.8),
}
LON0, LAT0 = min(t['lon0'] for t in TRACKS.values()), max(t['lat0'] for t in TRACKS.values())


def truth(lon, lat, fault):
    """Ve, Vn, Vu (mm/yr) at lon, lat (1-D, deg)."""
    x, y = gi.to_km(lon, lat)
    _, d, t = fault.query(x, y)
    v = SLIP * (np.arctan(d / DEPTH) / np.pi - 0.5)
    bx, by = gi.to_km(*BOWL[:2])
    return v * t[:, 0], v * t[:, 1], BOWL[3] * np.exp(-((x - bx) ** 2 + (y - by) ** 2) / (2 * BOWL[2] ** 2))


def smooth_noise(rng, shape, width_px):
    """Correlated Gaussian noise with unit standard deviation."""
    a = gaussian_filter(rng.standard_normal(shape), width_px)
    return (a - a.mean()) / a.std()


def write_gnss(rng, fault):
    lon, lat = rng.uniform(*GNSS_BOX[:2], N_GNSS).round(5), rng.uniform(*GNSS_BOX[2:], N_GNSS).round(5)
    se, sn = rng.uniform(0.4, 1.2, (2, N_GNSS)).round(2)
    ve, vn, _ = truth(lon, lat, fault)
    (OUT / 'GNSS').mkdir(parents=True, exist_ok=True)
    pd.DataFrame({'Site': [f'D{i:03d}' for i in range(1, N_GNSS + 1)], 'Longitude': lon, 'Latitude': lat,
                  'Ve': (ve + rng.normal(0, se)).round(2), 'Vn': (vn + rng.normal(0, sn)).round(2),
                  'Std e': se, 'Std N': sn}).to_csv(OUT / 'GNSS' / 'GNSS_data.txt', sep='\t', index=False)


def write_track(rng, fault, coherence, name, look, lon0, lat0, shape, ramp, sigma):
    folder, vel_file = gi.FRAMES[name]
    out = OUT / folder
    out.mkdir(parents=True, exist_ok=True)
    (out / 'EQA.dem_par').write_text(f'width: {shape[1]}\nnlines: {shape[0]}\ncorner_lat: {lat0} decimal degrees\ncorner_lon: {lon0} decimal degrees\n'
                                     f'post_lat: {-STEP} decimal degrees\npost_lon: {STEP} decimal degrees\n')
    _, lon, lat = gi.read_par(out / 'EQA.dem_par')
    LON, LAT = np.meshgrid(lon, lat)
    inc = np.radians(np.interp(look * lon, np.sort(look * lon[[0, -1]]), (30, 46)))     # incidence grows away from the satellite
    enu = [np.broadcast_to(a.round(3), shape) for a in (-look * np.sin(inc) * np.cos(HEADING), -np.sin(inc) * np.sin(HEADING), np.cos(inc))]
    v = [a.reshape(shape) for a in truth(LON.ravel(), LAT.ravel(), fault)]
    los = sum(a * b for a, b in zip(enu, v)) + gi.plate_los(LON, LAT, *enu, gi.CFG['pole'], gi.CFG['omega'])
    los += ramp[0] + ramp[1] * (LON - lon.mean()) + ramp[2] * (LAT - lat.mean())
    los += sigma * (smooth_noise(rng, shape, 8) + 0.5 * rng.standard_normal(shape))
    r0, c0 = round((LAT0 - lat0) / STEP), round((lon0 - LON0) / STEP)
    mask = coherence[r0:r0 + shape[0], c0:c0 + shape[1]] + 0.5 * smooth_noise(rng, shape, 6)
    mask = mask > np.quantile(mask, 1 - COVERAGE)
    vstd = sigma * rng.uniform(0.7, 1.3, shape)
    rasters = {vel_file: np.where(mask, los.round(1), np.nan), 'vstd': np.where(mask, vstd.round(1), np.nan), **dict(zip(('E.geo', 'N.geo', 'U.geo'), enu))}
    for f, a in rasters.items():
        a.astype('<f4').tofile(out / f)


if __name__ == '__main__':
    rng = np.random.default_rng(0)
    fault = gi.Polyline(gi.load_lines(FAULT_FILE))
    write_gnss(rng, fault)
    coherence = smooth_noise(rng, (620, 620), 6)
    for name, kw in TRACKS.items():
        write_track(rng, fault, coherence, name, **kw)
    print('wrote', OUT)
