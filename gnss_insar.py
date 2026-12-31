"""GNSS-InSAR velocity and strain-rate field, Siulak-Dikit segment of the Sumatran fault.

Interpolate-then-decompose workflow after Shen & Liu (2020, 2025):
  1. interpolate GNSS Ve, Vn to a grid: shared trend + residual interpolator (RF, ET or RK);
  2. average InSAR LOS in 0.02 deg cells and scale its sigma against GNSS;
  3. estimate one offset + linear ramp per track jointly from tie cells;
  4. solve (Ve, Vn, Vu) per cell by WLS from LOS and interpolated Ve, Vn;
  5. compute strain rate on a ~10 km grid.

Units: velocity mm/yr, distance km, strain rate nanostrain/yr, coordinates degrees.
"""
import hashlib
from types import SimpleNamespace

import numpy as np
import pandas as pd
from pykrige.ok import OrdinaryKriging
from scipy.spatial import Delaunay, cKDTree
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures

LON_C, LAT_C, KM = 101.5, -1.0, 111.32          # projection centre (deg), km per degree

CFG = dict(
    gnss_sigma_floor=0.4,                       # mm/yr, lower bound on GNSS sigma (Shen & Liu 2025)
    poly_order=2, lock_depth_km=15.0,           # trend: polynomial + arctan(d / D) across the fault
    pole=(44.2, -87.3), omega=0.388,            # Sunda Euler pole (deg N, deg E) and rate (deg/Myr), Altamimi et al. (2012) as in Lubis et al. (2024)
    cell_deg=0.02, cell_min_px=5, mad_k=5.0,    # InSAR cell size (deg), min pixels per cell, MAD outlier cut
    insar_sigma_floor=1.0,                      # mm/yr
    scale_min_n=3,                              # min stations in a track to scale its sigma
    decim=20, tie_min_tracks=2,                 # tie cells: best cell per 20x20 block with >= 2 tracks
    vu_prior_sigma=5.0,                         # mm/yr, Vu ~ N(0, s) at tie cells
    adj_min_px=5,                               # min cells per strain block to apply the InSAR adjustment
    ds=4, strain_spacing_km=10.0,               # strain grid: ds-pixel blocks, ~10 km node spacing
    strain_radius_km=30.0, strain_min_neigh=6,
    synth_seeds=5, synth_offsets_km=(0, 10),    # synthetic test: noise seeds, fault position error (km)
)
TREE_KW = dict(n_estimators=150, max_depth=8, min_samples_leaf=1, random_state=42)
OK_MODELS, OK_NLAGS = ('spherical', 'exponential'), 10
FRAMES = {'asc': ('Asc', 'vel.filt'), 'desc': ('Desc', 'vel')}   # folder, velocity file
TAGS = {'rf': 'AI_RF', 'et': 'AI_ET', 'rk': 'STAT_RK'}
METHOD_LABEL = {'rf': 'trend + RandomForest(residual)', 'et': 'trend + ExtraTrees(residual)',
                'rk': 'trend + Ordinary Kriging(residual), PyKrige'}
SIGMA_LABEL = {'rf': 'sqrt(V_IJ + sigma_GNSS^2), bias-corrected IJ (Wager et al. 2014) on the RF residual',
               'et': 'sqrt(V_IJ + sigma_GNSS^2), bias-corrected IJ (Wager et al. 2014) on the bootstrapped ET residual',
               'rk': 'sqrt(kriging variance of the trend residual), sigma_GNSS not added'}
CHI2_TARGET = 0.454936                           # median of chi2 with 1 dof


def to_km(lon, lat):
    """Equirectangular projection centred on (LON_C, LAT_C). Returns x, y (km)."""
    return (np.asarray(lon) - LON_C) * KM * np.cos(np.radians(LAT_C)), (np.asarray(lat) - LAT_C) * KM


def load_gnss(path):
    """Read the GNSS table (site lon lat ve vn se sn, mm/yr, Sunda-fixed).

    Adds x, y (km) and se_f, sn_f (sigma with the CFG floor).
    """
    g = pd.read_csv(path, sep=r'\s+', skiprows=1, names=['site', 'lon', 'lat', 've', 'vn', 'se', 'sn'])
    assert g.site.is_unique and g[['ve', 'vn', 'se', 'sn']].notna().all().all()
    g['x'], g['y'] = to_km(g.lon, g.lat)
    g['se_f'], g['sn_f'] = np.maximum(g.se, CFG['gnss_sigma_floor']), np.maximum(g.sn, CFG['gnss_sigma_floor'])
    return g


def station_hash(g):
    return hashlib.md5(g[['lon', 'lat', 've', 'vn', 'se', 'sn']].round(6).to_numpy().tobytes()).hexdigest()


def load_lines(path):
    """Polylines of a shapefile as a list of (n, 2) lon/lat arrays."""
    import geopandas as gpd
    gdf = gpd.read_file(path)
    if gdf.crs is not None:
        gdf = gdf.to_crs(4326)
    return [np.array(l.coords)[:, :2] for l in gdf.explode(index_parts=False).geometry if l is not None]


class Polyline:
    """Fault trace resampled every step_km, with signed distance queries."""

    def __init__(self, lines, step_km=1.0):
        pts, tan = [], []
        for ln in lines:
            xy = np.column_stack(to_km(ln[:, 0], ln[:, 1]))
            seg = np.diff(xy, axis=0)
            L = np.hypot(*seg.T)
            for p0, s, l in zip(xy[:-1][L > 0], seg[L > 0], L[L > 0]):
                n = max(int(np.ceil(l / step_km)), 1)
                pts.append(p0 + np.outer(np.arange(n) / n * l, s / l))
                tan.append(np.tile(s / l, (n, 1)))
        self.pts, self.tan = np.vstack(pts), np.vstack(tan)
        c = self.pts - self.pts.mean(0)
        sv = np.linalg.eigh(c.T @ c)[1][:, -1]
        self.strike = sv if sv[1] < 0 else -sv          # unit vector pointing NW -> SE
        self.tan[self.tan @ self.strike < 0] *= -1
        self.tree = cKDTree(self.pts)

    def query(self, x, y):
        """Returns distance (km), signed distance (km, + on the left of strike) and local unit tangent."""
        q = np.column_stack([np.ravel(x), np.ravel(y)])
        d, i = self.tree.query(q)
        v, t = q - self.pts[i], self.tan[i]
        s = np.sign(t[:, 0] * v[:, 1] - t[:, 1] * v[:, 0])
        s[s == 0] = 1
        return d, d * s, t


def shifted_fault(lines, offset_km):
    """Fault shifted east by offset_km (synthetic test of a mislocated fault)."""
    dlon = offset_km / (KM * np.cos(np.radians(LAT_C)))
    return Polyline([ln + np.array([dlon, 0]) for ln in lines])


def trend_matrix(lon, lat, fault):
    """Shared trend basis: 2-D polynomial in (x, y) / 100 km + arctan(signed distance / locking depth)."""
    x, y = to_km(lon, lat)
    P = PolynomialFeatures(CFG['poly_order']).fit_transform(np.column_stack([x, y]) / 100)
    return np.column_stack([P, np.arctan(fault.query(x, y)[1] / CFG['lock_depth_km'])])


def fit_trend(lon, lat, y, fault):
    return LinearRegression(fit_intercept=False).fit(trend_matrix(lon, lat, fault), y)


def trend_residual_sigma(g, fault):
    """Trend fitted to all stations and the residual scatter (mm/yr, dof-corrected) for ve and vn."""
    X = trend_matrix(g.lon.values, g.lat.values, fault)
    trend = {c: fit_trend(g.lon.values, g.lat.values, g[c].values, fault) for c in ('ve', 'vn')}
    sig = {c: float(np.sqrt(np.sum((g[c].values - trend[c].predict(X)) ** 2) / (len(g) - X.shape[1]))) for c in trend}
    return trend, sig


def _ok_model(x, y, z, model):
    return OrdinaryKriging(np.asarray(x, float), np.asarray(y, float), np.asarray(z, float), variogram_model=model,
                           nlags=OK_NLAGS, weight=True, exact_values=False, coordinates_type='euclidean',
                           verbose=False, enable_plotting=False)


def vario_sse(okm):
    """Squared misfit of the fitted variogram model to the experimental semivariogram."""
    return float(np.sum((okm.variogram_function(okm.variogram_model_parameters, okm.lags) - okm.semivariance) ** 2))


def fit_kriging(lon, lat, z):
    """Ordinary kriging with the candidate variogram model of least SSE."""
    x, y = to_km(lon, lat)
    return min((_ok_model(x, y, z, m) for m in OK_MODELS), key=vario_sse)


def _krige(okm, lon, lat, chunk=5000):
    x, y = (np.atleast_1d(np.asarray(a, float)).ravel() for a in to_km(lon, lat))
    z, ss = [], []
    for s in range(0, len(x), chunk):
        zz, s2 = okm.execute('points', x[s:s + chunk], y[s:s + chunk], backend='vectorized')
        z.append(np.ma.filled(zz, np.nan))
        ss.append(np.ma.filled(s2, np.nan))
    return np.concatenate(z), np.maximum(np.concatenate(ss), 0.0)    # estimate, kriging variance


def ij_variance(forest, X_tr, X_te, chunk=20000):
    """Bias-corrected infinitesimal-jackknife variance of a bagged tree ensemble (Wager et al. 2014, eq. 7)."""
    n, B = len(X_tr), len(forest.estimators_)
    N = np.stack([np.bincount(ix, minlength=n) for ix in forest.estimators_samples_]).astype(float)   # B x n bootstrap counts
    out = np.empty(len(X_te))
    for s in range(0, len(X_te), chunk):
        T = np.stack([t.predict(X_te[s:s + chunk]) for t in forest.estimators_])
        Tc = T - T.mean(0)
        v = (((N - 1).T @ Tc / B) ** 2).sum(0)
        out[s:s + chunk] = np.maximum(v - n / B ** 2 * (Tc ** 2).sum(0), 0.0)
    return out


class Model:
    """Shared trend + residual interpolator fitted to one velocity component.

    method: 'rf' random forest, 'et' extra trees (bootstrap on), 'rk' ordinary kriging (regression kriging).
    Tree features: x, y, signed fault distance, along-strike position (km).
    sigma: trees sqrt(V_IJ + sigma_GNSS^2); kriging sqrt(kriging variance), sigma_GNSS not added.
    """

    def __init__(self, method, fault, lon, lat, y):
        self.method, self.fault = method, fault
        self.trend = fit_trend(lon, lat, y, fault)
        r = y - self.trend.predict(trend_matrix(lon, lat, fault))
        if method == 'rk':
            self.okm = fit_kriging(lon, lat, r)
        else:
            est = RandomForestRegressor(**TREE_KW) if method == 'rf' else ExtraTreesRegressor(**TREE_KW, bootstrap=True)
            self.X = self.features(lon, lat)
            self.forest = est.fit(self.X, r)

    def features(self, lon, lat):
        x, y = to_km(lon, lat)
        return np.column_stack([x, y, self.fault.query(x, y)[1], np.column_stack([x, y]) @ self.fault.strike])

    def predict(self, lon, lat):
        base = self.trend.predict(trend_matrix(lon, lat, self.fault))
        if self.method == 'rk':
            return base + _krige(self.okm, lon, lat)[0]
        return base + self.forest.predict(self.features(lon, lat))

    def sigma(self, lon, lat, sig_gnss):
        if self.method == 'rk':
            return np.sqrt(_krige(self.okm, lon, lat)[1])
        return np.sqrt(ij_variance(self.forest, self.X, self.features(lon, lat)) + np.asarray(sig_gnss, float) ** 2)


def loso(g, method, fault):
    """Leave-one-station-out prediction and raw sigma, shape (n, 2) for (ve, vn); the trend is refitted per fold."""
    n = len(g)
    P, S = np.zeros((n, 2)), np.zeros((n, 2))
    for k in range(n):
        tr, te = np.arange(n) != k, slice(k, k + 1)
        for c, (col, scol) in enumerate((('ve', 'se_f'), ('vn', 'sn_f'))):
            m = Model(method, fault, g.lon.values[tr], g.lat.values[tr], g[col].values[tr])
            P[k, c] = m.predict(g.lon.values[te], g.lat.values[te])[0]
            S[k, c] = m.sigma(g.lon.values[te], g.lat.values[te], g[scol].values[te])[0]
    return P, S


def loso_summary(g, P, S):
    """LOSO table (raw sigma) and the Shen & Liu (2020) calibration factor kappa = median|e|_2D / median sigma_2D."""
    e = P - g[['ve', 'vn']].values
    z = e / S
    tab = pd.DataFrame(dict(rmse=np.sqrt((e ** 2).mean(0)), medAE=np.median(np.abs(e), 0), median_sigma=np.median(S, 0),
                            mean_z=z.mean(0), MSDR=(z ** 2).mean(0), coverage95=100 * (np.abs(z) <= 1.96).mean(0)),
                       index=['Ve', 'Vn']).T
    return tab, float(np.median(np.hypot(*e.T)) / np.median(np.hypot(*S.T)))


def read_par(path):
    """LiCSBAS EQA.dem_par -> (shape, lon, lat) of pixel centres."""
    kv = {}
    for line in open(path):
        if ':' in line:
            k, v = line.split(':', 1)
            kv[k.strip()] = v.split()[0] if v.split() else ''
    w, n = int(kv['width']), int(kv['nlines'])
    lon = float(kv['corner_lon']) + float(kv['post_lon']) * (np.arange(w) + 0.5)
    lat = float(kv['corner_lat']) + float(kv['post_lat']) * (np.arange(n) + 0.5)
    return (n, w), lon, lat


def read_f32(path, shape):
    """Little-endian float32 raster; zeros become NaN."""
    a = np.fromfile(path, dtype='<f4')
    if a.size != shape[0] * shape[1]:
        raise ValueError(f'{path}: size {a.size} does not match {shape}')
    a = a.reshape(shape)
    a[a == 0] = np.nan
    return a


def plate_los(lon, lat, E, N, U, pole, omega):
    """LOS projection of rigid rotation about an Euler pole (pole in deg, omega in deg/Myr) -> mm/yr."""
    R, la, lo = 6371.0, np.radians(lat), np.radians(lon)
    w, pl, pn = np.radians(omega) / 1e6, np.radians(pole[0]), np.radians(pole[1])
    ox, oy, oz = w * np.cos(pl) * np.cos(pn), w * np.cos(pl) * np.sin(pn), w * np.sin(pl)
    rx, ry, rz = R * np.cos(la) * np.cos(lo), R * np.cos(la) * np.sin(lo), R * np.sin(la)
    vx, vy, vz = (oy * rz - oz * ry) * 1e6, (oz * rx - ox * rz) * 1e6, (ox * ry - oy * rx) * 1e6
    ve = -np.sin(lo) * vx + np.cos(lo) * vy
    vn = -np.sin(la) * np.cos(lo) * vx - np.sin(la) * np.sin(lo) * vy + np.cos(la) * vz
    vu = np.cos(la) * np.cos(lo) * vx + np.cos(la) * np.sin(lo) * vy + np.sin(la) * vz
    return E * ve + N * vn + U * vu


def make_grids(geom, g):
    """InSAR cell grid (CFG cell_deg) and strain grid (~CFG strain_spacing_km) over the union of the frames.

    domain: strain nodes inside the GNSS convex hull and the frame overlap; domain_c / hull_c: the same on the cell grid.
    """
    G = SimpleNamespace(cell=CFG['cell_deg'])
    G.lon0 = min(v[1].min() for v in geom.values())
    G.lat0 = max(v[2].max() for v in geom.values())
    lon1, lat1 = max(v[1].max() for v in geom.values()), min(v[2].min() for v in geom.values())
    G.nxc, G.nyc = int(np.ceil((lon1 - G.lon0) / G.cell)), int(np.ceil((G.lat0 - lat1) / G.cell))
    G.lon_c, G.lat_c = G.lon0 + G.cell * (np.arange(G.nxc) + .5), G.lat0 - G.cell * (np.arange(G.nyc) + .5)
    G.LONC, G.LATC = np.meshgrid(G.lon_c, G.lat_c)

    ba = lambda v, f: v[:(len(v) // f) * f].reshape(-1, f).mean(1)          # block average
    bl = {n: (ba(v[1], CFG['ds']), ba(v[2], CFG['ds'])) for n, v in geom.items()}
    G.dx = CFG['ds'] * abs(geom['asc'][1][1] - geom['asc'][1][0])
    l0, l1 = min(b[0].min() for b in bl.values()), max(b[0].max() for b in bl.values())
    a0, a1 = max(b[1].max() for b in bl.values()), min(b[1].min() for b in bl.values())
    nx, ny = int(round((l1 - l0) / G.dx)) + 1, int(round((a0 - a1) / G.dx)) + 1
    G.S = max(1, int(round(CFG['strain_spacing_km'] / (G.dx * KM))))
    G.nyp, G.nxp = ny // G.S, nx // G.S
    G.lon_p, G.lat_p = ba(l0 + G.dx * np.arange(nx), G.S)[:G.nxp], ba(a0 - G.dx * np.arange(ny), G.S)[:G.nyp]
    G.LONP, G.LATP = np.meshgrid(G.lon_p, G.lat_p)
    G.XP, G.YP = to_km(G.LONP, G.LATP)

    hull = Delaunay(np.column_stack([g.x, g.y]))
    box = (max(b[0].min() for b in bl.values()), min(b[0].max() for b in bl.values()),
           max(b[1].min() for b in bl.values()), min(b[1].max() for b in bl.values()))
    in_box = lambda lo, la: (lo >= box[0]) & (lo <= box[1]) & (la >= box[2]) & (la <= box[3])
    G.domain = (hull.find_simplex(np.column_stack([G.XP.ravel(), G.YP.ravel()])) >= 0).reshape(G.LONP.shape) & in_box(G.LONP, G.LATP)
    xc, yc = to_km(G.LONC, G.LATC)
    G.hull_c = (hull.find_simplex(np.column_stack([xc.ravel(), yc.ravel()])) >= 0).reshape(G.LONC.shape)
    G.domain_c = G.hull_c & in_box(G.LONC, G.LATC)
    return G


def cell_rc(G, lon, lat):
    """Row and column of the InSAR cell containing each point."""
    return (np.clip(np.floor((G.lat0 - np.asarray(lat)) / G.cell).astype(int), 0, G.nyc - 1),
            np.clip(np.floor((np.asarray(lon) - G.lon0) / G.cell).astype(int), 0, G.nxc - 1))


def bin_track(folder, vel_file, geom, G):
    """Average one track's LOS velocity in cells (1/sigma^2 weights) after a MAD outlier cut; remove plate rotation.

    Returns dict: los, sig (mean pixel sigma, not divided by sqrt(n)), E, N, U (unit LOS vector), npx, lonm, latm.
    """
    shape, lon, lat = geom
    vel, sig = read_f32(folder / vel_file, shape), read_f32(folder / 'vstd', shape)
    ok = np.isfinite(vel) & np.isfinite(sig) & (sig > 0)          # empty vstd = pixel masked by LiCSBAS
    med = np.median(vel[ok])
    ok &= np.abs(vel - med) <= CFG['mad_k'] * 1.4826 * np.median(np.abs(vel[ok] - med))
    r, c = np.nonzero(ok)
    sg = sig[r, c]
    cr, cc = cell_rc(G, lon[c], lat[r])
    k, nc = cr * G.nxc + cc, G.nyc * G.nxc
    w = 1 / sg ** 2
    sw, npx = np.bincount(k, w, nc), np.bincount(k, minlength=nc)
    good = npx >= CFG['cell_min_px']
    wmean = lambda a: np.where(good, np.bincount(k, w * a, nc) / np.where(sw > 0, sw, np.nan), np.nan).reshape(G.nyc, G.nxc)
    enu = [wmean(np.nan_to_num(read_f32(folder / f'{q}.geo', shape)[r, c])) for q in 'ENU']
    nrm = np.sqrt(sum(e ** 2 for e in enu))
    E, N, U = (e / nrm for e in enu)
    los = wmean(vel[r, c])
    pr = plate_los(G.LONC, G.LATC, E, N, U, CFG['pole'], CFG['omega'])
    los = los - (pr - np.nanmean(pr))
    v = np.isfinite(los)
    print(f'{folder.name}/{vel_file}: {len(r):,} pixels after QC -> {v.sum():,} cells')
    return dict(los=los, sig=wmean(sg), E=E, N=N, U=U, npx=npx.reshape(G.nyc, G.nxc),
                lonm=G.LONC[v].mean(), latm=G.LATC[v].mean())


def scale_insar_sigma(tracks, g, G):
    """Scale each track's sigma by the RMS of (LOS - GNSS LOS - mean) / sigma at station cells (Shen & Liu 2025).

    GNSS LOS assumes Vu = 0. Tracks with < CFG scale_min_n stations take the mean factor of the others.
    Adds 'sig_s' to each track; returns factors and the station comparison table.
    """
    sr, sc = cell_rc(G, g.lon.values, g.lat.values)
    scale, rows = {}, []
    for name, t in tracks.items():
        los, E, N, sg = (t[q][sr, sc] for q in ('los', 'E', 'N', 'sig'))
        glos = E * g.ve.values + N * g.vn.values
        d, ok = los - glos, np.isfinite(los - glos)
        rows.append(pd.DataFrame(dict(track=name, site=g.site, insar=los, gnss_los=glos, resid=d, sigma=sg))[ok])
        if ok.sum() >= CFG['scale_min_n']:
            scale[name] = float(np.sqrt(np.mean(((d[ok] - d[ok].mean()) / sg[ok]) ** 2)))
    for name, t in tracks.items():
        scale.setdefault(name, float(np.mean(list(scale.values()))) if scale else 1.0)
        t['sig_s'] = np.maximum(t['sig'] * scale[name], CFG['insar_sigma_floor'])
    return scale, pd.concat(rows, ignore_index=True)


def fit_ramps(tracks, g, G, fault, trend, trend_sig):
    """Joint offset + E/N ramp per track (mm/yr, mm/yr/deg about the track's mean position), as in gic3dv.f.

    Unknowns: (Ve, Vn, Vu) at tie cells + 3 ramp terms per track. Tie cells: cells holding a station
    (Ve, Vn = station velocity) and one cell per CFG decim block with >= CFG tie_min_tracks tracks
    (Ve, Vn = shared trend, sigma = trend residual scatter). Vu prior N(0, CFG vu_prior_sigma).
    Adds 'ramp' and 'los_c' (ramp-corrected LOS) to each track.
    """
    names = list(tracks)
    nt, p = len(names), 3
    ntr = sum(np.isfinite(tracks[n]['los']).astype(int) for n in names).ravel()
    lonc, latc = G.LONC.ravel(), G.LATC.ravel()
    sr, sc = cell_rc(G, g.lon.values, g.lat.values)
    st_cell = sr * G.nxc + sc
    tie_st = [k for k in np.unique(st_cell) if ntr[k] >= 1]

    q = CFG['decim']
    rr, cc = np.divmod(np.arange(G.nyc * G.nxc), G.nxc)
    blk = (rr // q) * (G.nxc // q + 1) + cc // q
    dist = np.hypot(rr % q - (q - 1) / 2, cc % q - (q - 1) / 2)
    ci = np.flatnonzero(ntr >= CFG['tie_min_tracks'])
    o = np.lexsort((dist[ci], blk[ci]))
    tie_dec = np.setdiff1d(ci[o][np.r_[True, np.diff(blk[ci][o]) != 0]] if len(ci) else ci, tie_st)
    vt = {c: trend[c].predict(trend_matrix(lonc[tie_dec], latc[tie_dec], fault)) for c in ('ve', 'vn')}

    K = list(tie_st) + list(tie_dec)
    nV = 3 * len(K)
    rows, y, s, lab = [], [], [], []

    def add(cols, vals, obs, sig, tag=None):
        rw = np.zeros(nV + p * nt)
        rw[cols] = vals
        rows.append(rw); y.append(obs); s.append(sig); lab.append(tag)

    for i, k in enumerate(K):
        if i < len(tie_st):
            sites = np.flatnonzero(st_cell == k)
            for j in sites:
                add([3 * i], [1], g.ve[j], g.se_f[j])
                add([3 * i + 1], [1], g.vn[j], g.sn_f[j])
            kind = '/'.join(g.site.values[sites])
        else:
            m = i - len(tie_st)
            add([3 * i], [1], vt['ve'][m], trend_sig['ve'])
            add([3 * i + 1], [1], vt['vn'][m], trend_sig['vn'])
            kind = 'trend'
        add([3 * i + 2], [1], 0.0, CFG['vu_prior_sigma'])
        for j, n in enumerate(names):
            t = tracks[n]
            obs = t['los'].ravel()[k]
            if np.isfinite(obs):
                add([3 * i, 3 * i + 1, 3 * i + 2] + list(nV + p * j + np.arange(p)),
                    [t['E'].ravel()[k], t['N'].ravel()[k], t['U'].ravel()[k], 1.0, lonc[k] - t['lonm'], latc[k] - t['latm']],
                    obs, t['sig_s'].ravel()[k], (n, kind, k))
    A, y, s = np.array(rows), np.array(y), np.array(s)
    Aw, yw = A / s[:, None], y / s
    sol = np.linalg.lstsq(Aw, yw, rcond=None)[0]
    cov = np.linalg.pinv(Aw.T @ Aw)
    z = yw - Aw @ sol
    dof = max(len(y) - np.linalg.matrix_rank(Aw), 1)
    R, R_sd = sol[nV:].reshape(nt, p), np.sqrt(np.diag(cov)[nV:]).reshape(nt, p)

    li = [i for i, l in enumerate(lab) if l]
    tie_res = pd.DataFrame(dict(track=[lab[i][0] for i in li], tie=[lab[i][1] for i in li],
                                lon=lonc[[lab[i][2] for i in li]], lat=latc[[lab[i][2] for i in li]], los=y[li], z=z[li]))
    info = dict(n_tie_station=len(tie_st), n_tie_decim=len(tie_dec), n_obs=len(y), chi2_red=float(z @ z / dof),
                los_rows=tie_res.track.value_counts().to_dict())
    for j, n in enumerate(names):
        t = tracks[n]
        t['ramp'] = R[j, 0] + R[j, 1] * (G.LONC - t['lonm']) + R[j, 2] * (G.LATC - t['latm'])
        t['los_c'] = t['los'] - t['ramp']
    table = pd.DataFrame({'offset': R[:, 0], 'sd offset': R_sd[:, 0], 'ramp E (/deg)': R[:, 1], 'sd E': R_sd[:, 1],
                          'ramp N (/deg)': R[:, 2], 'sd N': R_sd[:, 2]}, index=names)
    return dict(R=R, R_sd=R_sd, table=table, tie_res=tie_res, info=info, tie_decim=np.asarray(tie_dec, int))


def interp_sigma(models, sig_k, g, lon, lat, near):
    """Calibrated interpolation sigma of (ve, vn) with the GNSS floor; near = index of the nearest station."""
    return [np.maximum(models[c].sigma(lon, lat, g[s].values[near]) * sig_k, CFG['gnss_sigma_floor'])
            for c, s in (('ve', 'se_f'), ('vn', 'sn_f'))]


def solve_cells(tracks, G, g, models, sig_k):
    """WLS (Ve, Vn, Vu) in every cell with LOS: rows = ramp-corrected LOS of each track + interpolated Ve, Vn.

    InSAR sigma is scaled (never shrunk) until the median chi2 of two-track cells (1 dof) equals CHI2_TARGET.
    R_sigma = horizontal sigma after / before adding InSAR (Shen & Liu 2025).
    """
    names = list(tracks)
    nt = len(names)
    ntr = sum(np.isfinite(tracks[n]['los']).astype(int) for n in names)
    C = SimpleNamespace(kc=np.flatnonzero(ntr.ravel() >= 1))
    C.lon, C.lat = G.LONC.ravel()[C.kc], G.LATC.ravel()[C.kc]
    _, near = cKDTree(np.column_stack([g.x, g.y])).query(np.column_stack(to_km(C.lon, C.lat)))
    C.pr = {c: models[c].predict(C.lon, C.lat) for c in ('ve', 'vn')}
    C.sg = interp_sigma(models, sig_k, g, C.lon, C.lat, near)

    nr, n = nt + 2, len(C.kc)
    Gm, dv, wv = np.zeros((n, nr, 3)), np.zeros((n, nr)), np.zeros((n, nr))
    for j, name in enumerate(names):
        t = tracks[name]
        los, sig = t['los_c'].ravel()[C.kc], t['sig_s'].ravel()[C.kc]
        ok = np.isfinite(los) & np.isfinite(sig)
        Gm[ok, j] = np.column_stack([t[q].ravel()[C.kc][ok] for q in 'ENU'])
        dv[ok, j], wv[ok, j] = los[ok], 1 / sig[ok] ** 2
    Gm[:, nt, 0] = Gm[:, nt + 1, 1] = 1
    dv[:, nt], dv[:, nt + 1] = C.pr['ve'], C.pr['vn']
    wv[:, nt], wv[:, nt + 1] = 1 / C.sg[0] ** 2, 1 / C.sg[1] ** 2

    def wls():
        cov = np.linalg.inv(np.einsum('kri,kr,krj->kij', Gm, wv, Gm))
        sol = np.einsum('kij,kj->ki', cov, np.einsum('kri,kr,kr->ki', Gm, wv, dv))
        return cov, sol, (wv * (dv - np.einsum('kri,ki->kr', Gm, sol)) ** 2).sum(1)

    cov, sol, chi2 = wls()
    two = (wv[:, :nt] > 0).sum(1) >= 2
    C.chi2_med0, C.k_chi2 = float(np.nanmedian(chi2[two])), 1.0
    for _ in range(30):                                   # iterate: the GNSS rows are not scaled
        f = np.sqrt(np.nanmedian(chi2[two]) / CHI2_TARGET)
        if not np.isfinite(f) or f <= 1.001:
            break
        C.k_chi2 *= f
        wv[:, :nt] /= f ** 2
        cov, sol, chi2 = wls()
    C.chi2_med1 = float(np.nanmedian(chi2[two]))
    C.cov, C.sol, C.chi2, C.sd = cov, sol, chi2, np.sqrt(np.einsum('kii->ki', cov))
    C.good = np.isfinite(sol).all(1)
    C.ntrack = (wv[:, :nt] > 0).sum(1)
    C.r_sigma = np.hypot(C.sd[:, 0], C.sd[:, 1]) / np.hypot(*C.sg)
    return C


def to_cell(C, G, v):
    """Per-cell vector -> 2-D cell grid (NaN where no solution)."""
    a = np.full(G.LONC.size, np.nan)
    a[C.kc[C.good]] = v[C.good]
    return a.reshape(G.LONC.shape)


def strain_grid_velocity(C, G, g, models):
    """Ve, Vn on the strain grid = interpolation + mean InSAR adjustment of the cells in each block; Vu = mean cell Vu."""
    ix = np.abs(C.lon[:, None] - G.lon_p[None, :]).argmin(1)
    iy = np.abs(C.lat[:, None] - G.lat_p[None, :]).argmin(1)
    inb = (np.abs(C.lon - G.lon_p[ix]) <= G.S * G.dx / 2) & (np.abs(C.lat - G.lat_p[iy]) <= G.S * G.dx / 2)
    blk, use, nb = iy * G.nxp + ix, C.good & inb, G.nyp * G.nxp
    cnt = np.bincount(blk[use], minlength=nb)
    full = cnt >= CFG['adj_min_px']
    bmean = lambda w, fill: np.where(full, np.bincount(blk[use], weights=w[use], minlength=nb) / np.maximum(cnt, 1), fill).reshape(G.nyp, G.nxp)
    adj = {c: bmean(C.sol[:, k] - C.pr[c], 0.0) for k, c in enumerate(('ve', 'vn'))}
    interp = {c: models[c].predict(G.LONP.ravel(), G.LATP.ravel()).reshape(G.nyp, G.nxp) for c in ('ve', 'vn')}
    _, near = cKDTree(np.column_stack([g.x, g.y])).query(np.column_stack([G.XP.ravel(), G.YP.ravel()]))
    return SimpleNamespace(
        Ve=interp['ve'] + adj['ve'], Vn=interp['vn'] + adj['vn'], Vu=bmean(C.sol[:, 2], np.nan), interp=interp,
        adj_rms=float(np.sqrt(np.mean(np.concatenate([adj['ve'][G.domain], adj['vn'][G.domain]]) ** 2))),
        n_adjusted=int(full.sum()),
        sigN=models['vn'].sigma(G.LONP.ravel(), G.LATP.ravel(), g.sn_f.values[near]).reshape(G.nyp, G.nxp))   # raw sigma Vn


def interpolated_sigma(C, G, g, models, sig_k):
    """Calibrated interpolation sigma of Ve, Vn on every cell inside the GNSS hull (before adding InSAR)."""
    h = G.hull_c.ravel()
    lon, lat = G.LONC.ravel()[h], G.LATC.ravel()[h]
    _, near = cKDTree(np.column_stack([g.x, g.y])).query(np.column_stack(to_km(lon, lat)))
    out = {}
    for name, v in zip(('ve', 'vn'), interp_sigma(models, sig_k, g, lon, lat, near)):
        a = np.full(h.size, np.nan)
        a[h] = v
        out[name] = a.reshape(G.LONC.shape)
    return out


def vu_surface(C, G, method, fault, out_k=5.0, d_max_km=10.0, block_km=20.0, folds=5):
    """Interpolated Vu on cells within d_max_km of data, trained on cell Vu after a robust outlier cut.

    Outliers: |Vu - local median within d_max_km| or |Vu - global median| > out_k * MAD.
    Its sigma is calibrated by spatial block cross-validation (kappa = median|e| / median sigma).
    """
    vu, lon, lat, su = C.sol[C.good, 2], C.lon[C.good], C.lat[C.good], C.sd[C.good, 2]
    P = np.column_stack(to_km(lon, lat))
    r_loc = vu - np.array([np.median(vu[i]) for i in cKDTree(P).query_ball_point(P, d_max_km)])
    r_glb = vu - np.median(vu)
    rmad = lambda r: 1.4826 * np.median(np.abs(r))
    keep = (np.abs(r_loc) <= out_k * rmad(r_loc)) & (np.abs(r_glb) <= out_k * rmad(r_glb))
    vu, lon, lat, su = vu[keep], lon[keep], lat[keep], su[keep]

    xc, yc = to_km(G.LONC, G.LATC)
    Q = np.column_stack([xc.ravel(), yc.ravel()])
    show = G.domain_c & (cKDTree(np.column_stack(to_km(lon, lat))).query(Q)[0].reshape(G.LONC.shape) <= d_max_km)
    model = Model(method, fault, lon, lat, vu)
    V = SimpleNamespace(keep=keep, show=show, vu=np.full(G.LONC.shape, np.nan), sig=np.full(G.LONC.shape, np.nan))
    V.vu[show] = model.predict(G.LONC[show], G.LATC[show])

    bx, by = to_km(lon, lat)
    blk = np.floor(np.asarray(bx) / block_km).astype(int) * 7919 + np.floor(np.asarray(by) / block_km).astype(int)
    ub = np.random.default_rng(0).permutation(np.unique(blk))
    fold = dict(zip(ub, np.arange(len(ub)) % folds))
    fold = np.array([fold[b] for b in blk])
    e, s = np.empty_like(vu), np.empty_like(vu)
    for k in range(folds):
        te, tr = fold == k, fold != k
        m = Model(method, fault, lon[tr], lat[tr], vu[tr])
        e[te] = m.predict(lon[te], lat[te]) - vu[te]
        s[te] = m.sigma(lon[te], lat[te], su[te])
    V.kappa = float(np.median(np.abs(e)) / np.median(s))
    V.cv_rmse = float(np.sqrt(np.mean(e ** 2)))
    _, near = cKDTree(np.column_stack(to_km(lon, lat))).query(Q[show.ravel()])
    V.sig[show] = model.sigma(G.LONC[show], G.LATC[show], su[near]) * V.kappa
    return V


def strain_field(ve, vn, mask, XP, YP):
    """Strain rate from a local weighted affine fit (neighbours within CFG strain_radius_km).

    Returns dict of 2-D arrays (nanostrain/yr): exx, eyy, exy, rot (positive anticlockwise), dil, tau (max shear), i2.
    """
    sel = np.flatnonzero(mask.ravel())
    P = np.column_stack([XP.ravel()[sel], YP.ravel()[sel]])
    V = np.column_stack([ve.ravel()[sel], vn.ravel()[sel]])
    k = min(40, len(P))
    d, nb = cKDTree(P).query(P, k=k)
    w = (d <= CFG['strain_radius_km']).astype(float)
    X = np.concatenate([np.ones((len(P), k, 1)), P[nb] - P[:, None, :]], -1)
    A = np.einsum('nki,nk,nkj->nij', X, w, X)
    B = np.einsum('nki,nk,nkc->nic', X, w, V[nb])
    ok = (w.sum(1) >= CFG['strain_min_neigh']) & (np.linalg.matrix_rank(A) == 3)
    cf = np.linalg.pinv(A) @ B
    comp = dict(exx=cf[:, 1, 0] * 1e3, eyy=cf[:, 2, 1] * 1e3,
                exy=0.5 * (cf[:, 2, 0] + cf[:, 1, 1]) * 1e3, rot=0.5 * (cf[:, 1, 1] - cf[:, 2, 0]) * 1e3)
    out = {}
    for name, v in comp.items():
        a = np.full(mask.size, np.nan)
        a[sel[ok]] = v[ok]
        out[name] = a.reshape(mask.shape)
    out['dil'] = out['exx'] + out['eyy']
    out['tau'] = np.sqrt(out['exy'] ** 2 + ((out['exx'] - out['eyy']) / 2) ** 2)
    out['i2'] = np.sqrt(out['exx'] ** 2 + out['eyy'] ** 2 + 2 * out['exy'] ** 2)
    return out


def truth_velocity(lon, lat, fault, x0, slip=12.0, D=15.0, bg=30.0, L=100.0):
    """Synthetic field: screw dislocation (slip mm/yr, locking depth D km) + east-decaying regional gradient."""
    x, y = to_km(lon, lat)
    _, sd, t = fault.query(x, y)
    vp = slip / np.pi * np.arctan(sd / D)
    return vp * t[:, 0], vp * t[:, 1] + bg * np.exp(-(x - x0) / L)


def synthetic_test(g, G, method, fault_lines):
    """Interpolate a known field sampled at the stations (+ noise of station sigma) and score velocity and strain.

    The interpolator's fault is shifted by CFG synth_offsets_km to test a mislocated fault.
    """
    fault = Polyline(fault_lines)
    x0 = g.x.min()
    tv = [a.reshape(G.nyp, G.nxp) for a in truth_velocity(G.LONP.ravel(), G.LATP.ravel(), fault, x0)]
    st_true = strain_field(*tv, G.domain, G.XP, G.YP)
    sve, svn = truth_velocity(g.lon.values, g.lat.values, fault, x0)
    rows, maps = [], {}
    for off in CFG['synth_offsets_km']:
        f_off = shifted_fault(fault_lines, off)
        for seed in range(CFG['synth_seeds']):
            rng = np.random.default_rng(seed)
            ys = (sve + rng.normal(0, g.se.values), svn + rng.normal(0, g.sn.values))
            pe, pn = (Model(method, f_off, g.lon.values, g.lat.values, y).predict(G.LONP.ravel(), G.LATP.ravel()).reshape(G.nyp, G.nxp) for y in ys)
            s = strain_field(pe, pn, G.domain, G.XP, G.YP)
            rows.append(dict(fault_offset_km=off, seed=seed,
                             rmse_V=np.sqrt(np.nanmean(np.concatenate([(pe - tv[0])[G.domain], (pn - tv[1])[G.domain]]) ** 2)),
                             rmse_dil=np.sqrt(np.nanmean((s['dil'] - st_true['dil']) ** 2)),
                             rmse_tau=np.sqrt(np.nanmean((s['tau'] - st_true['tau']) ** 2))))
            if seed == 0:
                maps[f'dil_off{off}'], maps[f'tau_off{off}'] = s['dil'], s['tau']
    return pd.DataFrame(rows), st_true, maps
