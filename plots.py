"""Figures (300 dpi, no titles, panel letters). Each function saves one PNG and returns the figure."""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pygmt
import xarray as xr
from scipy.spatial.distance import cdist

import gnss_insar as gi

os.environ['PATH'] = os.path.join(sys.prefix, 'bin') + os.pathsep + os.environ['PATH']   # GMT finds the env's ghostscript
REGION = [100, 102.9, -2.4, 0.5]
SIG_VMAX = 10.0                                  # mm/yr, common colour scale of all sigma maps
ARROW_STEP, ARROW_SCALE, REF_MM = 2, 0.04, 20    # arrow every 2 strain nodes, cm per mm/yr, reference arrow
PANEL_ROW = {'AI_RF': 0, 'AI_ET': 1, 'STAT_RK': 2}  # row in the combined RF/ET/RK figures (letters continue)


def _grid(a, lon, lat):
    o = np.argsort(lat)
    return xr.DataArray(np.asarray(a, float)[o], coords=dict(lat=lat[o], lon=lon), dims=('lat', 'lon'))


def _base(fig, frame, coast_pen='0.3p,gray40', projection='M?'):
    fig.basemap(region=REGION, projection=projection, frame=frame)
    fig.coast(land='gray92', water='lightblue', shorelines=coast_pen, resolution='h')


def _lines(fig, lines, pen):
    for ln in lines:
        fig.plot(x=ln[:, 0], y=ln[:, 1], pen=pen)


def insar_los(tracks, G, g, fault_lines, tie_cells, path):
    """Ramp-corrected LOS per cell: A ascending, B descending; tie cells (red squares), GNSS (triangles)."""
    fig = pygmt.Figure()
    with pygmt.config(FONT_ANNOT_PRIMARY='7p', FONT_LABEL='8p', MAP_FRAME_TYPE='plain', FORMAT_GEO_MAP='ddd:mmF',
                      MAP_TICK_LENGTH_PRIMARY='0.1c', FORMAT_FLOAT_MAP='%g'):
        pygmt.makecpt(cmap='vik', series=[-20, 20], background=True)
        for j, (name, label) in enumerate((('asc', 'Ascending'), ('desc', 'Descending'))):
            if j:
                fig.shift_origin(xshift='9.4c')
            _base(fig, ['WSen' if j == 0 else 'wSen', 'xa30mf10m', 'ya30mf10m'], '0.25p,gray40', 'M9c')
            fig.grdimage(_grid(tracks[name]['los_c'], G.lon_c, G.lat_c), cmap=True, nan_transparent=True)
            fig.coast(shorelines='0.25p,gray40', resolution='h')
            _lines(fig, fault_lines, '0.8p,black')
            if len(tie_cells):
                fig.plot(x=G.LONC.ravel()[tie_cells], y=G.LATC.ravel()[tie_cells], style='s0.16c', pen='0.6p,red3')
            fig.plot(x=g.lon, y=g.lat, style='t0.2c', fill='white', pen='0.5p,black')
            fig.text(position='TL', text=f"{'AB'[j]}  {label}", offset='0.12c/-0.12c', font='8p,Helvetica-Bold', fill='white', pen='0.3p,gray40')
        fig.colorbar(position='JBC+o-4.7c/0.8c+w8c/0.25c+h+e', frame=['xa5f2.5+lRamp-corrected LOS velocity (mm/yr)'])
    fig.savefig(path, dpi=300)
    return fig


def loso(g, P, S, kappa, tag, path):
    """LOSO prediction vs GNSS with 95% calibrated error bars."""
    row = PANEL_ROW.get(tag, 0)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for c, (a, col) in enumerate(zip(ax, ('Ve', 'Vn'))):
        obs = g[col.lower()]
        a.errorbar(obs, P[:, c], yerr=1.96 * S[:, c] * kappa, fmt='o', mfc='C0', mec='k', ecolor='C0', elinewidth=.8, capsize=2)
        lim = [obs.min() - 3, obs.max() + 3]
        a.plot(lim, lim, 'k--', lw=.8)
        a.set_xlabel(f'GNSS {col} (mm/yr)')
        a.set_ylabel(f'LOSO-predicted {col} (mm/yr)')
        a.text(0.03, 0.97, 'ABCDEF'[2 * row + c], transform=a.transAxes, ha='left', va='top', fontsize=11, fontweight='bold')
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    return fig


def semivariogram(g, fault, path):
    """Experimental semivariogram of the Ve, Vn trend residuals with the candidate models; returns the fit table."""
    pts = np.column_stack([g.x, g.y])
    iu = np.triu_indices(len(g), 1)
    h = cdist(pts, pts)[iu]
    hh = np.linspace(0, h.max(), 300)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.3))
    rows = []
    for a, c in zip(ax, ('ve', 'vn')):
        r = g[c].values - gi.fit_trend(g.lon.values, g.lat.values, g[c].values, fault).predict(gi.trend_matrix(g.lon.values, g.lat.values, fault))
        x, y = gi.to_km(g.lon.values, g.lat.values)
        fits = {m: gi._ok_model(x, y, r, m) for m in gi.OK_MODELS}
        best = min(fits, key=lambda m: gi.vario_sse(fits[m]))
        gam = 0.5 * (r[:, None] - r[None, :])[iu] ** 2
        a.scatter(h, gam, s=5, c='0.8', label='semivariogram cloud (station pairs)')
        a.plot(fits[best].lags, fits[best].semivariance, 'ko', ms=6, label=f'experimental ({gi.OK_NLAGS} lags)')
        for m, okm in fits.items():
            p = okm.variogram_model_parameters
            a.plot(hh, okm.variogram_function(p, hh), lw=2.4 if m == best else 1.1, ls='-' if m == best else '--',
                   label=m + (' (selected)' if m == best else ''))
            rows.append(dict(component=c.upper(), model=m, selected=m == best, partial_sill=p[0], range_km=p[1], nugget=p[2],
                             sill=p[0] + p[2], SSE=gi.vario_sse(okm)))
        a.set_ylim(0, np.percentile(gam, 97) * 1.1)
        a.set_xlabel('Lag distance h (km)')
        a.set_ylabel(f'Semivariance of {c[0].upper()}{c[1:]} trend residual (mm/yr)$^2$')
        a.text(0.03, 0.97, 'AB'[('ve', 'vn').index(c)], transform=a.transAxes, ha='left', va='top', fontsize=11, fontweight='bold')
        a.legend(fontsize=7, loc='upper right', framealpha=0.95)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    return fig, pd.DataFrame(rows).set_index(['component', 'model'])


def velocity_arrows(g, G, Ve, Vn):
    """Arrow tables (lon, lat, ve, vn, se, sn, corr) for the integrated grid and for GNSS inside REGION."""
    sub = np.zeros_like(G.domain)
    sub[::ARROW_STEP, ::ARROW_STEP] = True
    sub &= G.domain
    grid = pd.DataFrame(dict(lon=G.LONP[sub], lat=G.LATP[sub], ve=Ve[sub], vn=Vn[sub], se=0., sn=0., corr=0.))
    gnss = g[['lon', 'lat', 've', 'vn', 'se', 'sn']].assign(corr=0.)
    return grid, gnss[gnss.lon.between(*REGION[:2]) & gnss.lat.between(*REGION[2:])]


def vu_map(vu, G, arrows, fault_lines, path, extend=False):
    """Vu (colour, cells) + integrated Ve/Vn (black arrows) + GNSS with 95% ellipses (orange). Colour scale = p98 of |Vu|."""
    v_grid, v_gnss = arrows
    vlim = float(max(np.ceil(np.nanpercentile(np.abs(vu), 98)), 1))
    ref = pd.DataFrame(dict(lon=[REGION[0] + 0.12], lat=[REGION[2] + 0.12], ve=[REF_MM], vn=[0.], se=[0.], sn=[0.], corr=[0.]))
    fig = pygmt.Figure()
    with pygmt.config(FONT_ANNOT_PRIMARY='9p', FONT_LABEL='10p', MAP_FRAME_TYPE='plain'):
        pygmt.makecpt(cmap='vik', series=[-vlim, vlim], background=extend)
        _base(fig, ['WSne', 'xa1f0.5', 'ya1f0.5'], '0.4p,gray40', 'M14c')
        fig.grdimage(_grid(vu, G.lon_c, G.lat_c), cmap=True, nan_transparent=True)
        fig.coast(shorelines='0.4p,gray40', resolution='h')
        _lines(fig, fault_lines, '1.2p,red3')
        fig.velo(data=v_grid, spec=f'e{ARROW_SCALE}/0/0', vector='0.25c+p0.6p+e+gblack', pen='0.6p,black')
        fig.velo(data=v_gnss, spec=f'e{ARROW_SCALE}/0.95/0', vector='0.3c+p0.8p+e+gorange', pen='0.8p,orange', uncertaintyfill='orange@60')
        fig.plot(x=v_gnss.lon, y=v_gnss.lat, style='t0.25c', fill='orange', pen='0.4p,black')
        fig.velo(data=ref, spec=f'e{ARROW_SCALE}/0/0', vector='0.25c+p0.6p+e+gblack', pen='0.6p,black')
        fig.text(x=REGION[0] + 0.12, y=REGION[2] + 0.23, text=f'{REF_MM} mm/yr', justify='LM', font='9p')
        fig.colorbar(frame=['xa+lVu (mm/yr)'], position='JMR+o0.6c/0c+w8c/0.35c' + ('+e' if extend else ''))
    fig.savefig(path, dpi=300)
    return fig


def sigma_maps(panels, G, g, fault_lines, path):
    """2 x 3 sigma maps; panels = [(label, cell array)] in reading order."""
    fig = pygmt.Figure()
    with pygmt.config(FONT_ANNOT_PRIMARY='8p', FONT_LABEL='10p', MAP_FRAME_TYPE='plain'):
        pygmt.makecpt(cmap='lajolla', series=[0, SIG_VMAX])
        with fig.subplot(nrows=2, ncols=3, figsize=('31c', '22c'), margins=['0.5c', '0.6c'], frame=['WSne', 'xa1f0.5', 'ya1f0.5']):
            for k, (label, a) in enumerate(panels):
                with fig.set_panel(panel=k):
                    _base(fig, True)
                    fig.grdimage(_grid(a, G.lon_c, G.lat_c), cmap=True, nan_transparent=True)
                    fig.coast(shorelines='0.3p,gray40', resolution='h')
                    _lines(fig, fault_lines, '0.9p,dodgerblue3')
                    fig.plot(x=g.lon, y=g.lat, style='t0.22c', fill='white', pen='0.5p,black')
                    fig.text(position='TL', text=f"{'ABCDEF'[k]}  {label}", offset='0.15c/-0.15c', font='10p,Helvetica-Bold', fill='white', pen='0.3p,gray40')
        fig.colorbar(frame=['xa2f1+l1σ uncertainty (mm/yr)'], position='JBC+o0c/1.1c+w12c/0.35c+h+ef')
    fig.savefig(path, dpi=300)
    return fig


def shen_maps(sig_h, sig_u, r_sigma, G, g, fault_lines, path):
    """A sigma_H, B sigma_U (common sigma scale), C R_sigma (data range), Shen & Liu (2025) style."""
    rs = r_sigma[np.isfinite(r_sigma)]
    rs_lim = [float(rs.min()), float(rs.max())]
    if rs_lim[1] - rs_lim[0] < 1e-4:
        rs_lim = [rs_lim[0] - 1e-4, rs_lim[1] + 1e-4]
    panels = [('A  σH', sig_h, [0, SIG_VMAX], 'xa2f1+lσH (mm/yr)', '+ef'),
              ('B  σU', sig_u, [0, SIG_VMAX], 'xa2f1+lσU (mm/yr)', '+ef'),
              ('C  Rσ', r_sigma, rs_lim, 'af+lRσ', '')]
    fig = pygmt.Figure()
    with pygmt.config(FONT_ANNOT_PRIMARY='8p', FONT_LABEL='9p', MAP_FRAME_TYPE='plain'):
        with fig.subplot(nrows=1, ncols=3, figsize=('31c', '10.5c'), margins=['0.5c', '0.3c'], frame=['WSne', 'xa1f0.5', 'ya1f0.5']):
            for k, (label, a, series, cb, ext) in enumerate(panels):
                with fig.set_panel(panel=k):
                    _base(fig, True)
                    pygmt.makecpt(cmap='lajolla', series=series)
                    fig.grdimage(_grid(a, G.lon_c, G.lat_c), cmap=True, nan_transparent=True)
                    fig.coast(shorelines='0.3p,gray40', resolution='h')
                    _lines(fig, fault_lines, '0.9p,dodgerblue3')
                    fig.plot(x=g.lon, y=g.lat, style='t0.22c', fill='white', pen='0.5p,black')
                    fig.text(position='TL', text=label, offset='0.15c/-0.15c', font='10p,Helvetica-Bold', fill='white', pen='0.3p,gray40')
                    fig.colorbar(frame=[cb], position=f'JBC+o0c/0.9c+w7c/0.3c+h{ext}')
    fig.savefig(path, dpi=300)
    return fig


def _nice(v):
    """Smallest 'nice' number (1, 1.5, 2, 2.5, 3, 4, 5, 6, 8 x 10^n) >= v."""
    p = 10 ** np.floor(np.log10(v))
    return float(p * next(s for s in (1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10) if s * p >= v))


def _strain_arms(x, y, e, ang, e_ref, l_ref, cm_per_deg):
    """Two arrows per principal axis: extension points out of the centre, contraction into it. Columns: x, y, angle, length (cm)."""
    L = np.abs(e) / e_ref * l_ref
    out = {'ext': [], 'con': []}
    for a in (ang, ang + 180):
        ar = np.radians(a)
        dx, dy = L * np.cos(ar) / cm_per_deg, L * np.sin(ar) / cm_per_deg
        ex = e > 0
        out['ext'].append(np.column_stack([x[ex], y[ex], a[ex], L[ex]]))
        out['con'].append(np.column_stack([x[~ex] + dx[~ex], y[~ex] + dy[~ex], a[~ex] + 180, L[~ex]]))
    return {k: np.vstack(v) for k, v in out.items()}


def strain_map(strain, lon_p, lat_p, g, fault_lines, tag, path, dil_lim=120, tau_lim=100, e_ref=100, width=9.0):
    """Dilatation, maximum shear and principal strain-rate crosses (red contraction, blue extension), nanostrain/yr."""
    row = PANEL_ROW.get(tag, 0)
    o = np.argsort(lat_p)
    region_s = [np.ceil(lon_p.min() * 100) / 100, np.floor(lon_p.max() * 100) / 100,
                np.ceil(lat_p.min() * 100) / 100, np.floor(lat_p.max() * 100) / 100]
    smooth = lambda a: pygmt.grdsample(grid=xr.DataArray(np.asarray(a, float)[o], coords=dict(lat=lat_p[o], lon=lon_p), dims=('lat', 'lon')),
                                       spacing='0.01', region=region_s, interpolation='l')   # bilinear, display only
    tick = lambda lim: _nice(lim / 4)

    c, r = (strain['exx'] + strain['eyy']) / 2, np.hypot((strain['exx'] - strain['eyy']) / 2, strain['exy'])
    e1, e2 = c + r, c - r
    th1 = 0.5 * np.degrees(np.arctan2(2 * strain['exy'], strain['exx'] - strain['eyy']))   # e1 azimuth, anticlockwise from east
    step = max(1, int(round(0.15 / abs(lon_p[1] - lon_p[0]))))                             # one cross every ~0.15 deg
    LO, LA = np.meshgrid(lon_p, lat_p)
    ix = (slice(None, None, step), slice(None, None, step))
    k = np.isfinite(e1[ix]) & (LO[ix] >= REGION[0]) & (LO[ix] <= REGION[1]) & (LA[ix] >= REGION[2]) & (LA[ix] <= REGION[3])
    x, y, e1s, e2s, ts = (q[ix][k] for q in (LO, LA, e1, e2, th1))
    l_ref, cm_per_deg = 0.45, width / (REGION[1] - REGION[0])

    def crosses(fig, x, y, e1, e2, t):
        A = _strain_arms(x, y, e1, t, e_ref, l_ref, cm_per_deg)
        B = _strain_arms(x, y, e2, t + 90, e_ref, l_ref, cm_per_deg)
        for kind, col in (('ext', 'blue3'), ('con', 'red3')):
            d = np.vstack([A[kind], B[kind]])
            d = d[d[:, 3] > 0.02]
            if len(d):
                fig.plot(data=d, style='v0.12c+e+a40+h0', pen=f'0.6p,{col}', fill=col)

    def overlay(fig, letter):
        fig.coast(water='lightblue', shorelines='0.25p,black', resolution='h')
        _lines(fig, fault_lines, '1p,black')
        fig.plot(x=g.lon, y=g.lat, style='t0.14c', fill='black')
        fig.text(position='TL', text=letter, offset='0.12c/-0.12c', font='9p,Helvetica-Bold', fill='white')

    def colorbar(fig, lim):
        fig.colorbar(position=f'JBC+o0c/0.75c+w{width * 0.75}c/0.25c+h', frame=[f'xa{tick(lim):g}f{tick(lim) / 2:g}', 'y+l(nstrain/yr)'])

    letters = 'ABCDEFGHI'[3 * row:3 * row + 3]
    J, frame = f'M{width}c', lambda s: [s, 'xa30mf10m', 'ya30mf10m']
    fig = pygmt.Figure()
    with pygmt.config(FONT_ANNOT_PRIMARY='6.5p', FONT_LABEL='7p', MAP_FRAME_TYPE='plain', FORMAT_GEO_MAP='ddd:mmF',
                      MAP_TICK_LENGTH_PRIMARY='0.1c', MAP_ANNOT_OFFSET_PRIMARY='0.08c', FORMAT_FLOAT_MAP='%g'):
        fig.basemap(region=REGION, projection=J, frame=frame('WSen'))
        pygmt.makecpt(cmap='polar', series=[-dil_lim, dil_lim], reverse=True, background=True)
        fig.grdimage(smooth(strain['dil']), cmap=True, nan_transparent=True)
        overlay(fig, letters[0])
        colorbar(fig, dil_lim)

        fig.shift_origin(xshift=f'{width + 0.4}c')
        fig.basemap(region=REGION, projection=J, frame=frame('wSen'))
        pygmt.makecpt(cmap='hot', series=[0, tau_lim], reverse=True, background=True)
        fig.grdimage(smooth(strain['tau']), cmap=True, nan_transparent=True)
        overlay(fig, letters[1])
        colorbar(fig, tau_lim)

        fig.shift_origin(xshift=f'{width + 0.4}c')
        fig.basemap(region=REGION, projection=J, frame=frame('wSEn'))
        fig.coast(water='lightblue', resolution='h')
        crosses(fig, x, y, e1s, e2s, ts)
        overlay(fig, letters[2])
        lx, ly = REGION[0] + 0.5, REGION[2] + 0.4                                           # reference cross
        fig.plot(x=[lx - 0.4, lx + 0.8, lx + 0.8, lx - 0.4, lx - 0.4], y=[ly - 0.3, ly - 0.3, ly + 0.3, ly + 0.3, ly - 0.3],
                 fill='white', pen='0.4p,gray30')
        crosses(fig, np.array([lx]), np.array([ly]), np.array([e_ref]), np.array([-e_ref]), np.array([45.0]))
        fig.text(x=lx - 0.13, y=ly + 0.13, text='Con.', font='6p,Helvetica,red3', justify='RB')
        fig.text(x=lx - 0.13, y=ly - 0.13, text='Ext.', font='6p,Helvetica,blue3', justify='RT')
        fig.text(x=lx + 0.2, y=ly, text=f'{e_ref:g} nstrain/yr', font='6p', justify='LM')
    fig.savefig(path, dpi=300)
    return fig
