#!/usr/bin/env python

import os
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm
from matplotlib.ticker import MaxNLocator
import numpy as np
import xarray as xr
from datetime import datetime
from mom6_tools.jobqueue import add_jobqueue_args, get_cluster, release_workers
from mom6_tools.DiagsCase import DiagsCase
from mom6_tools.m6toolbox import weighted_temporal_mean_vars, add_global_attrs
import gsw

# Circumpolar region plus the five Antarctic sea-ice sectors. Bounds are (west, east) in degrees east; a sector
# holds west <= lon < east (mod 360), so the five sectors tile the circumpolar region exactly.
REGIONS = ['Circumpolar', 'Weddell', 'Indian', 'WestPacific', 'Ross', 'AmundsenBellingshausen']
SECTORS = {'Weddell': (-60., 20.),
           'Indian': (20., 90.),
           'WestPacific': (90., 160.),
           'Ross': (160., -130.),
           'AmundsenBellingshausen': (-130., -60.)}
SIG2_LEVELS = [35.5, 36.0, 36.5, 36.8, 36.9, 37.0, 37.05, 37.1, 37.15]   # sigma2 contours drawn on the sections

def options():
  try: import argparse
  except: raise Exception('This version of python is not new enough. python 2.7 or newer is required.')
  parser = argparse.ArgumentParser(description='''Computes Southern Ocean volume-weighted zonal-mean sections of \
    potential temperature, salinity and sigma2 (the model rhopot2 if available, otherwise TEOS-10 from the monthly \
    3-D thetao and so) in consecutive n-year blocks, for the \
    region south of lat_max and the five Antarctic sea-ice sectors (Weddell, Indian, WestPacific, Ross, \
    AmundsenBellingshausen). Each block is the mean of the annual means of its years (z-level stream); an incomplete \
    final block is dropped. Results are saved in OCN_DIAG_ROOT/<casename>_so_zonal_means_<n>yr.nc and plotted (each \
    block, and each block minus the first) in <png_dir>/zonal_means/ (png_dir from Misc in diag_config_yml_path, default PNG).''')
  parser.add_argument('diag_config_yml_path', type=str, help='''Full path to the yaml file  \
    describing the run and diagnostics to be performed.''')
  parser.add_argument('-n','--nyears', type=int, required=True,
                      help='''Block length in years (e.g. 10 gives years 1-10, 11-20, ...).''')
  parser.add_argument('-sd','--start_date', type=str, default='',
                      help='''Start date of the first block. Default is the Avg start_date in diag_config_yml_path''')
  parser.add_argument('-ed','--end_date', type=str, default='',
                      help='''End date. Default is the Avg end_date in diag_config_yml_path''')
  parser.add_argument('-lat','--lat_max', type=float, default=-30.,
                      help='''Northern limit (default -30).''')
  parser.add_argument('-nw','--number_of_workers',  type=int, default=0,
                      help='''Number of workers to use. Default=0 (serial).''')
  parser.add_argument('-debug',   help='''Add priting statements for debugging purposes''',
                      action="store_true")

  add_jobqueue_args(parser)
  cmdLineArgs = parser.parse_args()
  return cmdLineArgs

def in_sector(lon, west, east):
  """True where west <= lon < east, all taken mod 360 (works across the dateline and the 0/360 seam)."""
  x, w, e = np.mod(lon, 360.), np.mod(west, 360.), np.mod(east, 360.)
  if w < e:
    return (x >= w) & (x < e)
  return (x >= w) | (x < e)

def region_masks(lon, lat, wet, lat_max=-30.):
  """
  Region masks [region, y, x] south of lat_max.

  Parameters
  ----------
  lon, lat, wet : 2D arrays
    Longitude (any range), latitude and wet mask (1 = ocean).

  Returns
  -------
  masks : 3D boolean array, regions ordered as REGIONS.
  """
  so = (wet > 0) & (lat < lat_max)
  masks = [so] + [so & in_sector(lon, *SECTORS[r]) for r in REGIONS[1:]]
  masks = np.array(masks)
  # every circumpolar cell must be in exactly one sector
  assert np.array_equal(masks[1:].sum(0), so.astype(int)), 'Sectors do not tile the circumpolar region'
  return masks

def compute_sigma2(ds):
  """
  Potential density anomaly referenced to 2000 dbar (sigma2).

  If ds has rhopot2 (the model's own potential density referenced to 2000 dbar),
  sigma2 is rhopot2 - 1000. Otherwise it is computed with TEOS-10 (gsw) from
  potential temperature (thetao) and practical salinity (so).

  In the gsw case, reference salinity (gsw.SR_from_SP) is used in place of absolute
  salinity, so the absolute salinity anomaly (which depends on location and depth)
  is left out. This needs no coordinates, and is closer to the model, which does not
  carry the anomaly. It changes sigma2 by up to ~0.02 kg m-3, and mostly cancels in
  model minus reference differences.

  Parameters
  ----------
  ds : xarray.Dataset
    Dataset with rhopot2 (kg m-3), or with thetao (degC) and so (psu), e.g. with
    dims (time, z_l, yh, xh). Dask-backed variables stay lazy.

  Returns
  -------
  sigma2 : xarray.DataArray
    Potential density referenced to 2000 dbar, minus 1000 kg m-3 (in kg m-3),
    with units, long_name and source (how it was obtained) attributes.

  Raises
  ------
  ValueError
    If ds has neither rhopot2 nor both thetao and so.
  """
  if 'rhopot2' in ds:
    sigma2 = ds.rhopot2 - 1000.
    source = 'rhopot2 (model potential density referenced to 2000 dbar) minus 1000 kg m-3'
  elif {'thetao', 'so'} <= set(ds):
    SA = gsw.SR_from_SP(ds.so)
    CT = gsw.CT_from_pt(SA, ds.thetao)
    sigma2 = gsw.sigma2(SA, CT)
    source = 'computed with TEOS-10 (gsw) from thetao and so, using reference salinity'
  else:
    raise ValueError("sigma2 needs rhopot2, or thetao and so, in the dataset.")
  print('sigma2:', source)
  sigma2.attrs = {'units': 'kg m-3', 'long_name': 'potential density referenced to 2000 dbar, minus 1000 kg m-3',
                  'source': source}
  return sigma2

def zonal_mean(x, vol, masks):
  """
  Volume-weighted zonal mean of x [z, y, x] for each mask -> [region, z, y]. NaN where there is no water.
  Also returns the summed weights [region, z, y].
  """
  ok = np.isfinite(x) & (vol > 0)
  w = np.where(ok, vol, 0.)
  xz = np.where(ok, x, 0.)
  out, wsum = [], []
  for m in masks:
    ws = (w * m[None]).sum(-1)
    with np.errstate(invalid='ignore', divide='ignore'):
      out.append(np.where(ws > 0, (xz * w * m[None]).sum(-1) / ws, np.nan))
    wsum.append(ws)
  return np.array(out), np.array(wsum)

def cell_volume(zi, depth, area):
  """Geometric cell volume [z, y, x] from interface depths, bathymetry and cell area."""
  dz = np.clip(np.minimum(zi[1:, None, None], depth[None]) - zi[:-1, None, None], 0., None)
  return dz * area[None]

def make_blocks(years, nmonths, n):
  """
  Consecutive n-year blocks starting at years[0]. A block is kept only if all its years have 12 months.

  Returns
  -------
  blocks : list of (first_year, last_year) of the complete blocks
  dropped : list of (first_year, last_year, reason) of the blocks that were dropped
  """
  full = set(int(y) for y, m in zip(years, nmonths) if m == 12)
  y0, y1 = int(years[0]), int(years[-1])
  blocks, dropped = [], []
  for b0 in range(y0, y1 + 1, n):
    yrs = range(b0, b0 + n)
    missing = [y for y in yrs if y not in full]
    if missing:
      dropped.append((b0, b0 + n - 1, 'missing or partial years {}'.format(missing)))
    else:
      blocks.append((b0, b0 + n - 1))
  return blocks, dropped

def main():
  # Get options
  args = options()
  nw = args.number_of_workers

  # Read in the yaml file and create the case instance
  dcase = DiagsCase(args.diag_config_yml_path)
  ocn_diag_root = dcase.ocn_diag_root
  args.casename = dcase.casename

  # set averaging dates and other params
  if not args.start_date : args.start_date = dcase.start_date
  if not args.end_date : args.end_date = dcase.end_date
  args.label = dcase.label
  args.pngdir = dcase.create_png_dir('zonal_means')
  ncfile = os.path.join(ocn_diag_root, '{}_so_zonal_means_{}yr.nc'.format(args.casename, args.nyears))

  print('Casename is:', args.casename)
  print('netCDF file:', ncfile)

  args.z = dcase.get_fnames('z', args.start_date, args.end_date)
  ds = compute(args, dcase, ncfile, nw)
  plot(args, ds)

def compute(args, dcase, ncfile, nw):
  # read grid info
  grd = dcase.get_grid(xrformat=True)
  try:
    depth = grd.depth_ocean
  except:
    depth = grd.deptho
  # rows with water and south of lat_max (rows are zonal south of the tripolar fold, so this is a contiguous range)
  lat_row = grd.geolat.where(grd.wet > 0).mean('xh').values
  rows = np.where(np.isfinite(lat_row) & (lat_row < args.lat_max))[0]
  ys = slice(int(rows[0]), int(rows[-1]) + 1)
  assert len(rows) == rows[-1] - rows[0] + 1, 'Rows south of lat_max are not contiguous'
  lon = np.nan_to_num(grd.geolon.values[ys])
  lat = np.nan_to_num(grd.geolat.values[ys])
  wet = grd.wet.values[ys]
  area = np.nan_to_num(grd.areacello.values[ys]) * (wet > 0)
  dep = np.nan_to_num(np.asarray(depth)[ys]) * (wet > 0)
  masks = region_masks(lon, lat, wet, args.lat_max)
  lat1 = lat_row[ys]
  print('Rows {}-{}, lat {:.2f} to {:.2f}; wet cells per region:'.format(ys.start, ys.stop - 1, lat1[0], lat1[-1]),
        dict(zip(REGIONS, [int(m.sum()) for m in masks])))

  parallel, cluster, client = get_cluster(nw, args=args,
                                          config=dcase.jobqueue_config)

  def preprocess(ds):
    ''' Return a dataset desired variables (rhopot2 only if available)'''
    return ds[['thetao', 'so'] + (['rhopot2'] if 'rhopot2' in ds else [])].isel(yh=ys)

  print('Reading dataset...')
  startTime = datetime.now()
  ds = xr.open_mfdataset(args.z, parallel=parallel, \
                         combine="nested", concat_dim="time", \
                         data_vars='minimal', coords='minimal', compat='override', \
                         preprocess=preprocess, use_cftime=True).chunk({"time": 12})
  print('Time elasped: ', datetime.now() - startTime)

  print('Selecting data between {} and {}...'.format(args.start_date, args.end_date))
  ds_sel = ds.sel(time=slice(args.start_date, args.end_date))
  # monthly sigma2 (lazy), from rhopot2 or from the monthly thetao and so, before any time averaging
  ds_sel['sigma2'] = compute_sigma2(ds_sel)
  sigma2_source = ds_sel.sigma2.attrs['source']
  ds_sel = ds_sel.drop_vars('rhopot2', errors='ignore')
  years, nmonths = np.unique(ds_sel.time.dt.year.values, return_counts=True)
  blocks, dropped = make_blocks(years, nmonths, args.nyears)
  for b in dropped:
    print('Dropping incomplete block, years {}-{} ({})'.format(*b))
  if not blocks:
    raise ValueError('No complete {}-year block between {} and {}'.format(args.nyears, args.start_date, args.end_date))
  print('{} blocks of {} years:'.format(len(blocks), args.nyears), ', '.join('{}-{}'.format(*b) for b in blocks))

  z = ds_sel.z_l.values
  with xr.open_dataset(args.z[0], decode_times=False) as d0:
    zi = d0.z_i.values
  vol = cell_volume(zi, dep, area)

  # block means = mean of the annual zonal-mean sections, computed one year at a time
  shape = (len(REGIONS), len(z), len(lat1))
  out = {v: np.full((len(blocks),) + shape, np.nan) for v in ['thetao', 'so', 'sigma2']}
  wvol = None
  print('Computing zonal means...')
  startTime = datetime.now()
  for b, (b0, b1) in enumerate(blocks):
    acc = {v: np.zeros(shape) for v in out}
    cnt = {v: np.zeros(shape) for v in out}
    for y in range(b0, b1 + 1):
      dsy = ds_sel.sel(time=slice('{:04d}-01-01'.format(y), '{:04d}-12-31'.format(y)))
      assert dsy.sizes['time'] == 12, 'year {} has {} months'.format(y, dsy.sizes['time'])
      yr = weighted_temporal_mean_vars(dsy).isel(time=0).load()
      fields = {v: yr[v].values.astype('f8') for v in out}
      for v, x in fields.items():
        sec, ws = zonal_mean(x, vol, masks)
        ok = np.isfinite(sec)
        acc[v] += np.where(ok, sec, 0.)
        cnt[v] += ok
        if wvol is None and v == 'thetao': wvol = ws
      if args.debug: print('  year', y, datetime.now() - startTime)
    for v in out:
      with np.errstate(invalid='ignore', divide='ignore'):
        out[v][b] = np.where(cnt[v] > 0, acc[v] / cnt[v], np.nan)
      part = ((cnt[v] > 0) & (cnt[v] < b1 - b0 + 1)).sum()
      if part: print('  Warning: block {}-{}, {}: {} points have water in only some years'.format(b0, b1, v, part))
    print('  block {}-{} done'.format(b0, b1), datetime.now() - startTime)
  print('Time elasped: ', datetime.now() - startTime)

  dso = xr.Dataset(coords={'block': ('block', np.arange(len(blocks), dtype='i4'),
                                     {'long_name': 'Block index (0 = first block)'}),
                           'region': ('region', REGIONS, {'long_name': 'Region name'}),
                           'z_l': ('z_l', z, {'long_name': 'Depth at cell center', 'units': 'm', 'positive': 'down'}),
                           'z_i': ('z_i', zi, {'long_name': 'Depth at cell interface', 'units': 'm', 'positive': 'down'}),
                           'lat': ('lat', lat1, {'long_name': 'Row-mean latitude of wet cells', 'units': 'degrees_north'})})
  dso = dso.assign_coords(
    block_start=('block', np.array([b[0] for b in blocks], dtype='i4'),
                 {'long_name': 'First model year in block (inclusive)', 'units': 'year'}),
    block_end=('block', np.array([b[1] for b in blocks], dtype='i4'),
               {'long_name': 'Last model year in block (inclusive)', 'units': 'year'}),
    lon_west=('region', np.array([-180.] + [SECTORS[r][0] for r in REGIONS[1:]]),
              {'long_name': 'Western longitude bound of region (inclusive)', 'units': 'degrees_east'}),
    lon_east=('region', np.array([180.] + [SECTORS[r][1] for r in REGIONS[1:]]),
              {'long_name': 'Eastern longitude bound of region (exclusive, mod 360)', 'units': 'degrees_east'}))
  dims = ('block', 'region', 'z_l', 'lat')
  dso['thetao'] = (dims, out['thetao'].astype('f4'),
                   {'long_name': 'Volume-weighted zonal-mean sea water potential temperature, block mean of annual means',
                    'units': 'degC'})
  dso['so'] = (dims, out['so'].astype('f4'),
               {'long_name': 'Volume-weighted zonal-mean sea water salinity, block mean of annual means',
                'units': 'psu'})
  dso['sigma2'] = (dims, out['sigma2'].astype('f4'),
                   {'long_name': 'Volume-weighted zonal-mean potential density referenced to 2000 dbar, '
                                 'block mean of annual means of monthly sigma2',
                    'source': sigma2_source,
                    'units': 'kg m-3 - 1000'})
  dso['wet_volume'] = (('region', 'z_l', 'lat'), wvol,
                       {'long_name': 'Sum over longitude of the cell volumes used as zonal-mean weights '
                                     '(geometric, from deptho, z_i and areacello; first year)', 'units': 'm3'})
  dso['wet_area'] = (('region', 'lat'), (area[None].astype('f8') * masks).sum(-1),
                     {'long_name': 'Sum over longitude of wet cell area (areacello)', 'units': 'm2'})
  attrs = {'description': 'Southern Ocean volume-weighted zonal-mean sections in consecutive n-year blocks. Each block '
                          'is the mean of the annual means (weighted by days in each month) of its years, computed as '
                          'the mean of the annual zonal-mean sections. sigma2 is computed monthly ('
                          + sigma2_source + '), then averaged like thetao and so. NaN = no water.',
           'regions': 'Circumpolar = all longitudes south of lat_max; sectors (west <= lon < east, mod 360): '
                      + '; '.join('{} {:g}..{:g}'.format(r, *SECTORS[r]) for r in REGIONS[1:])
                      + '. The five sectors tile the circumpolar region.',
           'lat_definition': 'lat is the row mean of geolat over wet cells (all longitudes); rows south of lat_max',
           'nyears': np.int32(args.nyears), 'lat_max': args.lat_max,
           'start_date': args.start_date or '', 'end_date': args.end_date or '',
           'blocks': ', '.join('{}-{}'.format(*b) for b in blocks),
           'dropped_blocks': '; '.join('{}-{} ({})'.format(*b) for b in dropped) if dropped else 'none',
           'source': os.path.join(dcase.hist_dir, args.casename + dcase.get_value('z', 'Fnames')),
           'casename': args.casename, 'module': os.path.basename(__file__)}
  add_global_attrs(dso, attrs)
  enc = {v: {'_FillValue': np.float32(np.nan)} for v in ['thetao', 'so', 'sigma2']}
  enc.update({v: {'_FillValue': None} for v in ['wet_volume', 'wet_area', 'z_l', 'z_i', 'lat', 'lon_west', 'lon_east']})
  dso.to_netcdf(ncfile, encoding=enc)
  print('Saved', ncfile)

  release_workers(parallel, cluster, client)
  return dso

def edges(c):
  """Cell edges from centers (midpoints, with the end cells mirrored)."""
  m = 0.5 * (c[1:] + c[:-1])
  return np.concatenate([[2 * c[0] - m[0]], m, [2 * c[-1] - m[-1]]])

def color_levels(x, w, n=16, decimals=3):
  """Color levels bounding n equal-volume bins between the 2nd and 98th volume-weighted percentiles of x."""
  ok = np.isfinite(x) & (w > 0)
  x, w = x[ok], w[ok]
  i = np.argsort(x)
  cw = np.cumsum(w[i])
  lev = np.unique(np.round(np.interp(np.linspace(0.02, 0.98, n + 1), cw / cw[-1], x[i]), decimals))
  if len(lev) < 3:
    lev = np.linspace(x.min(), x.max() + 1e-6, n + 1)
  return lev

def section_figure(nrow):
  """Figure with nrow x 3 section panels (shared axes) and a thin row of colorbar axes at the bottom."""
  fig = plt.figure(figsize=(12, 1.9 * nrow + 1.3), layout='constrained')
  gs = fig.add_gridspec(nrow + 1, 3, height_ratios=[1.] * nrow + [0.07])
  axs = np.empty((nrow, 3), dtype=object)
  for r in range(nrow):
    for c in range(3):
      axs[r, c] = fig.add_subplot(gs[r, c], sharex=axs[0, 0], sharey=axs[0, 0])
      if r < nrow - 1: axs[r, c].tick_params(labelbottom=False)
      if c > 0: axs[r, c].tick_params(labelleft=False)
  cax = [fig.add_subplot(gs[nrow, c]) for c in range(3)]
  return fig, axs, cax

def plot(args, ds):
  n = int(ds.attrs['nyears'])
  late = edges(ds.lat.values)
  zi = ds.z_i.values
  nb = ds.sizes['block']
  lab = ['years {}-{}'.format(int(a), int(b)) for a, b in zip(ds.block_start.values, ds.block_end.values)]
  var = ['thetao', 'so', 'sigma2']
  title = {'thetao': 'θ (°C)', 'so': 'S (psu)', 'sigma2': 'σ2 (kg m⁻³)'}
  dtitle = {'thetao': 'Δθ (°C)', 'so': 'ΔS (psu)', 'sigma2': 'Δσ2 (kg m⁻³)'}
  cmap = {'thetao': 'RdYlBu_r', 'so': 'viridis', 'sigma2': 'cividis_r'}

  def panel(ax, data, s2, **kw):
    pc = ax.pcolormesh(late, zi, data, shading='flat', **kw)
    cs = ax.contour(ds.lat, ds.z_l, s2, levels=SIG2_LEVELS, colors='k', linewidths=0.6)
    ax.clabel(cs, fontsize=5, fmt='%g')
    ax.set_ylim(5500, 0)
    ax.set_xlim(late[0], late[-1])
    return pc

  for reg in ds.region.values:
    d = ds.sel(region=reg)
    # absolute sections, color levels shared by all blocks: equal-volume bins between the 2nd and 98th
    # volume-weighted percentiles south of 50S, so the weakly stratified deep ocean is not washed out
    fig, axs, cax = section_figure(nb)
    w = np.broadcast_to(d.wet_volume.values, d.thetao.shape)
    south = (d.lat < -50.).values if (d.lat < -50.).sum() > 2 else np.ones(d.sizes['lat'], bool)
    for c, v in enumerate(var):
      lev = color_levels(d[v].values[..., south], w[..., south], decimals=2 if v == 'thetao' else 3)
      norm = BoundaryNorm(lev, plt.get_cmap(cmap[v]).N, extend='both')
      for b in range(nb):
        pc = panel(axs[b, c], d[v].isel(block=b), d.sigma2.isel(block=b), cmap=cmap[v], norm=norm)
        if b == 0: axs[b, c].set_title(title[v], fontsize=10)
        if c == 0: axs[b, c].set_ylabel('{}\ndepth (m)'.format(lab[b]), fontsize=8)
      axs[-1, c].set_xlabel('latitude')
      cb = fig.colorbar(pc, cax=cax[c], orientation='horizontal', extend='both', spacing='uniform',
                        ticks=lev[::2], format='%.2f' if v == 'thetao' else '%.3f')
      cb.ax.tick_params(labelsize=7)
    fig.suptitle('{} ({}): {} zonal means, {}-year blocks; contours: σ2'.format(args.casename, args.label, reg, n),
                 fontsize=10, x=0.01, ha='left')
    fname = os.path.join(args.pngdir, '{}_so_zonal_means_{}_{}yr.png'.format(args.casename, reg, n))
    fig.savefig(fname, dpi=110)
    plt.close(fig)
    print('Saved', fname)

    # each block minus the first block, symmetric limits shared by all blocks (95th percentile of |difference|)
    if nb < 2:
      print('Only one block, skipping difference figure for', reg)
      continue
    fig, axs, cax = section_figure(nb - 1)
    for c, v in enumerate(var):
      dd = d[v].isel(block=slice(1, None)) - d[v].isel(block=0)
      lim = np.nanpercentile(np.abs(dd.values), 95)
      lim = lim if lim > 0 else 1.
      for b in range(1, nb):
        pc = panel(axs[b - 1, c], dd.isel(block=b - 1), d.sigma2.isel(block=b), cmap='RdBu_r', vmin=-lim, vmax=lim)
        if b == 1: axs[b - 1, c].set_title(dtitle[v], fontsize=10)
        if c == 0: axs[b - 1, c].set_ylabel('{}\ndepth (m)'.format(lab[b]), fontsize=8)
      axs[-1, c].set_xlabel('latitude')
      cb = fig.colorbar(pc, cax=cax[c], orientation='horizontal', extend='both',
                        ticks=MaxNLocator(5, symmetric=True))
      cb.ax.tick_params(labelsize=7)
    fig.suptitle('{} ({}): {} zonal means, each {}-year block minus {}; contours: σ2 of the block'.format(
                 args.casename, args.label, reg, n, lab[0]), fontsize=10, x=0.01, ha='left')
    fname = os.path.join(args.pngdir, '{}_so_zonal_means_diff_{}_{}yr.png'.format(args.casename, reg, n))
    fig.savefig(fname, dpi=110)
    plt.close(fig)
    print('Saved', fname)

if __name__ == '__main__':
  main()
