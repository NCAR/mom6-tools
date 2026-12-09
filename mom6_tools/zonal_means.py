#!/usr/bin/env python

import os, warnings
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import xarray as xr
import intake
from datetime import datetime
from mom6_tools.jobqueue import add_jobqueue_args, get_cluster, release_workers
from mom6_tools.DiagsCase import DiagsCase
from mom6_tools.m6toolbox import weighted_temporal_mean_vars, add_global_attrs, check_vertical_levels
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
    3-D thetao and so) averaged between start_date and end_date, for the \
    region south of lat_max and the five Antarctic sea-ice sectors (Weddell, Indian, WestPacific, Ross, \
    AmundsenBellingshausen), and compares them with a reference (an obs dataset, or the model's own mean \
    over reference years with --obs self). The time mean is the mean of the \
    annual means (z-level stream). Model minus reference is saved in OCN_DIAG_ROOT/<casename>_so_zonal_means.nc \
    and plotted in <png_dir>/zonal_means/ (png_dir from Misc in diag_config_yml_path, \
    default PNG).''')
  parser.add_argument('diag_config_yml_path', type=str, help='''Full path to the yaml file  \
    describing the run and diagnostics to be performed.''')
  parser.add_argument('-sd','--start_date', type=str, default='',
                      help='''Start date to compute averages. Default is the Avg start_date in diag_config_yml_path''')
  parser.add_argument('-ed','--end_date', type=str, default='',
                      help='''End date to compute averages. Default is the Avg end_date in diag_config_yml_path''')
  parser.add_argument('-o','--obs', type=str, default=None,
                      help='''Name of the dataset in the oce-catalog to compare against (it needs thetao and so \
                              on the model grid), or 'self' to compare against the model's own mean over \
                              reference years. Default is to use the value set in Obs:Zonal_Means in \
                              diag_config_yml_path (Obs:WOA if not set)''')
  parser.add_argument('--ref_year_start', type=int, default=1,
                      help='''First reference year if --obs self is used. Default is 1.''')
  parser.add_argument('--ref_year_end', type=int, default=20,
                      help='''Last reference year if --obs self is used. Default is 20.''')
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

def model_time_mean(files, start_date, end_date, ys, parallel=False, empty_msg=None):
  """
  Time mean of the model thetao, so and sigma2 between start_date and end_date: the mean of
  the annual means (weighted by days in each month). sigma2 is obtained from the monthly
  rhopot2, or the monthly thetao and so (see compute_sigma2), before any time averaging.

  Parameters
  ----------
  files : list of str
    z-stream history files (e.g. from DiagsCase.get_fnames).
  start_date, end_date : str or None
    Time range to average.
  ys : slice
    Rows (yh) to keep.
  parallel : bool, optional
    Passed to xr.open_mfdataset.
  empty_msg : str, optional
    Error message if there is no model data in the time range.

  Returns
  -------
  mean : xarray.Dataset
    Loaded 3D (z_l, yh, xh) thetao, so and sigma2.
  years : str
    First and last years averaged, 'YYYY-YYYY'.
  nyears : int
    Number of years averaged.
  sigma2_source : str
    How sigma2 was obtained.
  """
  def preprocess(ds):
    ''' Return a dataset desired variables (rhopot2 only if available)'''
    return ds[['thetao', 'so'] + (['rhopot2'] if 'rhopot2' in ds else [])].isel(yh=ys)

  print('Reading {} files: {} ... {}'.format(len(files), files[0], files[-1]))
  startTime = datetime.now()
  ds = xr.open_mfdataset(files, parallel=parallel, \
                         combine="nested", concat_dim="time", \
                         data_vars='minimal', coords='minimal', compat='override', \
                         preprocess=preprocess, use_cftime=True).chunk({"time": 12})
  print('Time elasped: ', datetime.now() - startTime)

  print('Selecting data between {} and {}...'.format(start_date, end_date))
  ds = ds.sel(time=slice(start_date, end_date))
  if ds.sizes['time'] == 0:
    raise ValueError(empty_msg or 'No model data between {} and {}'.format(start_date, end_date))
  # monthly sigma2 (lazy), from rhopot2 or from the monthly thetao and so, before any time averaging
  ds['sigma2'] = compute_sigma2(ds)
  sigma2_source = ds.sigma2.attrs['source']
  ds = ds.drop_vars('rhopot2', errors='ignore')
  yrs = np.unique(ds.time.dt.year.values)
  years = '{:04d}-{:04d}'.format(int(yrs[0]), int(yrs[-1]))

  print('Computing annual means and then average in time (years {})...'.format(years))
  startTime = datetime.now()
  mean = weighted_temporal_mean_vars(ds).mean('time').load()
  print('Time elasped: ', datetime.now() - startTime)
  return mean, years, len(yrs), sigma2_source

def self_reference(args, dcase, ys, parallel=False):
  """
  Reference for --obs self: the model time mean (see model_time_mean) from args.ref_year_start
  to args.ref_year_end (inclusive), read independently of start_date/end_date. If some of those
  years are missing, the available ones are used and a warning is printed.

  Returns
  -------
  ref : xarray.Dataset
    Loaded 3D (z_l, yh, xh) thetao, so and sigma2.
  years : str
    First and last years actually averaged, 'YYYY-YYYY'.

  Raises
  ------
  ValueError
    If ref_year_start > ref_year_end, or if the model output has no data in that range.
  """
  y0, y1 = args.ref_year_start, args.ref_year_end
  if y0 > y1:
    raise ValueError(f"--ref_year_start ({y0}) must not be greater than --ref_year_end ({y1}).")
  nyrs = y1 - y0 + 1
  start_date, end_date = f'{y0:04d}-01-01', f'{y1:04d}-12-31'
  not_applicable = (f"obs is 'self' but no model output was found between {start_date} and "
                    f"{end_date} (--ref_year_start/--ref_year_end), so the 'self' option is "
                    f"not applicable for these years. Adjust the reference years, or use an "
                    f"obs dataset instead (--obs or Obs: Zonal_Means in diag_config.yml).")
  try:
    files = dcase.get_fnames('z', start_date, end_date)
  except FileNotFoundError:
    raise ValueError(not_applicable) from None

  print('Building the self reference from model years {} to {}...'.format(y0, y1))
  ref, years, nfound, _ = model_time_mean(files, start_date, end_date, ys, parallel, empty_msg=not_applicable)
  if nfound < nyrs:
    warnings.warn(f"obs is 'self' but only {nfound} of the {nyrs} years between {start_date} "
                  f"and {end_date} have model data. Using those {nfound} years ({years}) for the "
                  f"reference. Adjust --ref_year_start/--ref_year_end, or compare against an "
                  f"obs dataset instead (--obs or Obs: Zonal_Means in diag_config.yml), to "
                  f"avoid this warning.")
  return ref, years

def load_obs(args, dcase, ys, z):
  """
  Reference dataset args.obs from the oce-catalog, on the model grid: thetao, so and sigma2
  (computed from the time-mean thetao and so), time-averaged if it has a time axis, rows ys,
  with the model layer depths z.

  Returns
  -------
  obs : xarray.Dataset
    Loaded 3D (z_l, yh, xh) thetao, so and sigma2.
  sigma2_source : str
    How sigma2 was obtained.
  """
  print('Loading reference (obs) dataset', args.obs)
  catalog = intake.open_catalog(dcase.oce_cat)
  obs = catalog[args.obs].to_dask()
  if not {'thetao', 'so'} <= set(obs):
    raise ValueError('The reference dataset {} needs thetao and so.'.format(args.obs))
  obs = obs[['thetao', 'so']]
  if 'time' in obs.dims: obs = obs.mean('time')
  # Match obs and model levels by index: their layer depths can differ by rounding errors
  check_vertical_levels(obs.z_l, z)
  obs = obs.assign_coords(z_l=z).isel(yh=ys)
  obs['sigma2'] = compute_sigma2(obs)
  sigma2_source = obs.sigma2.attrs['source']
  obs = obs.load()
  warnings.warn('The obs sigma2 is computed from the time-mean thetao and so of {}, while the model sigma2 '
                'is from monthly rhopot2 (if available) or monthly thetao and so, and then averaged. Since '
                'density is nonlinear in temperature and salinity, part of the model - obs sigma2 difference '
                'comes from this mismatch.'.format(args.obs))
  return obs, sigma2_source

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
  if not args.obs: args.obs = dcase.zonal_means
  args.label = dcase.label
  args.pngdir = dcase.create_png_dir('zonal_means')
  ncfile = os.path.join(ocn_diag_root, '{}_so_zonal_means.nc'.format(args.casename))

  print('Casename is:', args.casename)
  if args.obs.lower() == 'self':
    print('Reference: self (model mean, years {} to {})'.format(args.ref_year_start, args.ref_year_end))
  else:
    print('Reference (obs) dataset:', args.obs)
  print('netCDF file:', ncfile)

  args.z = dcase.get_fnames('z', args.start_date, args.end_date)
  ds, sig2 = compute(args, dcase, ncfile, nw)
  plot(args, ds, sig2)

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

  # model time mean between start_date and end_date
  model, years, _, sigma2_source = model_time_mean(args.z, args.start_date, args.end_date, ys, parallel)
  print('Averaged model years', years)

  z = model.z_l.values
  with xr.open_dataset(args.z[0], decode_times=False) as d0:
    zi = d0.z_i.values
  vol = cell_volume(zi, dep, area)

  # reference: the model's own mean over reference years (self), or an obs dataset on the model grid
  if args.obs.lower() == 'self':
    obs, ref_years = self_reference(args, dcase, ys, parallel)
    ref_attr = 'self (model mean, years {})'.format(ref_years)
    obs_sigma2_source = 'same as the model, over the reference years'
  else:
    obs, obs_sigma2_source = load_obs(args, dcase, ys, z)
    ref_attr = args.obs
    obs_sigma2_source += ', from the time-mean fields'
  if obs.thetao.shape != model.thetao.shape:
    raise ValueError('The reference {} is not on the model grid: thetao has shape {}, model has {}'.format(
                     ref_attr, obs.thetao.shape, model.thetao.shape))

  # zonal means, with the same cell volumes and region masks for model and obs
  print('Computing zonal means...')
  out, out_obs = {}, {}
  for v in ['thetao', 'so', 'sigma2']:
    out[v], ws = zonal_mean(model[v].values.astype('f8'), vol, masks)
    if v == 'thetao': wvol = ws
    out_obs[v], _ = zonal_mean(obs[v].values.astype('f8'), vol, masks)

  dso = xr.Dataset(coords={'region': ('region', REGIONS, {'long_name': 'Region name'}),
                           'z_l': ('z_l', z, {'long_name': 'Depth at cell center', 'units': 'm', 'positive': 'down'}),
                           'z_i': ('z_i', zi, {'long_name': 'Depth at cell interface', 'units': 'm', 'positive': 'down'}),
                           'lat': ('lat', lat1, {'long_name': 'Row-mean latitude of wet cells', 'units': 'degrees_north'})})
  dso = dso.assign_coords(
    lon_west=('region', np.array([-180.] + [SECTORS[r][0] for r in REGIONS[1:]]),
              {'long_name': 'Western longitude bound of region (inclusive)', 'units': 'degrees_east'}),
    lon_east=('region', np.array([180.] + [SECTORS[r][1] for r in REGIONS[1:]]),
              {'long_name': 'Eastern longitude bound of region (exclusive, mod 360)', 'units': 'degrees_east'}))
  dims = ('region', 'z_l', 'lat')
  long_names = {'thetao': 'sea water potential temperature', 'so': 'sea water salinity',
                'sigma2': 'potential density referenced to 2000 dbar'}
  units = {'thetao': 'degC', 'so': 'psu', 'sigma2': 'kg m-3 - 1000'}
  for v in ['thetao', 'so', 'sigma2']:
    dso[v] = (dims, (out[v] - out_obs[v]).astype('f4'),
              {'long_name': 'Volume-weighted zonal-mean {}, model minus {}'.format(long_names[v], ref_attr),
               'units': units[v]})
  dso['sigma2'].attrs['source'] = ('model: ' + sigma2_source + ', monthly, then averaged; reference: '
                                   + obs_sigma2_source)
  dso['wet_volume'] = (('region', 'z_l', 'lat'), wvol,
                       {'long_name': 'Sum over longitude of the cell volumes used as zonal-mean weights '
                                     '(geometric, from deptho, z_i and areacello; model wet cells)', 'units': 'm3'})
  dso['wet_area'] = (('region', 'lat'), (area[None].astype('f8') * masks).sum(-1),
                     {'long_name': 'Sum over longitude of wet cell area (areacello)', 'units': 'm2'})
  attrs = {'description': 'Southern Ocean volume-weighted zonal-mean sections, model minus a reference: an obs dataset '
                          'on the model grid, or the model mean over reference years (obs = self). The model time mean is the mean of the annual means, weighted by days '
                          'in each month. Model sigma2 is computed monthly (' + sigma2_source + '), then averaged like '
                          'thetao and so; obs sigma2 is computed from the obs time-mean thetao and so. Model and reference '
                          'use the same cell volumes and region masks, each over its own valid cells. NaN = no water.',
           'regions': 'Circumpolar = all longitudes south of lat_max; sectors (west <= lon < east, mod 360): '
                      + '; '.join('{} {:g}..{:g}'.format(r, *SECTORS[r]) for r in REGIONS[1:])
                      + '. The five sectors tile the circumpolar region.',
           'lat_definition': 'lat is the row mean of geolat over wet cells (all longitudes); rows south of lat_max',
           'lat_max': args.lat_max,
           'start_date': args.start_date or '', 'end_date': args.end_date or '',
           'years': years, 'obs': ref_attr,
           'source': os.path.join(dcase.hist_dir, args.casename + dcase.get_value('z', 'Fnames')),
           'casename': args.casename, 'module': os.path.basename(__file__)}
  add_global_attrs(dso, attrs)
  enc = {v: {'_FillValue': np.float32(np.nan)} for v in ['thetao', 'so', 'sigma2']}
  enc.update({v: {'_FillValue': None} for v in ['wet_volume', 'wet_area', 'z_l', 'z_i', 'lat', 'lon_west', 'lon_east']})
  dso.to_netcdf(ncfile, encoding=enc)
  print('Saved', ncfile)

  release_workers(parallel, cluster, client)

  # model and reference sigma2 sections, not saved: only used for the isopycnal contours in the figures
  sig2 = xr.Dataset({'model': (dims, out['sigma2']), 'obs': (dims, out_obs['sigma2'])}, coords={k: dso[k] for k in dims})
  return dso, sig2

def edges(c):
  """Cell edges from centers (midpoints, with the end cells mirrored)."""
  m = 0.5 * (c[1:] + c[:-1])
  return np.concatenate([[2 * c[0] - m[0]], m, [2 * c[-1] - m[-1]]])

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

def plot(args, ds, sig2):
  """
  One figure per region (Circumpolar = the entire Southern Ocean, then the five sectors), each 1x3:
  model minus reference thetao, so and sigma2, with sigma2 contours of the model (solid) and reference (dashed).
  """
  late = edges(ds.lat.values)
  zi = ds.z_i.values
  years = ds.attrs['years']
  obs_name = ds.attrs['obs']
  var = ['thetao', 'so', 'sigma2']
  dtitle = {'thetao': 'Δθ (°C)', 'so': 'ΔS (psu)', 'sigma2': 'Δσ2 (kg m⁻³)'}

  for reg in ds.region.values:
    d = ds.sel(region=reg)
    s2 = sig2.sel(region=reg)
    fig, axs, cax = section_figure(1)
    for c, v in enumerate(var):
      ax = axs[0, c]
      # symmetric color limits: 95th percentile of |difference|
      lim = np.nanpercentile(np.abs(d[v].values), 95) if np.isfinite(d[v].values).any() else 0.
      lim = lim if lim > 0 else 1.
      pc = ax.pcolormesh(late, zi, d[v], shading='flat', cmap='RdBu_r', vmin=-lim, vmax=lim)
      cs = ax.contour(ds.lat, ds.z_l, s2.model, levels=SIG2_LEVELS, colors='k', linewidths=0.6)
      ax.clabel(cs, fontsize=5, fmt='%g')
      ax.contour(ds.lat, ds.z_l, s2.obs, levels=SIG2_LEVELS, colors='0.4', linewidths=0.6, linestyles='--')
      ax.set_ylim(5500, 0)
      ax.set_xlim(late[0], late[-1])
      ax.set_title(dtitle[v], fontsize=10)
      ax.set_xlabel('latitude')
      if c == 0: ax.set_ylabel('depth (m)')
      cb = fig.colorbar(pc, cax=cax[c], orientation='horizontal', extend='both',
                        ticks=MaxNLocator(5, symmetric=True))
      cb.ax.tick_params(labelsize=7)
    fig.suptitle('{} ({}): {} zonal means, model years {} minus {}; contours: σ2 of model (solid) and '
                 'reference (dashed)'.format(args.casename, args.label, reg, years, obs_name), fontsize=10, x=0.01, ha='left')
    fname = os.path.join(args.pngdir, '{}_so_zonal_means_diff_{}.png'.format(args.casename, reg))
    fig.savefig(fname, dpi=110)
    plt.close(fig)
    print('Saved', fname)

if __name__ == '__main__':
  main()
