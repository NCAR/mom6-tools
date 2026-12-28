#!/usr/bin/env python

import numpy as np
import xarray as xr
from datetime import datetime
from xgcm import Grid
from mom6_tools.jobqueue import get_cluster, release_workers
from mom6_tools.cli import get_parser
from mom6_tools.m6toolbox import time_mean, add_global_attrs
from mom6_tools.DiagsCase import DiagsCase

def parse_args():
  parser = get_parser(description='''Generate northward (vo), eastward (uo), and speed climatologies (annual and
                      monthly) from MOM6 z-level output and compare surface velocities against the NOAA drifter
                      climatology.''')
  parser.add_argument('-o','--obs', type=str, default=None,
                      help='''Name of the NOAA drifter climatology dataset in the oce-catalog. \
                              Default is to use the value set in Obs:Drifter in diag_config_yml_path \
                              (drifter_climo-tx2_3-monthly if not set)''')
  parser.add_argument('-drifter_depth', '--drifter_depth', type=float, default=None,
                      help='''Depth (m) at which model velocities are compared with the drifters. \
                              Default is to use the value set in Obs:Drifter_depth in diag_config_yml_path \
                              (15.0 if not set)''')
  return parser.parse_args()

def main():
  # Get options
  args = parse_args()

  # Read in the yaml file and args
  dcase = DiagsCase(args.diag_config_yml_path)
  if not args.obs: args.obs = dcase.drifter
  if args.drifter_depth is None: args.drifter_depth = dcase.drifter_depth
  ocn_diag_root = dcase.ocn_diag_root
  nw = args.number_of_workers

  args.casename = dcase.casename
  args.label = dcase.label
  args.savefigs = dcase.savefigs
  args.pngdir = dcase.create_png_dir('sfc_velocity') + '/'

  # set avg dates
  if not args.start_date : args.start_date = dcase.start_date
  if not args.end_date : args.end_date = dcase.end_date
  args.monthly = dcase.get_fnames('z', args.start_date, args.end_date)

  print('Casename          :', args.casename)
  print('Number of workers :', nw)
  print('File stream       :', args.casename + dcase.get_value('z', 'Fnames'))
  print('Date range        :', args.start_date, '→', args.end_date)
  print('Drifter depth     :', args.drifter_depth, 'm')
  print('Drifter obs       :', args.obs, 'from', dcase.oce_cat)
  if args.debug:
    print('Number of files   :', len(args.monthly))

  # read grid info
  grd = dcase.get_grid()
  grd_xr = dcase.get_grid(xrformat=True)

  # xgcm grid: C-grid positions. uo lives on (yh, xq), vo on (yq, xh).
  # Global (non-symmetric) grids: len(xq) == len(xh) -> 'right' face, X periodic.
  # Regional (symmetric) grids: len(xq) == len(xh) + 1 -> 'outer' faces; every
  # centre then has a face on both sides, so no padding (periodic or not) is used.
  def face_position(center, face):
    return 'outer' if grd_xr.sizes[face] == grd_xr.sizes[center] + 1 else 'right'
  coords = {
    'X': {'center': 'xh', face_position('xh', 'xq'): 'xq'},
    'Y': {'center': 'yh', face_position('yh', 'yq'): 'yq'},
  }
  xgcm_grid = Grid(grd_xr.squeeze('time', drop=True), coords=coords,
                   padding={'X': 'periodic', 'Y': 'fill'}, autoparse_metadata=False)

  parallel, cluster, client = get_cluster(nw, args=args,
                                          config=dcase.jobqueue_config)

  def preprocess(ds):
    ''' Return a dataset with the desired variables'''
    return ds[['uo', 'vo']]

  print('Opening dataset...')
  startTime = datetime.now()
  ds = xr.open_mfdataset(args.monthly, parallel=parallel,
                         data_vars='minimal', coords='minimal', compat='override',
                         chunks={'time': 12}, preprocess=preprocess)
  print('Time elapsed: ', datetime.now() - startTime)

  print('Selecting data between {} and {}...'.format(args.start_date, args.end_date))
  ds_sel = ds.sel(time=slice(args.start_date, args.end_date))
  print('Selected time steps:', ds_sel.sizes['time'])

  # Keep only the two z_l levels around the drifter depth: linear interpolation to that
  # depth uses only these two levels, so the rest of the water column is not needed.
  z_l = ds_sel.z_l.values
  if not z_l[0] <= args.drifter_depth <= z_l[-1]:
    raise ValueError('Drifter depth {} m is outside the model z_l range ({} to {} m)'.format(
                     args.drifter_depth, z_l[0], z_l[-1]))
  k = max(int(np.searchsorted(z_l, args.drifter_depth)), 1)
  ds_sel = ds_sel.isel(z_l=slice(k-1, k+1))
  print('Levels used       :', ds_sel.z_l.values, 'm')

  # Horizontal interpolation: C-grid -> A-grid (tracer cell centres)
  print('Interpolating to tracer cell centres...')
  startTime = datetime.now()
  # uo: (yh, xq) -> (yh, xh) along X; on a global grid the westernmost centre uses the
  #     easternmost face (padding='extend' here would override the grid's periodic X)
  # vo: (yq, xh) -> (yh, xh) along Y; 'extend' at the southern (land) edge
  # Padding only matters for 'right' faces (global); it is not used for 'outer' (regional).
  uo_center = xgcm_grid.interp(ds_sel['uo'], 'X', padding='periodic').rename('uo')
  vo_center = xgcm_grid.interp(ds_sel['vo'], 'Y', padding='extend').rename('vo')
  speed     = np.sqrt(uo_center**2 + vo_center**2).rename('speed')

  ds_centered = xr.Dataset({'uo': uo_center, 'vo': vo_center, 'speed': speed})
  ds_centered = ds_centered.assign_coords(time=ds_sel.time)
  ds_centered = ds_centered.assign_coords(z_l=ds_sel.z_l)
  print('Time elapsed: ', datetime.now() - startTime)

  # Vertical interpolation to the drifter depth, before the time means: both are linear
  # (and the land mask does not change in time), so the order does not change the result.
  # Speed is not linear in uo and vo, so it is computed on each level above, before this.
  print('Interpolating to {} m...'.format(args.drifter_depth))
  ds_centered = ds_centered.interp(z_l=args.drifter_depth)

  # Annual climatology: mean of the day-weighted annual means
  print('Computing annual climatology...')
  startTime = datetime.now()
  ds_ann  = time_mean(ds_centered, args.start_date, args.end_date).compute()
  uo_ann  = ds_ann['uo']
  vo_ann  = ds_ann['vo']
  spd_ann = ds_ann['speed']
  print('Time elapsed: ', datetime.now() - startTime)

  # Monthly climatology
  print('Computing monthly climatology...')
  startTime = datetime.now()
  ds_mon  = ds_centered.groupby('time.month').mean('time').compute()
  uo_mon  = ds_mon['uo']
  vo_mon  = ds_mon['vo']
  spd_mon = ds_mon['speed']
  print('Time elapsed: ', datetime.now() - startTime)

  # Save netCDF files
  attrs = {
    'description': 'MOM6 velocity climatology at {:g} m'.format(args.drifter_depth),
    'start_date': args.start_date,
    'end_date': args.end_date,
    'casename': args.casename,
  }
  for freq, ds_out in [('ann', ds_ann), ('mon', ds_mon)]:
    # the scalar z_l left by the vertical interpolation is stored as depth
    ds_out = ds_out.drop_vars('z_l').assign_coords(depth=args.drifter_depth)
    add_global_attrs(ds_out, attrs)
    fout = '{}/{}_velocity_{}_climo_{:g}m.nc'.format(ocn_diag_root, args.casename, freq,
                                                     args.drifter_depth)
    ds_out.to_netcdf(fout)
    print('Saved:', fout)

  release_workers(parallel, cluster, client)

if __name__ == '__main__':
  main()
