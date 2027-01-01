#!/usr/bin/env python

import numpy as np
import dask
import warnings
import xarray as xr
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from datetime import datetime
from xgcm import Grid
from mom6_tools.jobqueue import get_cluster, release_workers
from mom6_tools.cli import get_parser
from mom6_tools.m6toolbox import time_mean, add_global_attrs
from mom6_tools.DiagsCase import DiagsCase

def parse_args():
  parser = get_parser(description='''Compute annual and monthly climatologies of the eastward (uo) and northward
                      (vo) velocities (rotated from the model grid directions to true east and north)
                      and speed from MOM6 z-level output, at the depth of the NOAA drifter
                      climatology (15 m by default), save them to netCDF files and plot the annual mean speed.''')
  parser.add_argument('-drifter_depth', '--drifter_depth', type=float, default=None,
                      help='''Depth (m) at which model velocities are compared with the drifters. \
                              Default is to use the value set in Obs:Drifter_depth in diag_config_yml_path \
                              (15.0 if not set)''')
  return parser.parse_args()

def drifter_speed_cmap():
  """White -> blue -> green -> yellow -> red -> black, à la Lumpkin/AOML."""
  anchors = [
    (0.00, '#ffffff'), (0.08, '#d9edf5'), (0.15, '#8ec9e0'),
    (0.25, '#3a8fc4'), (0.33, '#2f9e8f'), (0.42, '#4caf50'),
    (0.50, '#a5cf3a'), (0.58, '#f2e12a'), (0.66, '#f39c12'),
    (0.75, '#e8551f'), (0.83, '#d21e1e'), (0.91, '#7c0000'),
    (1.00, '#000000'),
  ]
  return LinearSegmentedColormap.from_list('drifter_speed', anchors, N=256)

def plot_drifter_speed(lon, lat, speed, vmax=100., extent=None,
                       title='Annual mean drifter speed (cm/s)',
                       credit='Rick Lumpkin (NOAA/AOML)', figw=15.):
  """Map of speed (cm/s) in the style of the NOAA/AOML drifter climatology.

  extent : (lon_min, lon_max, lat_min, lat_max), optional
    Map area in degrees. By default it follows the domain: a global domain (longitudes
    spanning 360 degrees) gets the drifter climatology's map, (-180, 180, -70, 82) with
    30E on both edges; a regional domain gets its own bounds, with the map centred on it.
  """
  lon, lat = np.asarray(lon), np.asarray(lat)
  if lon.ndim == 1 and speed.ndim == 2:
    lon, lat = np.meshgrid(lon, lat)

  data_crs = ccrs.PlateCarree()
  lon_min, lon_max = np.nanmin(lon), np.nanmax(lon)
  if extent is None and lon_max - lon_min < 359.:
    # Regional: centre the map on the domain and give the extent relative to that centre.
    # MOM6 geolon is continuous within a domain, so this also works across the dateline.
    lat_min, lat_max = np.nanmin(lat), np.nanmax(lat)
    pad = 0.02 * max(lon_max - lon_min, lat_max - lat_min)
    lon_c = 0.5 * (lon_min + lon_max)
    proj = ccrs.PlateCarree(central_longitude=lon_c)
    extent = (lon_min - lon_c - pad, lon_max - lon_c + pad,
              max(lat_min - pad, -90.), min(lat_max + pad, 90.))
    extent_crs = proj
  else:
    proj = ccrs.PlateCarree(central_longitude=-150)   # 30E on both edges
    if extent is None:
      extent = (-180, 180, -70, 82)
    extent_crs = data_crs

  # size the figure to the domain aspect so the map fills the frame
  r = (extent[3] - extent[2]) / (extent[1] - extent[0])
  fig, ax = plt.subplots(figsize=(figw, figw * r + 1.0),
                         subplot_kw={'projection': proj},
                         layout='constrained')

  cmap = drifter_speed_cmap()
  cmap.set_over('#000000')

  cs = ax.pcolormesh(lon, lat, speed, cmap=cmap, vmin=0, vmax=vmax,
                     shading='auto', transform=data_crs, rasterized=True)

  ax.set_extent(extent, crs=extent_crs)
  ax.add_feature(cfeature.LAND, facecolor='0.6', zorder=2)
  ax.coastlines(resolution='50m', linewidth=0.3, color='0.3', zorder=3)

  gl = ax.gridlines(draw_labels=True, linewidth=0.3, color='gray',
                    alpha=0.4, linestyle=':')
  gl.top_labels = gl.right_labels = False
  gl.xlabel_style = gl.ylabel_style = {'size': 9}

  ax.set_title(title, fontsize=14, fontweight='bold')
  if credit:
    ax.text(0.012, 0.96, credit, transform=ax.transAxes, fontsize=8,
            style='italic', va='top', zorder=4,
            bbox=dict(boxstyle='round,pad=0.3', fc='white', ec='0.7', lw=0.5))

  cbar = fig.colorbar(cs, ax=ax, orientation='vertical', extend='max',
                      shrink=0.85, pad=0.01, aspect=25)
  cbar.set_ticks(np.arange(0, vmax + 1, 10))
  return fig, ax

def main():
  # Get options
  args = parse_args()

  # Read in the yaml file and args
  dcase = DiagsCase(args.diag_config_yml_path)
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
  if args.debug:
    print('Number of files   :', len(args.monthly))

  # read grid info
  grd_xr = dcase.get_grid(xrformat=True)
  if 'time' in grd_xr.dims:
    grd_xr = grd_xr.squeeze('time', drop=True)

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
  xgcm_grid = Grid(grd_xr, coords=coords,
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

  # Rotate from the model grid directions to true east and north (they differ where the
  # grid is curved, e.g. north of ~65N on tripolar grids). Speed is not changed by this.
  # MOM6 maps east/north to grid components with u_grid = cos_rot*u_east + sin_rot*v_north
  # and v_grid = cos_rot*v_north - sin_rot*u_east; the inverse is used here.
  if 'sin_rot' in grd_xr and 'cos_rot' in grd_xr:
    sin_rot, cos_rot = grd_xr['sin_rot'], grd_xr['cos_rot']
    uo_center, vo_center = ((cos_rot*uo_center - sin_rot*vo_center).rename('uo'),
                            (sin_rot*uo_center + cos_rot*vo_center).rename('vo'))
    rotated = True
  else:
    warnings.warn('sin_rot/cos_rot not found in the static file: uo and vo are saved '
                  'in the model grid directions, not rotated to east and north.')
    rotated = False

  ds_centered = xr.Dataset({'uo': uo_center, 'vo': vo_center, 'speed': speed})
  ds_centered = ds_centered.assign_coords(time=ds_sel.time)
  ds_centered = ds_centered.assign_coords(z_l=ds_sel.z_l)
  print('Time elapsed: ', datetime.now() - startTime)

  # Vertical interpolation to the drifter depth, before the time means: both are linear
  # (and the land mask does not change in time), so the order does not change the result.
  # Speed is not linear in uo and vo, so it is computed on each level above, before this.
  print('Interpolating to {} m...'.format(args.drifter_depth))
  ds_centered = ds_centered.interp(z_l=args.drifter_depth)

  # Annual climatology (mean of the day-weighted annual means) and monthly climatology,
  # computed together so the data are read only once
  print('Computing annual and monthly climatologies...')
  startTime = datetime.now()
  ds_ann, ds_mon = dask.compute(time_mean(ds_centered, args.start_date, args.end_date),
                                ds_centered.groupby('time.month').mean('time'))
  print('Time elapsed: ', datetime.now() - startTime)

  # Save netCDF files
  attrs = {
    'description': 'MOM6 velocity climatology at {:g} m'.format(args.drifter_depth),
    'start_date': args.start_date,
    'end_date': args.end_date,
    'casename': args.casename,
  }
  # grid fields, so the files can be plotted and compared without the model grid files
  area = grd_xr['areacello'] if 'areacello' in grd_xr else grd_xr['area_t']
  grid_vars = {'geolon': grd_xr['geolon'], 'geolat': grd_xr['geolat'],
               'areacello': area.rename('areacello')}
  if rotated:
    var_attrs = {'uo': {'long_name': 'Eastward velocity', 'units': 'm s-1'},
                 'vo': {'long_name': 'Northward velocity', 'units': 'm s-1'}}
  else:
    var_attrs = {'uo': {'long_name': 'Velocity along the model grid x-direction', 'units': 'm s-1'},
                 'vo': {'long_name': 'Velocity along the model grid y-direction', 'units': 'm s-1'}}
  var_attrs['speed'] = {'long_name': 'Speed', 'units': 'm s-1'}
  for freq, ds_out in [('ann', ds_ann), ('mon', ds_mon)]:
    # the scalar z_l left by the vertical interpolation is stored as depth
    ds_out = ds_out.drop_vars('z_l').assign_coords(depth=args.drifter_depth)
    ds_out.depth.attrs = {'long_name': 'Depth', 'units': 'm', 'positive': 'down'}
    for var, va in var_attrs.items():
      ds_out[var].attrs = va
    ds_out = ds_out.assign_coords(geolon=grid_vars['geolon'], geolat=grid_vars['geolat'])
    ds_out['areacello'] = grid_vars['areacello']
    add_global_attrs(ds_out, attrs)
    fout = '{}/{}_velocity_{}_climo_{:g}m.nc'.format(ocn_diag_root, args.casename, freq,
                                                     args.drifter_depth)
    ds_out.to_netcdf(fout)
    print('Saved:', fout)

  # Map of the annual mean speed, in the style of the drifter climatology
  if args.savefigs:
    fig, ax = plot_drifter_speed(grd_xr['geolon'], grd_xr['geolat'], ds_ann['speed']*100,
                                 title='Annual mean speed at {:g} m (cm/s)'.format(args.drifter_depth),
                                 credit=args.label)
    fname = '{}{}_speed_ann_{:g}m.png'.format(args.pngdir, args.casename, args.drifter_depth)
    plt.savefig(fname)
    plt.close(fig)
    print('Saved:', fname)

  release_workers(parallel, cluster, client)

if __name__ == '__main__':
  main()
