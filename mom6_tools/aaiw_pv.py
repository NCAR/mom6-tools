#!/usr/bin/env python

import io, yaml, os
import matplotlib.pyplot as plt
import numpy as np
import warnings, dask, netCDF4, intake
from datetime import datetime, date
import xarray as xr
from mom6_tools.jobqueue import get_cluster, release_workers
from mom6_tools.cli import get_parser
import momlevel as ml
from mom6_tools import m6plot
from mom6_tools.DiagsCase import DiagsCase
from mom6_tools.m6toolbox import weighted_temporal_mean_vars
from mom6_tools.m6toolbox import add_global_attrs
from mom6_tools.m6toolbox import cime_xmlquery
from mom6_tools.m6toolbox import geoslice
from mom6_tools.m6toolbox import infer_bounds
from mom6_tools.m6toolbox import standard_grid_area
from mom6_tools.MOM6grid import MOM6grid

# Fixed T/S levels shared by the model (plot_aaiw_pv) and Argo (plot_aaiw_pv_obs) figures,
# so their colorbars and contour lines can be compared directly. Values outside these
# ranges are shown by the colorbar's extend arrows.
THETAO_LEVELS = np.arange(-2., 30.01, 1.)       # degC, filled
THETAO_LINES = np.arange(-2., 30.01, 2.)        # degC, contour lines
SO_LEVELS = np.arange(33.8, 36.201, 0.1)        # psu, filled
SO_LINES = np.arange(33.8, 36.201, 0.2)         # psu, contour lines

def parse_args():
  parser = get_parser(description='''Script for computing and plotting the buoyancy contribution to potential
                      vorticity over the Pacific Sector of the Southern Ocean.
                      Acknowledgment: this script builds on work by John Krasting (NOAA/GFDL).
                      The original version can be found at:
                      https://github.com/jkrasting/mar/blob/main/src/gfdlnb/notebooks/ocean/AAIW_PV.ipynb.''')
  return parser.parse_args()

def main(stream=False):
  # Get options
  args = parse_args()
  # No debug options currently
  if args.debug:
    print('Debugging is on. No verbose printing statements have been added yet, but this flag is reserved for future use.')

  # Read in the yaml file and args
  dcase = DiagsCase(args.diag_config_yml_path)
  ocn_diag_root = dcase.ocn_diag_root
  nw = args.number_of_workers

  args.casename = dcase.casename

  print('Casename is:', args.casename)
  print('Number of workers to be used:', nw)

  # set avg dates and other params
  if not args.start_date : args.start_date = dcase.start_date
  if not args.end_date : args.end_date = dcase.end_date
  args.monthly = dcase.get_fnames('z', args.start_date, args.end_date)
  args.savefigs = dcase.savefigs
  args.label = dcase.label
  args.pngdir = dcase.create_png_dir('AAIW_PV') + '/'

  # read grid info
  grd = dcase.get_grid(xrformat=True)

  try:
    depth = grd.depth_ocean
  except:
    depth = grd.deptho

  # Coriolis
  coriolis = ml.derived.calc_coriolis(grd.geolat)

  parallel, cluster, client = get_cluster(nw, args=args,
                                          config=dcase.jobqueue_config)

  def preprocess(ds):
    ''' Return a dataset desired variables'''
    variables = ['thetao', 'so', 'volcello']
    return ds[variables]

  print('Reading dataset...')
  startTime = datetime.now()

  ds = xr.open_mfdataset(args.monthly, parallel=parallel, \
                             combine="nested", concat_dim="time", \
                             preprocess=preprocess,use_cftime=True).chunk({"time": 12})

  print('Time elasped: ', datetime.now() - startTime)

  print('Selecting data between {} and {}...'.format(args.start_date, args.end_date))
  startTime = datetime.now()
  ds_sel = ds.sel(time=slice(args.start_date, args.end_date))
  print('Time elasped: ', datetime.now() - startTime)

  attrs =  {
         'description': 'Annual mean thetao, so and volcello',
         'reduction_method': 'annual mean weighted by days in each month',
         'casename': args.casename
         }

  print('Computing annual means...')
  startTime = datetime.now()
  ds_ann =  weighted_temporal_mean_vars(ds_sel,attrs=attrs)
  print('Time elasped: ', datetime.now() - startTime)

  print('Computing time mean...')
  startTime = datetime.now()
  ds_mean = ds_ann.mean('time').load()
  print('Time elasped: ', datetime.now() - startTime)

  # N2 and PV
  zeta = 0.0
  n2 = ml.derived.calc_n2(ds_mean.thetao, ds_mean.so)
  pv = ml.derived.calc_pv(zeta, coriolis, n2, interp_n2=False, units="cm")
  pv = pv.transpose("z_l", "yh", "xh")
  pv = pv.load()

  # Add the latitude and longitude as new coordinates to the pv DataArray
  pv = pv.assign_coords({
    "latitude": (("yh", "xh"), grd.geolat.data),
    "longitude": (("yh", "xh"), grd.geolon.data)
  })
  ds_mean = ds_mean.assign_coords({
    "latitude": (("yh", "xh"), grd.geolat.data),
    "longitude": (("yh", "xh"), grd.geolon.data)
  })

  levels, colors = ml.util.get_pv_colormap()
  pv = geoslice(pv, x=(-180,-70),y=(-65,0), xcoord="longitude", ycoord="latitude")
  yindex = pv.latitude.mean("xh")

  # Calcualte volume
  volcello = geoslice(ds_mean.volcello, x=(-180,-70),y=(-65,0),
                             xcoord="longitude", ycoord="latitude")
  volume = xr.where(pv > 60.0, volcello, np.nan).sel(z_l=slice(700, None)).sum()
  volume = volume.load()

  # Make zonal mean plot
  pv = pv.weighted(grd.areacello.fillna(0)).mean("xh")
  pv = pv.transpose("z_l", "yh")

  # T and S: same region and zonal mean as pv
  ts = {}
  for var in ['thetao', 'so']:
    da = geoslice(ds_mean[var], x=(-180,-70),y=(-65,0),
                  xcoord="longitude", ycoord="latitude")
    da = da.weighted(grd.areacello.fillna(0)).mean("xh")
    ts[var] = da.transpose("z_l", "yh").load()

  # plot
  args.label = args.label + ', average between ' + args.start_date + ' and ' + args.end_date
  plot_aaiw_pv(yindex, pv.z_l, pv, ts['thetao'], ts['so'], volume, levels, colors, args)

  description = 'buoyancy contribution to potential vorticity over the Pacific Sector of the Southern Ocean'
  attrs = {'description': description,
           'unit': 'cm2 s-1',
           'start_date': args.start_date,
           'end_date': args.end_date}
  add_global_attrs(pv,attrs)
  pv = pv.rename('pv')
  print('Saving netCDF files...')
  pv.to_netcdf(ocn_diag_root+'/'+str(args.casename)+'_AAIW_PV.nc')

  ds_ts = xr.Dataset(ts)
  attrs = {'description': 'zonal mean potential temperature and salinity over the Pacific Sector of the Southern Ocean',
           'start_date': args.start_date,
           'end_date': args.end_date}
  add_global_attrs(ds_ts,attrs)
  ds_ts.to_netcdf(ocn_diag_root+'/'+str(args.casename)+'_AAIW_TS.nc')

  release_workers(parallel, cluster, client)

  print('{} was run successfully!'.format(os.path.basename(__file__)))
  return

def plot_aaiw_formation(mld, sst, sss, mld_obs, sst_obs, sss_obs, geolon, geolat, wet, area, label,
                        obs_label='Observations (de Boyer 2023 MLD, WOA18)', mld_min=300.,
                        sig1_range=(31.6, 31.9), fname=None):
  """Map where AAIW forms: September mixed layer depth with the Aug-Sep surface sigma1 contours of the AAIW range
  (sig1_range and its midpoint), model next to observations, south of 30S. Deep late-winter mixed layers inside
  the outcrop band ventilate AAIW densities. All inputs are 2D numpy arrays on the model grid; sst/sss are Aug-Sep
  means (potential temperature, practical salinity). Prints the area with MLD > mld_min inside the band and its
  split between the SE Pacific (130W-70W) and the rest of the Pacific (150E-130W). Returns those numbers.
  The figure is saved to fname only if fname is given; by default (fname=None) it is only drawn."""
  import gsw
  import cartopy.crs as ccrs
  from matplotlib.colors import ListedColormap
  geolat = np.asarray(geolat, dtype=float); geolon = np.asarray(geolon, dtype=float)
  rows = np.where((np.nan_to_num(geolat, nan=0.) < -30).any(axis=1))[0]
  sl = slice(int(rows.min()), int(rows.max()) + 1)
  lat, lon = geolat[sl].copy(), geolon[sl].copy()
  ok = np.isfinite(lat) & np.isfinite(lon)   # fill land-block coordinates (raw geolon is continuous along rows)
  lat = np.where(ok, lat, np.nanmedian(lat, axis=1, keepdims=True))
  lon = np.where(ok, lon, np.nanmedian(lon, axis=0, keepdims=True))
  wet, area = np.asarray(wet)[sl] > 0, np.nan_to_num(np.asarray(area)[sl])

  def sig1(T, S):
    SA = gsw.SA_from_SP(np.asarray(S)[sl], 0., lon, lat)
    return gsw.sigma1(SA, gsw.CT_from_pt(SA, np.asarray(T)[sl]))

  panels = [(label, np.asarray(mld)[sl], sig1(sst, sss)), (obs_label, np.asarray(mld_obs)[sl], sig1(sst_obs, sss_obs))]
  levs = [sig1_range[0], 0.5 * (sig1_range[0] + sig1_range[1]), sig1_range[1]]
  proj = ccrs.SouthPolarStereo(central_longitude=-110)
  fig, axs = plt.subplots(1, 2, figsize=(14, 7.2), subplot_kw=dict(projection=proj), constrained_layout=True)
  out = {}
  lon360 = lon % 360
  for ax, (title, m, s1) in zip(axs, panels):
    ax.set_extent([-180, 180, -75, -30], ccrs.PlateCarree())
    pc = ax.pcolormesh(lon, lat, np.ma.masked_where(~wet | ~np.isfinite(m), m), vmin=0, vmax=600,
                       cmap='cubehelix_r', transform=ccrs.PlateCarree(), shading='nearest')
    cs = ax.contour(lon, lat, np.ma.masked_where(~wet, s1), levels=levs, colors=['#1f77b4', 'k', '#d62728'],
                    linewidths=[1.2, 1.6, 1.2], transform=ccrs.PlateCarree())
    ax.clabel(cs, fmt='%.2f', fontsize=8)
    ax.pcolormesh(lon, lat, np.ma.masked_where(wet, np.ones_like(lat)), cmap=ListedColormap(['0.8']),
                  transform=ccrs.PlateCarree(), shading='nearest', zorder=3)   # model land mask, no Natural Earth download
    ax.gridlines(draw_labels=False, lw=0.3, color='0.5')
    ax.set_title(title, fontsize=11)
    sel = wet & np.isfinite(m) & (m > mld_min) & (s1 >= sig1_range[0]) & (s1 <= sig1_range[1])
    tot = area[sel].sum()
    sep = area[sel & (lon360 >= 230) & (lon360 <= 290)].sum()
    cpac = area[sel & (lon360 >= 150) & (lon360 < 230)].sum()
    out[title] = dict(area_Mkm2=tot / 1e12, se_pacific=sep / max(tot, 1.), central_pacific=cpac / max(tot, 1.))
    print('{}: MLD > {:.0f} m inside sigma1 {}-{}: {:.2f} million km2 ({:.0%} SE Pacific 130W-70W, '
          '{:.0%} 150E-130W)'.format(title, mld_min, sig1_range[0], sig1_range[1], tot / 1e12,
                                     sep / max(tot, 1.), cpac / max(tot, 1.)))
  fig.colorbar(pc, ax=axs, shrink=0.7, label='September mixed layer depth (m)')
  fig.suptitle(r'Where AAIW forms: deep late-winter mixed layers where the surface density is in the AAIW range '
               r'(Aug-Sep surface $\sigma_1$ contours {:.2f} / {:.2f} / {:.2f})'.format(*levs), fontsize=11)
  if fname:
    plt.savefig(fname, bbox_inches='tight')
  return out

def plot_aaiw_pv_obs(dsobs, levels, colors):
  '''Compute and plot the buoyancy contribution to potential \
    vorticity over the Pacific Sector of the Southern Ocean using \
    dsobs.'''

  dsobs = dsobs.sel(xh=slice(180, 290)).sel(yh=slice(None, 0))
  zeta = 0.0
  coriolis = ml.derived.calc_coriolis(dsobs.geolat)
  n2 = ml.derived.calc_n2(dsobs.thetao, dsobs.so)
  pv = ml.derived.calc_pv(zeta, coriolis, n2, interp_n2=False, units="cm")
  pv = pv.transpose("z_l", "yh", "xh")

  # Infer cell bounds
  lat = pv.geolat[:, 0].values
  lon = pv.geolon[0, :].values
  lat_b = infer_bounds(lat)
  lon_b = infer_bounds(lon)

  # Calculate cell area
  area = standard_grid_area(lat_b, lon_b)
  area = xr.DataArray(area, dims=("yh", "xh"), coords={"yh": pv.yh, "xh": pv.xh})

  # Calculate cell volume
  depth = (area * 0.0) + dsobs.z_i[-1]
  dz = ml.derived.calc_dz(dsobs.z_l, dsobs.z_i, depth)
  volcello = dz * area

  # Volume of high-PV water
  volume = xr.where(pv > 60.0, volcello, np.nan).sel(z_l=slice(700, None)).sum()

  print(f"Volume of water with PV > 60 cm-2 s-1: {float(volume)/1.0e15} x 1.0e^15")

  # Take the zonal mean
  pv = pv.weighted(area).mean("xh")

  fig = plt.figure(figsize=(8, 4), dpi=100)
  ax = plt.subplot(1, 1, 1)
  cb = ax.contourf(dsobs.yh, dsobs.z_l, pv, levels=levels, colors=colors)
  cs = ax.contour(
      dsobs.yh, dsobs.z_l, pv, levels=levels, colors=["k"], linewidths=0.4
  )
  ax.set_ylim(0, 1800.0)
  ax.invert_yaxis()

  _ = ax.set_xlabel("Latitude [deegrees]\n(Averaged over 180W to 70W)")
  _ = ax.set_ylabel("Depth [m]")

  ax.hlines(
      700,
      pv.yh.min(),
      pv.yh.max(),
      colors="blue",
      linestyles="dashed",
      linewidths=0.7,
  )

  ax.clabel(cs)

  _ = ax.text(
      0.0,
      1.06,
      r"Buoyancy Contribution to PV:  $(f * N^2)/g$",
      transform=ax.transAxes,
      fontsize=12,
      weight="bold",
  )

  _ = ax.text(
      0.0,
      1.015,
      r"Roemmich and Gilson Gridded Argo Climatology - 2004 to 2018",
      transform=ax.transAxes,
      fontsize=10,
      style="italic",
  )

  plt.colorbar(cb, ticks=[5, 20, 60, 80, 100, 200], label=r"cm$^{-2}$ s$^{-1}$")

  # T & S
  thetao = dsobs.thetao.weighted(area).mean("xh").sel(z_l=slice(0,1800.))
  so = dsobs.so.weighted(area).mean("xh").sel(z_l=slice(0,1800.))

  fig, ax = plt.subplots(1, 2, figsize=(14, 6), sharey=True)

  # Plot potential temperature
  cf1 = ax[0].contourf(thetao.yh, -thetao.z_l, thetao, levels=THETAO_LEVELS, cmap='RdYlBu_r', extend='both')
  c1 = ax[0].contour(thetao.yh, -thetao.z_l, thetao, levels=THETAO_LINES, colors='k', linewidths=0.5)
  ax[0].clabel(c1, inline=True, fontsize=8)
  ax[0].set_ylabel('Depth (m)')
  ax[1].set_xlabel('Latitude')
  ax[0].set_title('Potential Temperature (°C)')
  ax[0].invert_yaxis()
  plt.colorbar(cf1, ax=ax[0], label='Thetao (°C)', orientation='horizontal')

  # Plot salinity
  cf2 = ax[1].contourf(so.yh, -so.z_l, so, levels=SO_LEVELS, cmap='viridis', extend='both')
  c2 = ax[1].contour(so.yh, -so.z_l, so, levels=SO_LINES, colors='k', linewidths=0.5)
  ax[1].clabel(c2, inline=True, fontsize=8)
  ax[1].set_xlabel('Latitude')
  ax[1].set_title('Salinity (PSU)')
  ax[1].invert_yaxis()
  plt.colorbar(cf2, ax=ax[1], label='Salinity (PSU)', orientation='horizontal')
  plt.suptitle('Roemmich and Gilson Gridded Argo Climatology - 2004 to 2018',fontsize=10)
  # Adjust layout for clarity
  plt.tight_layout()

  return

def plot_aaiw_pv(y, zl, pv, thetao, so, volume, levels, colors, args):

  print(f"Volume of water with PV > 60 cm-2 s-1: {float(volume/1.0e15)} x 1.0e^15")

  fig = plt.figure(figsize=(8, 4), dpi=100)
  ax = plt.subplot(1, 1, 1)
  cb = ax.contourf(y, zl, pv, levels=levels, colors=colors)
  cs = ax.contour(y, zl, pv, levels=levels, colors=["k"], linewidths=0.4)
  ax.set_ylim(0, 1800.0)
  ax.invert_yaxis()

  _ = ax.set_xlabel("Latitude [deegrees]\n(Averaged over 180W to 70W)")
  _ = ax.set_ylabel("Depth [m]")

  ax.hlines(
    700, y.min(), y.max(), colors="blue", linestyles="dashed", linewidths=0.7
  )

  ax.clabel(cs)

  _ = ax.text(
    0.0,
    1.06,
    r"Buoyancy Contribution to PV:  $(f * N^2)/g$",
    transform=ax.transAxes,
    fontsize=12,
    weight="bold",
  )

  _ = ax.text(
    0.0,
    1.015,
    args.label,
    transform=ax.transAxes,
    fontsize=10,
    style="italic",
  )

  plt.colorbar(cb, ticks=[5, 20, 60, 80, 100, 200], label=r"cm$^{-2}$ s$^{-1}$")
  if args.savefigs:
    fname = args.pngdir + str(args.casename)+'_AAIW_PV.png'
    plt.savefig(fname, bbox_inches='tight')
  plt.close(fig)

  # T & S
  thetao = thetao.sel(z_l=slice(0, 1800.))
  so = so.sel(z_l=slice(0, 1800.))

  fig, ax = plt.subplots(1, 2, figsize=(14, 6), sharey=True)

  # Plot potential temperature
  cf1 = ax[0].contourf(y, thetao.z_l, thetao, levels=THETAO_LEVELS, cmap='RdYlBu_r', extend='both')
  c1 = ax[0].contour(y, thetao.z_l, thetao, levels=THETAO_LINES, colors='k', linewidths=0.5)
  ax[0].clabel(c1, inline=True, fontsize=8)
  ax[0].set_ylabel('Depth (m)')
  ax[0].set_xlabel('Latitude')
  ax[0].set_title('Potential Temperature (°C)')
  plt.colorbar(cf1, ax=ax[0], label='Thetao (°C)', orientation='horizontal')

  # Plot salinity
  cf2 = ax[1].contourf(y, so.z_l, so, levels=SO_LEVELS, cmap='viridis', extend='both')
  c2 = ax[1].contour(y, so.z_l, so, levels=SO_LINES, colors='k', linewidths=0.5)
  ax[1].clabel(c2, inline=True, fontsize=8)
  ax[1].set_xlabel('Latitude')
  ax[1].set_title('Salinity (PSU)')
  plt.colorbar(cf2, ax=ax[1], label='Salinity (PSU)', orientation='horizontal')

  # sharey=True, so inverting once flips both panels
  ax[0].invert_yaxis()
  plt.suptitle(args.label, fontsize=10)
  plt.tight_layout()

  if args.savefigs:
    fname = args.pngdir + str(args.casename)+'_AAIW_TS.png'
    plt.savefig(fname, bbox_inches='tight')
  plt.close(fig)

if __name__ == '__main__':
  main()

