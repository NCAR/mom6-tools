#!/usr/bin/env python

"""
Functions used to calculate the drift of scalars within defined regions and globally.
"""

import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
from mom6_tools.m6toolbox import genBasinMasks, add_global_attrs, weighted_temporal_mean
from mom6_tools.m6toolbox import check_vertical_levels
from mom6_tools.m6plot import ztplot
from mom6_tools.DiagsCase import DiagsCase
from datetime import datetime
from mom6_tools.jobqueue import add_jobqueue_args, get_cluster, release_workers
from collections import OrderedDict
import os, intake, dask, nc_time_axis, warnings
import gsw

try: import argparse
except: raise Exception('This version of python is not new enough. python 2.7 or newer is required.')

def options():
  parser = argparse.ArgumentParser(description='''Compute horizontal drift and/or RMS: model versus \
                      observations, or versus the model's own mean over reference years (--obs self).''')
  parser.add_argument('diag_config_yml_path', type=str, help='''Full path to the yaml file  \
                      with metadata for the experiment to be processed.''')
  parser.add_argument('var', type=str, choices=['thetao', 'so', 'sigma2'],
                      help='''Name of variable to be processed: thetao, so or sigma2. sigma2 (potential \
                              density referenced to 2000 dbar, minus 1000 kg m-3) is the model's monthly \
                              rhopot2 minus 1000 if available, or computed with gsw from the monthly thetao \
                              and so if rhopot2 is not available; for observation datasets, it is computed \
                              from the climatological thetao and so.''')
  parser.add_argument('--drift', action='store_true',
                      help='''Compute drift. Default is False''')
  parser.add_argument('--rms', action='store_true',
                      help='''Compute rms. Default is False''')
  parser.add_argument('-nw','--number_of_workers',  type=int, default=0,
                      help='''Number of workers to use. Default=0 (serial).''')
  parser.add_argument('-b','--basin',  type=str, default='',
                      help='''Read basin code from file. Default is empty, \
                              which will generate basin code using genBasinMasks.''')
  parser.add_argument('-o','--obs', type=str, default=None,
                      help='''Name of the observational dataset in the oce-catalog to compare against,  \
                              or 'self' to compare against the model's own mean over reference years.  \
                              Default is to use the value set in Obs:Drift in diag_config_yml_path,  \
                              then Obs:WOA, and then woa-2018-tx2_3v2-annual-all if neither is set.''')
  parser.add_argument('--ref_year_start', type=int, default=1,
                      help='''First reference year if --obs self is used. Default is 1.''')
  parser.add_argument('--ref_year_end', type=int, default=20,
                      help='''Last reference year if --obs self is used. Default is 20.''')
  parser.add_argument('--monthly', action=argparse.BooleanOptionalAction, default=None,
                      help='''Use monthly model output (--monthly) or annual means weighted by days \
                              in each month (--no-monthly). Default is set by TS: annual_mean in \
                              diag_config_yml_path (annual means if not set).''')
  parser.add_argument('-debug', help='''Add priting statements for debugging purposes''', action="store_true")
  add_jobqueue_args(parser)
  cmdLineArgs = parser.parse_args()
  return cmdLineArgs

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

def HorizontalMeanRmse_da(var, dims=('yh', 'xh'), weights=None, basins=None, debug=False,
                          compute=True):
  """
  Wrapper for computing weighted horizontal root-mean-square error for DataArrays.
  This function includes the option to provide Basins masks, which returns RMSe
  for each basin provided.

  Parameters
  ----------

  var : xarray.DataArray
    Difference between the actual values and predicted values (model - obs, or residual).

  dims : tuple, str
    Dimensions over which to apply average. Default is ('yh', 'xh').

  weights : xarray.DataArray, optional
      weights to apply. It can be a masked array.

  basins : xarray.DataArray, optional
      Basins mask to apply. If True, returns horizontal mean RMSE for each basin provided. \
      Basins must be generated by genBasinMasks. Default is False.

  debug : boolean, optional
    If true, print stuff for debugging. Default is False.

  compute : boolean, optional
    If True, compute the result before returning it. If False, return it lazily,
    e.g. to compute several results together with dask.compute. Only applies when
    weights are provided. Default is True.

  Returns
  -------
  reduced : DataArray or DataSet
      If Basins is provided, returns an DataSet with horizontal mean RMS. Otherwise,
       returns a DataArray.
  """
  check_dims(var,dims)

  if basins is not None and weights is None:
    raise ValueError("Basin masks can only be applied if weights are provided.")

  if weights is None:
    return rms_da(var)
  else:
    if basins is None:
      # global reduction
      if not isinstance(weights, xr.DataArray):
        raise ValueError("weights must be a DataArray")

      check_dims(weights, dims)

      total_weights = weights.sum(dim=dims)
      if debug: print('total weights is:', total_weights.values)
      out = rms_da(var, weights=weights, weights_sum=total_weights)
      if debug: print('rms is:', out)

    else:
      # regional reduction
      if 'region' not in basins.coords:
        raise ValueError("Regions does not have coordinate region. Please use genBasinMasks \
                          to construct the basins mask.")
      if len(weights.shape)!=3:
        raise ValueError("If basins is provided, weights must be a 3D array.")

      if len(basins.shape)!=3:
        raise ValueError("Regions must be a 3D array.")

      rmask_od = OrderedDict()
      for reg in basins.region:
        if debug: print('Region: ', reg)
        # construct a 3D region array
        tmp = np.repeat(basins.sel(region=reg).values[np.newaxis, :, :], len(var.z_l), axis=0)
        region3d = xr.DataArray(tmp,dims=var.dims[1::],
                                coords= {var.dims[1]: var.z_l,
                                         var.dims[2]: var.yh,
                                         var.dims[3]: var.xh})
        if debug: print('region3d:', region3d)
        # select weights to where region3d is one
        tmp_weights = weights.where(region3d == 1.0)
        total_weights = tmp_weights.sum(dim=dims)
        if debug: print('total weights is:', total_weights.values)
        rmask_od[str(reg.values)] = rms_da(var, weights=tmp_weights, weights_sum=total_weights)
        if debug: print('rms is:', rmask_od[str(reg.values)])

      out = stack_regions(rmask_od, dim=basins.dims[0])
      if debug: print(out)

    return out.compute() if compute else out

def HorizontalMeanDiff_da(var, dims=('yh', 'xh'), weights=None, basins=None, debug=False,
                          compute=True):
  """
  Wrapper for computing weighted horizontal mean difference (model - obs) for DataArrays.
  This function includes the option to provide Basins masks, which returns horizontal mean
  difference for each basin provided.

  Parameters
  ----------

  var : xarray.DataArray
    Difference between the actual values and predicted values (model - obs, or residual).

  dims : tuple, str
    Dimension(s) over which to apply average. Default is ('yh', 'xh').

  weights : xarray.DataArray
      weights to apply. It can be a masked array.

  basins : xarray.DataArray, optional
      Basins mask to apply. If True, returns horizontal mean difference for each basin provided.
      Basins must be generated by genBasinMasks. Default is False.

  debug : boolean, optional
    If true, print stuff for debugging. Default False

  compute : boolean, optional
    If True, compute the result before returning it. If False, return it lazily,
    e.g. to compute several results together with dask.compute. Only applies when
    weights are provided. Default is True.

  Returns
  -------
  reduced : DataArray or DataSet
      If Basins is provided, returns an DataSet with horizontal mean difference. Otherwise,
       returns a DataArray.
  """
  check_dims(var,dims)
  if basins is not None and weights is None:
    raise ValueError("Basin masks can only be applied if weights are provided.")

  if weights is None:
    return  var.mean(dim=dims)
  else:
    rmask_od = OrderedDict()
    if basins is None:
      # global reduction
      if not isinstance(weights, xr.DataArray):
        raise ValueError("weights must be a DataArray")
      check_dims(weights,dims)
      total_weights = weights.sum(dim=dims)
      if debug: print('total weights is:', total_weights.values)
      out = mean_da(var, dims, weights=weights, weights_sum=total_weights)
      if debug: print('horizontal mean is:', out)
    else:
      # regional reduction
      if 'region' not in basins.coords:
        raise ValueError("Regions does not have coordinate region. Please use genBasinMasks \
                          to construct the basins mask.")
      if len(weights.shape)!=3:
        raise ValueError("If basins is provided, weights must be a 3D array.")

      if len(basins.shape)!=3:
        raise ValueError("Regions must be a 3D array.")

      for reg in basins.region:
        if debug: print('Region: ', reg)
        # construct a 3D region array
        tmp = np.repeat(basins.sel(region=reg).values[np.newaxis, :, :], len(var.z_l), axis=0)
        region3d = xr.DataArray(tmp,dims=var.dims[1::],
                                coords= {var.dims[1]: var.z_l,
                                         var.dims[2]: var.yh,
                                         var.dims[3]: var.xh})
        if debug: print('region3d:', region3d)
        # select weights to where region3d is one
        tmp_weights = weights.where(region3d == 1.0)
        total_weights = tmp_weights.sum(dim=dims)
        if debug: print('total weights is:', total_weights.values)
        rmask_od[str(reg.values)] = mean_da(var, dims, weights=tmp_weights, weights_sum=total_weights)
        if debug: print('horizontal mean is:', rmask_od[str(reg.values)])

      out = stack_regions(rmask_od, dim=basins.dims[0])
      if debug: print(out)

    return out.compute() if compute else out

def stack_regions(rmask_od, dim):
  '''
  Stack the regional results in rmask_od (region name -> DataArray) along a new
  dimension dim, without computing them. Assigning each region into a numpy array
  instead would compute each one separately, reading all the input data once per
  region.
  '''
  out = xr.concat(list(rmask_od.values()), dim=dim, coords='minimal', compat='override')
  out[dim] = list(rmask_od.keys())
  out.attrs = {}
  return out

def min_da(da, dims=('yh', 'xh')):
  """
  Calculates the minimun value in DataArray da,

  ----------
  da : xarray.DataArray
        DataArray for which to compute the min.

  dims : tuple, str
    Dimension(s) over which to apply reduction. Default is ('yh', 'xh').

  Returns
  -------
  reduction : DataSet
      xarray.Dataset with min for da.
  """
  check_dims(da,dims)
  return da.min(dim=dims, keep_attrs=True)

def max_da(da, dims=('yh', 'xh')):
  """
  Calculates the maximum value in DataArray da.

  ----------
  da : xarray.DataArray
        DataArray for which to compute the max.

  dims : tuple, str
    Dimension(s) over which to apply reduction. Default is ('yh', 'xh').

  Returns
  -------
  reduction : DataSet
      xarray.Dataset with the max for da.
  """
  check_dims(da,dims)
  return da.max(dim=dims, keep_attrs=True)

def mean_da(da, dims=('yh', 'xh'), weights=None,  weights_sum=None):
  """
  Calculates the mean value in DataArray da (optional weighted mean).

  ----------
  da : xarray.DataArray
        DataArray for which to compute (weighted) mean.

  dims : tuple, str
    Dimension(s) over which to apply reduction. Default is ('yh', 'xh').

  weights : xarray.DataArray, optional
    weights to apply. It can be a masked array.

  weights_sum : xarray.DataArray, optional
    Total weight (i.e., weights.sum()). Only computed if not provided.

  Returns
  -------
  reduction : DataSet
      xarray.Dataset with (optionally weighted) mean for da.
  """
  check_dims(da,dims)
  if weights is not None:
    if weights_sum is None: weights_sum = weights.sum(dim=dims)
    out = ((da * weights).sum(dim=dims) / weights_sum)
    # copy attrs
    out.attrs = da.attrs
    return out
  else:
    return da.mean(dim=dims, keep_attrs=True)

def std_da(da, dims=('yh', 'xh'), weights=None,  weights_sum=None, da_mean=None):
  """
  Calculates the std in DataArray da (optional weighted std).

  ----------
  da : xarray.DataArray
        DataArray for which to compute (weighted) std.

  dims : tuple, str
    Dimension(s) over which to apply reduction. Default is ('yh', 'xh').

  weights : xarray.DataArray, optional
    weights to apply. It can be a masked array.

  weights_sum : xarray.DataArray, optional
    Total weight (i.e., weights.sum()). Only computed if not provided.

  da_mean : xarray.DataArray, optional
   Mean value in DataArray da. Only computed if not provided.

  Returns
  -------
  reduction : DataSet
      xarray.Dataset with (optionally weighted) std for da.
  """

  check_dims(da,dims)
  if weights is not None:
    if weights_sum is None:
      weights_sum = weights.sum(dim=dims)
    if da_mean is None: da_mean = mean_da(da, dims, weights, weights_sum)
    out = np.sqrt(((da-da_mean)**2 * weights).sum(dim=dims)/weights_sum)
    # copy attrs
    out.attrs = da.attrs
    return out
  else:
    return da.std(dim=dims, keep_attrs=True)

def rms_da(da, dims=('yh', 'xh'), weights=None,  weights_sum=None):
  """
  Calculates the rms in DataArray da (optional weighted rms).

  ----------
  da : xarray.DataArray
        DataArray for which to compute (weighted) rms.

  dims : tuple, str
    Dimension(s) over which to apply reduction. Default is ('yh', 'xh').

  weights : xarray.DataArray, optional
    weights to apply. It can be a masked array.

  weights_sum : xarray.DataArray, optional
    Total weight (i.e., weights.sum()). Only computed if not provided.

  Returns
  -------
  reduction : DataSet
      xarray.Dataset with (optionally weighted) rms for da.
  """

  check_dims(da,dims)
  if weights is not None:
    if weights_sum is None: weights_sum = weights.sum(dim=dims)
    out = np.sqrt((da**2 * weights).sum(dim=dims)/weights_sum)
    # copy attrs
    out.attrs = da.attrs
    return out
  else:
    return np.sqrt((da**2).mean(dim=dims, keep_attrs=True))

def check_dims(da,dims):
  """
  Checks if dims exists in ds.
  ----------
  da : xarray.DataArray
        DataArray for which to compute (weighted) min.

  dims : tuple, str
    Dimension(s) over which to apply reduction.
  """
  if dims[0] not in da.dims:
    print('dims[0], da.dims',dims[0], da.dims)
    raise ValueError("DataArray does not have dimensions given by dims[0]")
  if dims[1] not in da.dims:
    print('dims[1], da.dims',dims[1], da.dims)
    raise ValueError("DataArray does not have dimensions given by dims[1]")

  return

def myStats_da(da, weights, dims=('yh', 'xh'), basins=None, debug=False):
  """
  Calculates min, max, mean, standard deviation and root-mean-square for DataArray da
  and returns Dataset with values.

  Parameters
  ----------
  da : xarray.DataArray
        DataArray for which to compute weighted stats.

  dims : tuple, str
    Dimension(s) over which to apply reduction. Default is ('yh', 'xh').

  weights : xarray.DataArray
    weights to apply. It can be a masked array.

  basins : xarray.DataArray, optional
    Basins mask to apply. If True, returns horizontal mean RMSE for each basin provided. \
    Basins must be generated by genBasinMasks. Default is False.

  debug : boolean, optional
    If true, print stuff for debugging. Default is False.

  Returns
  -------
  reduced : DataSet
      New xarray.Dataset with min, max and weighted mean, standard deviation and
      root-mean-square for DataArray ds.
  """
  check_dims(da,dims)
  if weights is None:
    print('compute weights here')
    # compute weights here...

  rmask_od = OrderedDict()
  if basins is None:
    # global
    total_weights = weights.sum(dim=dims)
    da_min  = min_da(da, dims)
    da_max  = max_da(da, dims)
    da_mean = mean_da(da, dims, weights,  total_weights)
    da_std  = std_da(da, dims, weights,  total_weights, da_mean)
    da_rms  = rms_da(da, dims, weights,  total_weights)

    if debug: print_stats(da_min, da_max, da_mean, da_std, da_rms)

    out = stats_to_ds(da_min, da_max, da_mean, da_std, da_rms)
    # copy attrs
    out.attrs = da.attrs
    rmask_od['Global'] = out

  else:
    # aplpy reduction for each basin
    if 'region' not in basins.coords:
      raise ValueError("Regions does not have coordinate region. Please use genBasinMasks \
                        to construct the basins mask.")
    for reg in basins.region:
      if debug: print('Region: ', reg)
      # select region in the DataArray
      da_reg = da.where(basins.sel(region=reg).values == 1.0)
      # select weights to where region values are one
      tmp_weights = weights.where(basins.sel(region=reg).values == 1.0)
      total_weights = tmp_weights.sum(dim=dims)
      da_min  = min_da(da_reg , dims)
      da_max  = max_da(da_reg , dims)
      da_mean = mean_da(da_reg, dims, tmp_weights,  total_weights)
      da_std  = std_da(da_reg , dims, tmp_weights,  total_weights, da_mean)
      da_rms  = rms_da(da_reg , dims, tmp_weights,  total_weights)

      if debug:
        print_stats(da_min, da_max, da_mean, da_std, da_rms)

      out = stats_to_ds(da_min, da_max, da_mean, da_std, da_rms)
      rmask_od[str(reg.values)] = out

  return dict_to_da(rmask_od) # create dataarray using rmask_od

def print_stats(da_min, da_max, da_mean, da_std, da_rms):
  """
  Print values for debugging purposes.

  Parameters
  ----------

  da_* : xarray.DataArray
    DataArrays with min, max, std, mean, rms.
  """
  print('myStats: min(da) =' ,da_min)
  print('myStats: max(da) =' ,da_max)
  print('myStats: mean(da) =',da_mean)
  print('myStats: std(da) =' ,da_std)
  print('myStats: rms(da) =' ,da_rms)
  return

def stats_to_ds(da_min, da_max, da_mean, da_std, da_rms):
  """
  Creates a xarray.Dataset using DataArrays provided.

  Parameters
  ----------

  da_* : xarray.DataArray
    DataArrays with min, max, std, mean, rms.

  Returns
  -------
  ds : DataSet
      xarray.Dataset with min, max, mean, standard deviation and
      root-mean-square.
  """
  dim0 = da_min.dims[0]
  dim0_val = da_min[dim0]
  #if 'time' in da_min:
  #  var = np.zeros(len(da_min.time))
  #  time = da_mean['time']
  #else:
  #  var = np.zeros(1)
  #  time = np.array([0.])

  # create dataset with zeros
  ds = xr.Dataset(data_vars={ 'da_min' : ((dim0), da_min.data),
                              'da_max' : ((dim0), da_max.data),
                              'da_std' : ((dim0), da_std.data),
                              'da_rms' : ((dim0), da_rms.data),
                              'da_mean': ((dim0), da_mean.data)},
                   coords={dim0: dim0_val})
  # fill dataset with correct values
  #ds['da_mean'] = da_mean; ds['da_std'] = da_std; ds['da_rms'] = da_rms
  #ds['da_min'] = da_min; ds['da_max'] = da_max
  return ds

def dict_to_da(stats_dict):
  """
  Creates a xarray.DataArray using keys in dictionary (stats_dict).

  Parameters
  ----------

  stats_dict : OrderedDict
    Dictionary with statistics computed using function myStats_da

  Returns
  -------
  da : DataSet
      DataArray with min, max, mean, standard deviation and
      root-mean-square for different basins.
  """

  time = stats_dict[list(stats_dict.items())[0][0]].time
  basins = list(stats_dict.keys())
  stats = ['da_min', 'da_max', 'da_mean', 'da_std', 'da_rms']
  var = np.zeros((len(basins),len(stats),len(time)))
  da = xr.DataArray(var, dims=['basin', 'stats', 'time'],
                           coords={'basin': basins,
                                   'stats': stats,
                                   'time': time},)
  for reg in (basins):
    da.sel(basin=reg).sel(stats='da_min').values[:] = stats_dict[reg].da_min.values
    da.sel(basin=reg).sel(stats='da_max').values[:] = stats_dict[reg].da_max.values
    da.sel(basin=reg).sel(stats='da_mean').values[:]= stats_dict[reg].da_mean.values
    da.sel(basin=reg).sel(stats='da_std').values[:] = stats_dict[reg].da_std.values
    da.sel(basin=reg).sel(stats='da_rms').values[:] = stats_dict[reg].da_rms.values

  return da

def main(stream=False):

  # Get options
  args = options()

  # Read in the yaml file and create the case instance
  dcase = DiagsCase(args.diag_config_yml_path)
  if not args.obs: args.obs = dcase.drift
  args.ts_start_date = dcase.ts_start_date
  args.ts_end_date = dcase.ts_end_date
  if args.monthly is None: args.monthly = not dcase.annual_mean

  print('Casename is:', dcase.casename)
  print('Number of workers: ', args.number_of_workers)

  args.z = dcase.get_fnames('z', args.ts_start_date, args.ts_end_date)

  args.pngdir = dcase.create_png_dir('Drift')

  # read grid info
  grd = dcase.get_grid(xrformat=True)

  try:
    depth = grd.depth_ocean.values
  except:
    depth = grd.deptho.values

  # Get masking for different regions
  if not args.basin : args.basin = dcase.basin_file
  basins = genBasinMasks(grd.geolon.values, grd.geolat.values, depth, basin_from_file=args.basin)

  #select a few basins, namely, Global, MedSea,BalticSea,HudsonBay Arctic,
  # Pacific, Atlantic, Indian, Southern, LabSea and BaffinBay
  #basins = basin_code.isel(region=[0,4,5,6,7,8,9,10,11,12,13])
  # use all basins available
  #basins = basin_code

  # load observation data if not self-referenced
  if args.obs.lower() == 'self':
    obs = None
  else:
    catalog = intake.open_catalog(dcase.oce_cat)
    obs_ds = catalog[args.obs].to_dask()
    if args.var == 'sigma2':
      if not {'thetao', 'so'} <= set(obs_ds):
        raise ValueError(f"sigma2 needs thetao and so in the obs dataset {args.obs}.")
      obs = compute_sigma2(obs_ds[['thetao', 'so']])
      warnings.warn(f"The obs sigma2 is computed from the climatological thetao and so of "
                    f"{args.obs}, while the model sigma2 is from monthly rhopot2 (if available) "
                    f"or monthly thetao and so, and then averaged. Since density is nonlinear in temperature and salinity, "
                    f"part of the model - obs difference comes from this mismatch.")
    else:
      obs = obs_ds[args.var]

  # diff_rms
  horizontal_mean_diff_rms(grd, dcase, basins, args, obs,
                           jobqueue_config=dcase.jobqueue_config)

  print('{} was run successfully!'.format(os.path.basename(__file__)))

  return

def self_reference(args, dcase, var, parallel=False):
  '''
  Build the reference field for obs = 'self': the time mean of the model output from
  args.ref_year_start to args.ref_year_end (inclusive). If some of those years are missing,
  the available ones are used and a warning is printed.

  Parameters
  ----------
  args : object
    Object with command line options (uses args.ref_year_start and args.ref_year_end).
  dcase : case object
    Object created using mom6_tools.DiagsCase; its 'z' stream files are read.
  var : str
    Name of the variable to average. For sigma2, it is first obtained from the
    monthly rhopot2 or thetao and so (see compute_sigma2), then averaged.
  parallel : bool, optional
    Passed to xr.open_mfdataset.

  Returns
  -------
  xarray.DataArray
    Loaded 3D (z_l, yh, xh) reference field.

  Raises
  ------
  ValueError
    If ref_year_start > ref_year_end, or if the model output has no data in
    that range.
  '''
  y0, y1 = args.ref_year_start, args.ref_year_end
  if y0 > y1:
    raise ValueError(f"--ref_year_start ({y0}) must not be greater than --ref_year_end ({y1}).")
  nyrs = y1 - y0 + 1
  start_date, end_date = f'{y0:04d}-01-01', f'{y1:04d}-12-31'
  not_applicable = (f"obs is 'self' but no model output was found between {start_date} and "
                    f"{end_date} (--ref_year_start/--ref_year_end), so the 'self' option is "
                    f"not applicable for these years. Adjust the reference years, or use a "
                    f"WOA observation instead (--obs or Obs: Drift in diag_config.yml).")

  try:
    files = dcase.get_fnames('z', start_date, end_date)
  except FileNotFoundError:
    raise ValueError(not_applicable) from None

  print('Opening {} files for the self reference: {} ... {}'.format(len(files), files[0], files[-1]))
  ds = xr.open_mfdataset(files, parallel=parallel,
                         data_vars='minimal', compat='override', coords='minimal',
                         chunks={'time': 12})
  # also trims files that hold several years or have no date in their names
  ds = ds.sel(time=slice(start_date, end_date))
  if ds.sizes['time'] == 0:
    raise ValueError(not_applicable)

  if var == 'sigma2':
    ds['sigma2'] = compute_sigma2(ds)

  annual = weighted_temporal_mean(ds, var)
  nfound = annual.sizes['time']
  if nfound < nyrs:
    warnings.warn(f"obs is 'self' but only {nfound} of the {nyrs} years between {start_date} "
                  f"and {end_date} have model data. Using those {nfound} years for the "
                  f"reference. Adjust --ref_year_start/--ref_year_end, or compare against a "
                  f"WOA observation instead (--obs or Obs: Drift in diag_config.yml), to "
                  f"avoid this warning.")

  print(f'Building reference from {nfound} model years ({start_date} to {end_date})...')
  # load: the reference is a single 3D field; keeping it lazy would recompute it
  # in every downstream calculation
  ref = annual.mean('time').load()
  # years actually averaged (may be fewer than requested), for labels and metadata
  years = annual.time.dt.year.values
  ref.attrs['reference_years'] = f'{int(years.min()):04d}-{int(years.max()):04d}'

  return ref

def horizontal_mean_diff_rms(grd, dcase, basins, args, obs, jobqueue_config=None):
  '''
   Compute horizontal mean difference and rms: model versus observations,
   or the model's own mean over reference years if obs = 'self'.

   Parameters
  ----------

  grd : OrderedDict
    Dictionary with statistics computed using function myStats_da

  dcase : case object
    Object created using mom6_tools.DiagsCase.

  basins : DataArray
   Basins mask to apply. Returns horizontal mean RMSE for each basin provided.
   Basins must be generated by genBasinMasks.

  args : object
    Object with command line options.

  obs : DataArray or None
    Observed field to compare against (for sigma2, computed from the obs thetao and so).
    If None, the reference is built from the model itself with self_reference
    (years args.ref_year_start to args.ref_year_end).

  Returns
  -------
    Plots horizontal mean difference and rms for different basins.

  '''
  var = args.var
  try:
    area = grd.area_t.where(grd.wet > 0)
  except:
    area = grd.areacello.where(grd.wet > 0)

  if args.debug: print('OUTDIR:', dcase.hist_dir)

  parallel, cluster, client = get_cluster(args.number_of_workers, args=args,
                                          config=jobqueue_config)

  # read dataset
  startTime = datetime.now()
  print('Reading dataset...')
  ds1 = xr.open_mfdataset(args.z, parallel=parallel,
                          data_vars='minimal', compat='override', coords='minimal',
                          chunks={'time': 12})
  if var == 'sigma2':
    ds1['sigma2'] = compute_sigma2(ds1)
  elif var not in ds1:
    raise ValueError(f"{var} is not available in the history files of this simulation.")
  ds = ds1

  print(f'Selecting data between {args.ts_start_date} and {args.ts_end_date}...')
  ds = ds.sel(time=slice(args.ts_start_date, args.ts_end_date))

  units = ds[var].units

  if args.debug:
    print(ds)

  print('Time elasped: ', datetime.now() - startTime)

  if args.monthly:
    # Keep the native (monthly) time series
    model = ds[var]
  else:
    # Compute annual mean time series
    model = weighted_temporal_mean(ds,var)

  if obs is None:
    # Self-reference: mean of model years ref_year_start to ref_year_end, read independently
    # of the TS window. Same files as the model, so the grids already match.
    obs = self_reference(args, dcase, var, parallel=parallel)
    ref_years = obs.attrs['reference_years']
    ref_label = f'model yrs {ref_years}'                    # used in plot titles
    ref_attr = f'self (model mean, years {ref_years})'     # 'obs' attribute in netCDF files
  else:
    ref_label = 'obs'
    ref_attr = args.obs
    # set coordinates to the same as the model's
    obs['xh'] = model.xh; obs['yh'] = model.yh;

    # Match obs and model levels by index: obs and model layer depths differ by
    # rounding errors, so xarray's value-based alignment would silently drop levels.
    check_vertical_levels(obs.z_l, model.z_l)
    obs['z_l'] = model.z_l

  # compute difference
  diff = model - obs

  # construct a 3D area with land values masked
  area3d = np.repeat(area.values[np.newaxis, :, :], len(diff.z_l), axis=0)
  mask3d = xr.DataArray(area3d, dims=(diff.dims[1::]), coords= {diff.dims[1]: diff.z_l,
                                                                diff.dims[2]: diff.yh,
                                                                diff.dims[3]: diff.xh})
  area3d_masked = mask3d.where(diff[0,:] == diff[0,:])

  # HorizontalMeanDiff_da/HorizontalMeanRmse_da expect a 3D (region, yh, xh) mask;
  # basins carries a leftover length-1 'variable' dim from Dataset.to_array().
  basins3d = basins.squeeze(drop=True)

  if args.drift:
    # Horizontal Mean difference (model - obs)
    description = 'Horizontal Mean drift for {}'.format(var)
    print('\n {}...'.format(description))
    vname = '{}_drift'.format(var)
    drift = HorizontalMeanDiff_da(diff,weights=area3d_masked, basins=basins3d, debug=args.debug,
                                  compute=False).rename(vname)

  if args.rms:
    # Horizontal Mean rms (model - obs)
    description = 'Horizontal RMSE for {}'.format(var)
    print('\n {}...'.format(description))
    vname = '{}_rms'.format(var)
    rms = HorizontalMeanRmse_da(diff,weights=area3d_masked, basins=basins3d, debug=args.debug,
                                compute=False).rename(vname)

  # compute all regions, drift and rms together: one pass over the model output
  print('\n Computing...')
  startTime = datetime.now()
  if args.drift and args.rms:
    drift, rms = dask.compute(drift, rms)
  elif args.drift:
    drift = drift.compute()
  elif args.rms:
    rms = rms.compute()
  print('Time elasped: ', datetime.now() - startTime)

  release_workers(parallel, cluster, client)

  print('Saving netCDF files...')
  attrs = {'casename': dcase.casename,
           'description': description,
           'obs': ref_attr,
           'module': os.path.basename(__file__)}
  if var == 'sigma2':
    attrs['sigma2_source'] = ds['sigma2'].attrs['source']

  if args.drift:
    add_global_attrs(drift,attrs)
    drift.to_netcdf(dcase.ocn_diag_root+'/'+str(dcase.casename)+'_{}_drift.nc'.format(var))

  if args.rms:
    add_global_attrs(rms,attrs)
    rms.to_netcdf(dcase.ocn_diag_root+'/'+str(dcase.casename)+'_{}_rmse.nc'.format(var))

  if dcase.savefigs:
    # save plots
    if args.drift:
      if var == 'thetao':
        clim_diff = (-3,3)
      elif var == 'so':
        clim_diff = (-1.5,1.5)
      elif var == 'sigma2':
        clim_diff = (-1,1)

      print('Generating plots for {} drift...', str(var))
      for reg in drift.region:
        drift_reg = drift.sel(region=reg).dropna('z_l')
        if drift_reg.z_l.max() <= 1000.0:
          splitscale = None
        else:
          splitscale =  [0., -1000., -drift_reg.z_l.max()]

        savefig_diff=os.path.join(args.pngdir, str(dcase.casename)+'_'+str(reg.values)+'_{}_drift.png'.format(var))
        vname = ', {} [{}], diff (model - {})'.format(var,units,ref_label)
        ztplot(drift_reg.values, drift_reg.time.values, drift_reg.z_l.values*-1, ignore=np.nan, splitscale=splitscale,
               suptitle=dcase.casename, contour=True, title= str(reg.values) + vname,
               extend='both', colormap='dunnePM', autocenter=True, tunits='Year', show=False, clim=clim_diff,
               save=savefig_diff, interactive=True);
        plt.close('all')

    if args.rms:
      if var == 'thetao':
        clim_rms = (0,6)
      elif var == 'so':
        clim_rms = (0,3)
      elif var == 'sigma2':
        clim_rms = (0,2)

      print('Generating plots for {} rms...', str(var))
      for reg in rms.region:
        rms_reg  = rms.sel(region=reg).dropna('z_l')
        if rms_reg.z_l.max() <= 1000.0:
          splitscale = None
        else:
          splitscale =  [0., -1000., -rms_reg.z_l.max()]

        savefig_rms=os.path.join(args.pngdir, str(dcase.casename)+'_'+str(reg.values)+'_{}_rms.png'.format(var))
        vname = ', {} [{}], rms (model - {})'.format(var,units,ref_label)

        ztplot(rms_reg.values, rms_reg.time.values, rms_reg.z_l.values*-1, ignore=np.nan, splitscale=splitscale,
               suptitle=dcase.casename, contour=True, title= str(reg.values) + vname,
               extend='both', colormap='dunnePM', autocenter=False, tunits='Year', show=False, clim=clim_rms,
               save=savefig_rms, interactive=True);

        plt.close('all')
  return

if __name__ == '__main__':
  main()
