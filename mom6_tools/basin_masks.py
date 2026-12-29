"""
Basin and region masks for MOM6 grids: genBasinMasks() and the helper
functions it uses (ice9 flood fill, nearest grid point, line tests).
"""
import numpy as np
import xarray as xr
from collections import OrderedDict

def ice9it(i, j, depth, minD=0.):
  """
  Recursive implementation of "ice 9".
  Returns 1 where depth>minD and is connected to depth[j,i], 0 otherwise.
  """
  wetMask = 0*depth

  (nj,ni) = wetMask.shape
  stack = set()
  stack.add( (j,i) )
  while stack:
    (j,i) = stack.pop()
    if wetMask[j,i] or depth[j,i] <= minD: continue
    wetMask[j,i] = 1

    if i>0: stack.add( (j,i-1) )
    else: stack.add( (j,ni-1) ) # Periodic beyond i=0

    if i<ni-1: stack.add( (j,i+1) )
    else: stack.add( (j,0) ) # Periodic beyond i=ni-1

    if j>0: stack.add((j-1,i))

    if j<nj-1: stack.add( (j+1,i) )
    else: stack.add( (j,ni-1-i) ) # Tri-polar fold beyond j=nj-1

  return wetMask

def ice9(x, y, depth, xy0):
  ji = nearestJI(x, y, xy0[0], xy0[1])
  return ice9it(ji[1], ji[0], depth)

def nearestJI(x, y, x0, y0):
  """
  Find (j,i) of cell with center nearest to (x0,y0).
  """
  return np.unravel_index( ((x-x0)**2 + (y-y0)**2).argmin() , x.shape)

def southOf(x, y, xy0, xy1):
  """
  Returns 1 for point south/east of the line that passes through xy0-xy1, 0 otherwise.
  """
  x0 = xy0[0]; y0 = xy0[1]; x1 = xy1[0]; y1 = xy1[1]
  dx = x1 - x0; dy = y1 - y0
  Y = (x-x0)*dy - (y-y0)*dx
  Y[Y>=0] = 1; Y[Y<=0] = 0
  return Y

def genBasinMasks(x=None,y=None,depth=None,verbose=False, xda=True, basin_from_file=None):
  """
  Returns masking for different regions.

  Parameters
  ----------
  x : 2D array
    Longitude

  y : 2D array
    Latitude

  depth : 2D array
    Ocean depth. Masked values must be set to zero.

  verbose : boolean, optional
    If True, print some stuff. Default is false.

  xda : boolean, optional
    If True, returns a region-labeled xarray DataArray. If False, returns a plain
    2D array of numeric basin codes. Note: codes 12-17 are overlapping sub-regions
    and can only be represented when xda=True. They are absent from the plain array.
    Default is true.

  basin_from_file : str, optional
    Path to a netCDF file with pre-computed basin masks (e.g. saved from a previous
    genBasinMasks(..., xda=True) call). When given, x/y/depth are ignored and the
    masks are loaded from this file instead of being computed. Requires xda=True.
    Default is None.

  Returns
  -------
  """
  if basin_from_file:
    if not xda:
      raise ValueError("basin_from_file requires xda=True.")
    return xr.open_dataset(basin_from_file).to_array().squeeze(drop=True)

  # Work with plain numpy arrays internally: the boolean-mask assignments below
  # (e.g. depth[np.isnan(depth)] = 0.0, code[tmp>0] = N) raise
  # "IndexError: 2-dimensional boolean indexing is not supported" if x/y/depth
  # are passed in as xarray DataArrays instead of numpy arrays.
  x = np.asarray(x)
  y = np.asarray(y)
  depth = np.asarray(depth)

  # remove Nan's, otherwise genBasinMasks won't work
  depth[np.isnan(depth)] = 0.0

  rmask_od = OrderedDict()
  rmask_od['Global'] = xr.where(depth > 0, 1.0, 0.0)

  if verbose: print('Generating global wet mask...')
  wet = ice9(x, y, depth, (0,-35)) # All ocean points seeded from South Atlantic
  if verbose: print('done.')

  code = 0*wet

  if verbose: print('Finding Cape of Good Hope ...')
  tmp = 1 - wet; tmp[x<-30] = 0
  tmp = ice9(x, y, tmp, (20,-30.))
  yCGH = (tmp*y).min()
  if verbose: print('done.', yCGH)

  if verbose: print('Finding Melbourne ...')
  tmp = 1 - wet; tmp[x>-180] = 0
  tmp = ice9(x, y, tmp, (-220,-25.))
  yMel = (tmp*y).min()
  if verbose: print('done.', yMel)

  if verbose: print('Processing Persian Gulf ...')
  tmp = wet*( 1-southOf(x, y, (55.,23.), (56.5,27.)) )
  tmp = ice9(x, y, tmp, (53.,25.))
  code[tmp>0] = 11
  rmask_od['PersianGulf'] = xr.where(code == 11, 1.0, 0.0)
  wet = wet - tmp # Removed named points

  if verbose: print('Processing Red Sea ...')
  tmp = wet*( 1-southOf(x, y, (40.,11.), (45.,13.)) )
  tmp = ice9(x, y, tmp, (40.,18.))
  code[tmp>0] = 10
  rmask_od['RedSea'] = xr.where(code == 10, 1.0, 0.0)
  wet = wet - tmp # Removed named points

  if verbose: print('Processing Black Sea ...')
  tmp = wet*( 1-southOf(x, y, (26.,42.), (32.,40.)) )
  tmp = ice9(x, y, tmp, (32.,43.))
  code[tmp>0] = 7
  rmask_od['BlackSea'] = xr.where(code == 7, 1.0, 0.0)
  wet = wet - tmp # Removed named points

  if verbose: print('Processing Mediterranean ...')
  tmp = wet*( southOf(x, y, (-5.7,35.5), (-5.7,36.5)) )
  tmp = ice9(x, y, tmp, (4.,38.))
  code[tmp>0] = 6
  rmask_od['MedSea'] = xr.where(code == 6, 1.0, 0.0)
  wet = wet - tmp # Removed named points

  if verbose: print('Processing Baltic ...')
  tmp = wet*( southOf(x, y, (8.6,56.), (8.6,60.)) )
  tmp = ice9(x, y, tmp, (10.,58.))
  code[tmp>0] = 9
  rmask_od['BalticSea'] = xr.where(code == 9, 1.0, 0.0)
  wet = wet - tmp # Removed named points

  if verbose: print('Processing Hudson Bay ...')
  tmp = wet*(
             ( 1-(1-southOf(x, y, (-95.,66.), (-83.5,67.5)))
                *(1-southOf(x, y, (-83.5,67.5), (-84.,71.)))
             )*( 1-southOf(x, y, (-70.,58.), (-70.,65.)) ) )
  tmp = ice9(x, y, tmp, (-85.,60.))
  code[tmp>0] = 8
  rmask_od['HudsonBay'] = xr.where(code == 8, 1.0, 0.0)
  wet = wet - tmp # Removed named points

  if verbose: print('Processing Arctic ...')
  tmp = wet*(
            (1-southOf(x, y, (-171.,66.), (-166.,65.5))) * (1-southOf(x, y, (-64.,66.4), (-50.,68.5))) # Lab Sea
       +    southOf(x, y, (-50.,0.), (-50.,90.)) * (1- southOf(x, y, (0.,65.5), (360.,65.5))  ) # Denmark Strait
       +    southOf(x, y, (-18.,0.), (-18.,65.)) * (1- southOf(x, y, (0.,64.9), (360.,64.9))  ) # Iceland-Sweden
       +    southOf(x, y, (20.,0.), (20.,90.)) # Barents Sea
       +    (1-southOf(x, y, (-280.,55.), (-200.,65.)))
            )
  tmp = ice9(x, y, tmp, (0.,85.))
  code[tmp>0] = 4
  rmask_od['Arctic'] = xr.where(code == 4, 1.0, 0.0)
  wet = wet - tmp # Removed named points

  if verbose: print('Processing Pacific ...')
  tmp = wet*( (1-southOf(x, y, (0.,yMel), (360.,yMel)))
             -southOf(x, y, (-257,1), (-257,0))*southOf(x, y, (0,3), (1,3))
             -southOf(x, y, (-254.25,1), (-254.25,0))*southOf(x, y, (0,-5), (1,-5))
             -southOf(x, y, (-243.7,1), (-243.7,0))*southOf(x, y, (0,-8.4), (1,-8.4))
             -southOf(x, y, (-234.5,1), (-234.5,0))*southOf(x, y, (0,-8.9), (1,-8.9))
            )
  tmp = ice9(x, y, tmp, (-150.,0.))
  code[tmp>0] = 3
  rmask_od['PacificOcean'] = xr.where(code == 3, 1.0, 0.0)
  wet = wet - tmp # Removed named points

  if verbose: print('Processing Atlantic ...')
  tmp = wet*(1-southOf(x, y, (0.,yCGH), (360.,yCGH)))
  tmp = ice9(x, y, tmp, (-20.,0.))
  code[tmp>0] = 2
  rmask_od['AtlanticOcean'] = xr.where(code == 2, 1.0, 0.0)
  wet = wet - tmp # Removed named points

  if verbose: print('Processing Indian ...')
  tmp = wet*(1-southOf(x, y, (0.,yCGH), (360.,yCGH)))
  tmp = ice9(x, y, tmp, (55.,0.))
  code[tmp>0] = 5
  rmask_od['IndianOcean'] = xr.where(code == 5, 1.0, 0.0)
  wet = wet - tmp # Removed named points

  if verbose: print('Processing Southern Ocean ...')
  tmp = ice9(x, y, wet, (0.,-55.))
  code[tmp>0] = 1
  rmask_od['SouthernOcean'] = xr.where(code == 1, 1.0, 0.0)
  wet = wet - tmp # Removed named points


  #if verbose: print('Remapping Persian Gulf points to the Indian Ocean for OMIP/CMIP6 ...')
  #code[code==11] = 5

  code[wet>0] = -9
  (j,i) = np.unravel_index( wet.argmax(), x.shape)
  if j:
    if verbose: print('There are leftover points unassigned to a basin code')
    while j:
      print(x[j,i],y[j,i],[j,i])
      wet[j,i]=0
      (j,i) = np.unravel_index( wet.argmax(), x.shape)
  else:
    if verbose: print('All points assigned a basin code')

  ################### IMPORTANT ############################
  # points from following regions are not "removed" from wet
  code1 = code.copy()
  wet = ice9(x, y, depth, (0,-35)) # All ocean points seeded from South Atlantic
  if verbose: print('Processing Labrador Sea ...')
  tmp = wet*((southOf(x, y, (-65.,66.), (-45,66.)))
    *(southOf(x, y, (-65.,52.), (-65.,66.)))
    *(1-southOf(x, y, (-45.,52.), (-45,66.)))
    *(1-southOf(x, y, (-65.,52.), (-45,52.))))

  tmp = ice9(x, y, tmp, (-50.,55.))
  code1[tmp>0] = 12
  rmask_od['LabSea'] = xr.where(code1 == 12, 1.0, 0.0)

  wet1 = ice9(x, y, depth, (0,-35)) # All ocean points seeded from South Atlantic
  if verbose: print('Processing Baffin Bay ...')
  tmp = wet1*((southOf(x, y, (-94.,80.), (-50.,80.)))
    *(southOf(x, y, (-94.,66.), (-94.,80.)))
    *(1-southOf(x, y, (-94.,66.), (-50,66.)))
    *(1-southOf(x, y, (-50.,66.), (-50.,80.))))

  tmp = ice9(x, y, tmp, (-70.,73.))
  code1[tmp>0] = 13
  # remove Hudson Bay
  code1[rmask_od['HudsonBay']>0] = 0.
  rmask_od['BaffinBay'] = xr.where(code1 == 13, 1.0, 0.0)

  wet = ice9(x, y, depth, (0,-35)) # All ocean points seeded from South Atlantic
  if verbose: print('Processing East Greenland - Iceland ...')
  tmp = wet * ((southOf(x, y, (-40., 70.), (-15., 70.)))  # Northern bound
    * (southOf(x, y, (-44., 60.), (-44., 68.)))  # Western bound
    * (1 - southOf(x, y, (-15., 60.), (-15., 68.)))  # Eastern bound
    * (1 - southOf(x, y, (-40., 56.), (-15., 56.))))  # Southern bound

  tmp = ice9(x, y, tmp, (-30., 63.))  # Flood-fill from the center
  code1[tmp > 0] = 14
  rmask_od['EGreenlandIceland'] = xr.where(code1 == 14, 1.0, 0.0)

  wet = ice9(x, y, depth, (-90., 25.))  # Seed point in the central Gulf of Mexico
  if verbose: print('Processing Gulf of Mexico ...')

  tmp = wet * (
    (southOf(x, y, (-97.9, 30.4), (-80.5, 30.4)))  # Northern boundary
    * (southOf(x, y, (-97.9, 18.2), (-97.9, 30.4)))  # Western boundary
    * (1 - southOf(x, y, (-80.5, 18.2), (-80.5, 30.4)))  # Eastern boundary
    * (1 - southOf(x, y, (-87.9, 21.8), (-80.5, 21.8))))  # Southern boundary

  tmp = ice9(x, y, tmp, (-90., 25.))  # Flood-fill from the center

  wet = ice9(x, y, depth, (-93., 20.))
  tmp2 = wet * ((southOf(x, y, (-97.9, 21.8), (-80.5, 21.8))))  # Northern boundary
  tmp2 = ice9(x, y, tmp2, (-93., 20.))  # Flood-fill from the center
  code1[tmp+tmp2 > 0] = 15
  rmask_od['GulfOfMexico'] = xr.where(code1 == 15, 1.0, 0.0)

  # GMM, not working properly
  #x_fixed = xr.where(x < -180, x + 360, x)
  #wet = ice9(x_fixed, y, depth, (0, -35))  # Seed ocean points in the region
  #if verbose: print('Processing Maritime...')

  #tmp = wet * ((southOf(x_fixed, y, (90., 25.), (150., 25.)))  # Northern bound
  #  * (southOf(x_fixed, y, (90., -20.), (90., 25.)))  # Western bound
  #  * (1 - southOf(x_fixed, y, (150., -20.), (150., 25.)))  # Eastern bound
  #  * (1 - southOf(x_fixed, y, (90., -20.), (150., -20.))))  # Southern bound

  #tmp = ice9(x_fixed, y, tmp, (120., 5.))  # Flood-fill from the center
  #code1[:] = 0
  #code1[tmp > 0] = 15
  #rmask_od['Maritime'] = xr.where(code1 == 15, 1.0, 0.0)

  # Assuming boundary of Arctic Ocean is to the south of 80N
  if verbose: print('Processing Arctic Ocean North of 80N ...')
  tmp = (code == 4) & (y >= 80.)
  code1[tmp] = 16
  rmask_od['Arctic80N'] = xr.where(code1 == 16, 1.0, 0.0)

  # Assuming boundary of Southern Ocean is to the north of 60S
  if verbose: print('Processing Southern Ocean South of 60S ...')
  tmp = (code == 1) & (y <= -60.)
  code1[tmp] = 17
  rmask_od['SouthernOcean60S'] = xr.where(code1 == 17, 1.0, 0.0)

  # Southern Ocean South of Atlantic Ocean
  if verbose: print('Processing Southern Ocean South of Atlantic Ocean ...')
  tmp = (code1 == 17) & (x >= -60.) & (x <= 20.)
  code1[tmp] = 18
  rmask_od['SouthernOceanAtlantic'] = xr.where(code1 == 18, 1.0, 0.0)

  # Southern Ocean South of Indian Ocean
  if verbose: print('Processing Southern Ocean South of Indian Ocean ...')
  tmp = (code1 == 17) & ((x >= 20.) & (x <= 73.) | (x >= -287.) & (x <= -245.))
  code1[tmp] = 19
  rmask_od['SouthernOceanIndian'] = xr.where(code1 == 19, 1.0, 0.0)

  # Southern Ocean South of Australia/New Zealand
  if verbose: print('Processing Southern Ocean South of Australia/New Zealand ...')
  tmp = (code1 == 17) & (x >= -245.) & (x <= -195.)
  code1[tmp] = 20
  rmask_od['SouthernOceanAustralia'] = xr.where(code1 == 20, 1.0, 0.0)

  # Southern Ocean South of Pacific Ocean
  if verbose: print('Processing Southern Ocean South of Pacific Ocean ...')
  tmp = (code1 == 17) & (x >= -195.) & (x <= -60.)
  code1[tmp] = 21
  rmask_od['SouthernOceanPacific'] = xr.where(code1 == 21, 1.0, 0.0)

  if verbose:
    print("""
  Basin codes:
  -----------------------------------------------------------
  (0) Global              (7) Black Sea       (14) E Greenland
  (1) Southern Ocean      (8) Hudson Bay      (15) Gulf of Mexico
  (2) Atlantic Ocean      (9) Baltic Sea      (16) Arctic Ocean North of 80N
  (3) Pacific Ocean       (10) Red Sea        (17) Southern Ocean South of 60S
  (4) Arctic Ocean        (11) Persian Gulf   (18) Southern Ocean South of Atlantic
  (5) Indian Ocean        (12) Lab Sea        (19) Southern Ocean South of Indian
  (6) Mediterranean Sea   (13) Baffin Bay     (20) Southern Ocean South of Australia
                                              (21) Southern Ocean South of Pacific

  Important: basin codes overlap. Code 12 and above are only loaded if xda=True.

    """)

  rmask = xr.DataArray(np.zeros((len(rmask_od), depth.shape[0], depth.shape[1])),
                         dims=('region', 'yh', 'xh'),
                         coords={'region':list(rmask_od.keys())})

  for i, rmask_field in enumerate(rmask_od.values()):
        rmask.values[i,:,:] = rmask_field

  if xda:
    return rmask
  else:
    return code
