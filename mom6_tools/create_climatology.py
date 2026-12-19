#!/usr/bin/env python

import os
import yaml
import xarray as xr
import numpy as np
import glob
import textwrap
import subprocess
import warnings
from datetime import datetime
from mom6_tools.cli import get_parser
from mom6_tools.m6toolbox import weighted_temporal_mean_vars, add_global_attrs
from mom6_tools.m6toolbox import filter_vars, replace_cell_content
from mom6_tools.MOM6grid import MOM6grid
from mom6_tools.DiagsCase import DiagsCase

# Suppress warnings
warnings.filterwarnings("ignore")

def parse_args():
    parser = get_parser(description='''Create monthly climatology and averages for datasets.''',
                        workers=False)
    parser.add_argument('-v', '--variable', type=str, default='',
                        help='''Variable to be processed (default is empty).''')
    parser.add_argument('-f', '--fname', type=str, default='z',
                        help='''Name of the history file stream (default is z)''')
    parser.add_argument('-b', '--basin', type=str, default='', help='Read basin code from file. Default is empty, '
                        'which will generate basin code using genBasinMasks.')
    parser.add_argument('--mem', type=str, default='10GB',
                        help='''Memory for each per-variable PBS job, e.g. 20GB (default is 10GB).''')
    parser.add_argument('--account', type=str, default='p93300012',
                        help='''Account for each per-variable PBS job (default is p93300012).''')
    return parser.parse_args()

# Function to submit PBS script for each variable
def submit_pbs_script(var, fname, start_date='', end_date='', mem='10GB', account='p93300012'):
    """Create and submit a PBS script for generating climatology.

    start_date and end_date (if not empty) are passed on as -sd and -ed, so the job
    uses the same averaging window as the parent instead of the yaml defaults.
    """
    date_opts = (f' -sd {start_date}' if start_date else '') + (f' -ed {end_date}' if end_date else '')
    pbs_script = textwrap.dedent(f"""\
    #!/bin/bash
    #PBS -N {fname}_{var}
    #PBS -A {account}
    #PBS -l select=1:ncpus=1:mem={mem}
    #PBS -l walltime=06:00:00
    #PBS -q casper
    #PBS -o {fname}/{fname}_{var}.o
    #PBS -j oe

    module load conda
    conda activate mom6-tools

    mom6-tools_create_climatology diag_config.yml -v {var} -f {fname}{date_opts}
    """)

    # Create the directory if it does not exist
    os.makedirs(fname, exist_ok=True)
    # Write the PBS script to a temporary file
    pbs_filename = os.path.join(fname, f"climo_{fname}_{var}.sh")
    with open(pbs_filename, 'w') as f:
        f.write(pbs_script)

    # Submit the PBS script
    subprocess.run(['qsub', pbs_filename])
    print(f'{pbs_filename} was submitted...')
    return

def process_dataset(ds1, grd, start_date, end_date, output_dir, casename, dataset_label):
    """Compute climatology and annual mean for all variables in the given dataset."""

    ds_sel = ds1.sel(time=slice(start_date, end_date))

    print(f'Computing annual mean for {dataset_label}...')
    startTime = datetime.now()
    ds_ann = weighted_temporal_mean_vars(ds_sel)
    ds_mean = ds_ann.mean('time').load()
    print('Time elasped: ', datetime.now() - startTime)

    startTime = datetime.now()
    print(f'Computing monthly climatology for {dataset_label}...')
    ds_clim = ds_sel.groupby('time.month').mean('time').load()
    print('Time elasped: ', datetime.now() - startTime)

    # Iterate over all variables and save to separate files
    print(f'Iterate over all variables and save to separate files...')
    print(f'Variables to be processed:',ds1.data_vars)

    start_date_label = start_date[:4]+start_date[5:7]
    end_date_label = end_date[:4]+end_date[5:7]

    for var in ds1.data_vars:
        if var in ds1.coords:  # Skip coordinates like 'time'
          print(f'Skipping {var}...')
          continue

        units = ds1[var].units
        long_name = ds1[var].long_name
        print(f'Processing {var}...')
        startTime = datetime.now()
        output_file = os.path.join(output_dir, f'{casename}.{dataset_label}.{var}.{start_date_label}-{end_date_label}.nc')

        ds_combined = xr.Dataset({
            f'{var}_annual_mean': ds_mean[var],
            f'{var}_monthly_climatology': ds_clim[var]
        })

        # add coords
        x = ds_mean[var].dims[-1]
        y = ds_mean[var].dims[-2]
        ds_combined = ds_combined.assign_coords(geolat=((y,x),grd.geolat.values))
        ds_combined = ds_combined.assign_coords(geolon=((y,x),grd.geolon.values))

        add_global_attrs(ds_combined, {
            'description': f'Annual mean and monthly climatology for {var} ({dataset_label})',
            'long_name': long_name,
            'casename': casename,
            'units': units,
            'start_date': start_date,
            'end_date': end_date
        })

        ds_combined.to_netcdf(output_file)
        print(f'Saved {dataset_label} {var} data to {output_file}')
        print('Time elasped: ', datetime.now() - startTime)

def main():
    startTime_main = datetime.now()

    args = parse_args()
    variable = args.variable
    fname = args.fname

    # Read in the yaml file and create the case instance
    dcase = DiagsCase(args.diag_config_yml_path)
    start_date = args.start_date or dcase.start_date
    end_date = args.end_date or dcase.end_date
    stream = dcase.get_fnames(fname, start_date, end_date)

    if not args.basin : args.basin = dcase.basin_file
    # Resolve before os.chdir(climo_path) below; the notebook treats '' (not None) as unset
    args.basin = os.path.abspath(args.basin) if args.basin else ''

    args.casename = dcase.casename
    ocn_diag_root = dcase.create_output_dir('climo')

    print('Casename is:', args.casename)
    print('Variable is:', variable)
    print('Stream is:', stream)

    # Notebooks go in notebooks/ next to diag_config.yml, where the template's 'from misc import *' finds misc.py
    climo_path = os.path.join(os.path.dirname(os.path.abspath(args.diag_config_yml_path)), 'notebooks', f'climo_{fname}')
    os.makedirs(climo_path, exist_ok=True)

    if not variable:
      print("The variable is an empty string. Processing all variables in {}".format(stream))

      # Select all files that contain 'native' in their name
      file = stream[0]

      if args.debug:
        print(f'file: {file}')

      ds_file = filter_vars(xr.open_dataset(file))

      if args.debug:
        print(ds_file)

      # Write to a markdown file
      md_path = os.path.join(climo_path, f'climo_{fname}.md')
      # Open the markdown file to write
      with open(md_path, 'w') as f:
        # Write the header
        f.write(f"# Climo {fname}\n")
        f.write("""This section presents area-weighted maps—and, when applicable,
                   vertical profiles—for the following ocean basins: \n\n""")
        f.write("![basins](../images/basins.png)\n\n")
        f.write("Variables processed:\n\n")

        # Iterate through the variables and write the list
        for var in ds_file.data_vars:
            long_name = ds_file[var].attrs.get('long_name', 'No long_name available')
            units = ds_file[var].attrs.get('units', 'No units available')

            # Write the variable, long_name, and units to the file
            f.write(f"- **{var}** ({long_name}, {units})\n")

      print(f"Markdown file has been created at {md_path}")

      # Loop over the variables in the dataset and submit a PBS job for each
      for var in ds_file.data_vars:
        # Submit a PBS script for the variable
        submit_pbs_script(var, fname, args.start_date, args.end_date, args.mem, args.account)

    else:
      print("The variable is not an empty string.")

      print(f'Processing data from {start_date} to {end_date}')

      def preprocess(ds, variable):
        """Preprocess function that selects the specified variable."""
        return ds[[variable]]

      files = stream
      ds = xr.open_mfdataset(files,
                       parallel=True,
                       combine="nested",
                       concat_dim="time",
                       data_vars="minimal",
                       coords="minimal",
                       compat="override",
                       preprocess=lambda ds: preprocess(ds, variable)
                       )

      # read grid info
      grd_xr = dcase.get_grid(xrformat=True)

      # Process variable in dataset
      process_dataset(ds, grd_xr, start_date, end_date, ocn_diag_root, args.casename, fname)

      # run notebook
      print(f'Generating notebook for {variable}')
      long_name = ds[variable].long_name
      startTime = datetime.now()
      # Get the directory of the current script
      script_dir = os.path.dirname(os.path.realpath(__file__))
      # Define path to the template notebook
      template_path = os.path.join(script_dir, 'nb_templates', 'climo.ipynb')
      cwd = os.getcwd()
      #path_out = f"{ocn_diag_root}/../../notebooks/climo/"
      os.chdir(climo_path)
      file_out = f"{variable}.ipynb"
      cmd = f"papermill {template_path} {file_out} -p variable {variable} -p stream {fname} -p long_name '{long_name}' -p basin '{args.basin}'"
      print(cmd)
      file_out = os.path.join(climo_path, f'{variable}.ipynb')
      subprocess.run(cmd, shell=True, check=True)
      replace_cell_content(file_out, variable, file_out)
      os.chdir(cwd)
      print('Time elasped: ', datetime.now() - startTime)

    print('Total time elasped: ', datetime.now() - startTime_main)
    print('{} was run successfully!'.format(os.path.basename(__file__)))
    return

if __name__ == '__main__':
    main()

