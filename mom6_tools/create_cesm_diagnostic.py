#!/usr/bin/env python

'''
Create directory and template yaml file for a new case to be processed using mom6_tools.
'''
import os, yaml
from mom6_tools.m6toolbox import cime_xmlquery
from mom6_tools.cli import get_parser
import socket
from datetime import datetime
from pathlib import Path

def model_date(date):
  return datetime.strptime(date, '%Y-%m-%d').date()

def parse_args():
  parser = get_parser(description='''Create a new case to be processed using mom6_tools.''',
                      config=False,
                      dates=False,
                      workers=False)
  parser.add_argument('--caseroot', type=str, required=True,
                      help='''Path to the CASEROOT''')
  parser.add_argument('--shortname', type=str, required=True,
                      help='''A short name describing the experiment''')
  parser.add_argument('--ocn_diag_root', type=str, default=None,
                      help='''Path to store diagnostics output. Default is <output-dir>/ncfiles.''')
  parser.add_argument('-sd', '--start-date', type=model_date, required=True,
                      help='''Start date of the averaging window, written to the yaml Avg block.''')
  parser.add_argument('-ed', '--end-date', type=model_date, required=True,
                      help='''End date of the averaging window, written to the yaml Avg block.''')
  parser.add_argument('-p', '--proj_code', type=str, required=True,
                      help='''Project code for the PBS scripts.''')
  parser.add_argument('-ce', '--conda_env', type=str, required = True,
                      help='''Conda env to be used for running the scripts.''')
  parser.add_argument('-q', '--queue', type=str, required = True,
                      help='''PBS queue to submit the scripts to, e.g. casper.''')
  parser.add_argument('--cluster-class', type=str, default=None,
                      help='''Dask cluster class passed to each diagnostic, e.g. PBSCluster. Default is to leave
                      it to the yaml Jobqueue: block.''')
  parser.add_argument('--output-dir', type = str, default = ".",
                      help = "Output directory for the config file and shell scripts.")
  return parser.parse_args()

def main():
  args = parse_args()
  
  output_dir = Path(args.output_dir)
  ocn_diag_root = args.ocn_diag_root or str(output_dir / "ncfiles")
  os.makedirs(output_dir, exist_ok = True)
  os.makedirs(ocn_diag_root, exist_ok = True)
  
  case_config = {'Case': {'CASEROOT': args.caseroot,
                          'SNAME': args.shortname,
                          'OCN_DIAG_ROOT': ocn_diag_root},
                 'Avg': {'start_date': args.start_date,
                         'end_date': args.end_date}}

  proj_code = args.proj_code
  queue = args.queue
  conda_env = args.conda_env
  cluster_class = ''
  if args.cluster_class:
    cluster_class = f' --cluster-class {args.cluster_class}'

  # Without a caseroot, write the template into the current directory.
  if args.debug:
      print('RUNDIR:', cime_xmlquery(args.caseroot, 'RUNDIR'))
      print('DOUT_S_ROOT:', cime_xmlquery(args.caseroot, 'DOUT_S_ROOT'))

  if not os.path.exists(output_dir / 'diag_config.yml'):

    os.makedirs(os.path.join(output_dir / 'scripts'), exist_ok=True)

    make_yaml(case_config, output_dir)
    
    cmd_dict = {
      "moc": "moc.py diag_config.yml -nw 6 -fname .mom6.h_*.nc",
      "pht": "poleward_heat_transport.py diag_config.yml -nw 6",
      "transports": "section_transports.py diag_config.yml",
      "surface": "surface.py diag_config.yml -nw 6",
      "equatorial": "equatorial_comparison.py diag_config.yml -nw 6",
      "ts_levels": "TS_levels.py diag_config.yml -nw 6",
      "stats": "stats.py diag_config.yml -ocean_stats -time_series",
      "drift_thetao": "drift.py diag_config.yml thetao --drift -nw 6",
      "drift_so": "drift.py diag_config.yml so --drift -nw 6",
      "rms_thetao": "drift.py diag_config.yml thetao --rms -nw 6",
      "rms_so": "drift.py diag_config.yml so --rms -nw 6",
    }
    
    for key, val in cmd_dict.items():
      make_PBS_batch(output_dir, key, val, proj_code, queue, conda_env)
    
    make_run_script(output_dir, cmd_dict)
  else:
    print('{}/diag_config.yml already exists, not overwriting. \n'.format(output_dir))

  return

def list_to_file(commands, output_file):
  f = open(output_file, "w")
  print(f"Writing {output_file}...")
  f.write("#!/bin/bash\n\n")
  for cmd in commands:
    f.write(f"{cmd}\n")
    
  f.close()
  os.chmod(output_file, 0o755)

def make_run_script(output_dir, cmd_dict):
  """
  Create an ascii file to run a set of batch jobs.
  """
  print('Writing run_scripts.sh...')

  cmd_list = [f"qsub scripts/{key}.sh" for key in cmd_dict.keys()]
  
  list_to_file(cmd_list, output_dir / 'run_scripts.sh')
  list_to_file(cmd_dict.values(), output_dir / "run_mom6_tools.sh")
  
  return

def make_PBS_batch(casename, diag,run_prog, proj_code, queue, conda_env):
  """
  Create a PBS batch script with name given by diag and executes run_prog
  """
  print('Writing scripts/{}.sh...'.format(diag))
  fname = '{}/scripts/{}.sh'.format(casename, diag)
  f = open(fname, 'w')
  f.write("#!/bin/bash \n")
  f.write("#PBS -N {} \n".format(diag))
  f.write("#PBS -A {} \n".format(proj_code))
  f.write("#PBS -l select=1:ncpus=1:mem=4GB \n")
  f.write("#PBS -l walltime=02:00:00 \n")
  f.write("#PBS -q {} \n".format(queue))
  f.write("#PBS -j oe \n")
  f.write("    \n")
  f.write("source ~/.bashrc      \n")
  f.write("conda activate {}  \n".format(conda_env))
  f.write("    \n")
  f.write("{} \n".format(run_prog))
  f.close()
  return

def make_yaml(case_config, output_dir):
  """
  Create a yaml file with key info.
  """
  print('Writing diag_config.yml...')
  with open(output_dir / 'diag_config.yml', 'w') as file:
      yaml.dump(case_config, file, sort_keys=False)

  return

if __name__ == '__main__':
  main()
