#!/usr/bin/env python

'''
Create directory and template yaml file for a new case to be processed using mom6_tools.
'''
import os, yaml
from mom6_tools.m6toolbox import cime_xmlquery
from mom6_tools.cli import get_parser
from datetime import datetime

def valid_date(date):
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
  parser.add_argument('--ocn_diag_root', type=str, required=True,
                      help='''Path to store diagnostics output. Default with --caseroot is
                      <current directory>/<casename>/ncfiles/''')
  parser.add_argument('-sd', '--start-date', type=valid_date, required=True,
                      help='''Start date of the averaging window, written to the yaml Avg block.''')
  parser.add_argument('-ed', '--end-date', type=valid_date, required=True,
                      help='''End date of the averaging window, written to the yaml Avg block.''')
  return parser.parse_args()

def main():
  # Get options. Anything not given is written to the yaml as null with a TODO note.
  args = parse_args()
  
  case_config = {'Case': {'CASEROOT': args.caseroot,
                          'SNAME': args.shortname,
                          'OCN_DIAG_ROOT': args.ocn_diag_root},
                 'Avg': {'start_date': args.start_date,
                         'end_date': args.end_date}}

  ## Make dir and files
  # os.makedirs(out_dir, exist_ok=True)
  make_yaml(case_config)
  make_run_script()

  return

def make_run_script():
  """
  Create an ascii file to run a set of diagnostics.
  """
  print('Writing run_mom6_tools.sh...')
  f = open('./run_mom6_tools.sh', 'w')
  f.write("#!/bin/bash\n\n")
  f.write("moc.py diag_config.yml -nw 6 -fname .mom6.h_*.nc &\n")
  f.write("poleward_heat_transport.py diag_config.yml -nw 6 &\n")
  f.write("section_transports.py diag_config.yml -save_ncfile &\n")
  f.write("surface.py diag_config.yml -nw 6 &\n")
  f.write("equatorial_comparison.py diag_config.yml -nw 6 &\n")
  f.write("stats.py diag_config.yml -diff_rms -nw 6 &\n")
  f.write("TS_levels.py diag_config.yml -nw 6 &\n")
  f.close()
  os.chmod('./run_mom6_tools.sh', 0o755)
  return
def make_yaml(case_config):
  """
  Create a yaml file with key info.
  """
  print('Writing diag_config.yml...')
  with open('./diag_config.yml', 'w') as file:
      yaml.dump(case_config, file, sort_keys=False)

  return

if __name__ == '__main__':
  main()
