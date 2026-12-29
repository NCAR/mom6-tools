import yaml
import os
import re
import logging as log
from collections import namedtuple
import xarray as xr
from mom6_tools.MOM6grid import MOM6grid
from mom6_tools.m6toolbox import cime_xmlquery, expand_path
import dask, cftime, datetime, glob


DiagFileEntry = namedtuple('DiagFileEntry',
                    ("output_freq", "output_freq_units", "file_format", "time_axis_units",
                     "time_axis_name", "new_file_freq", "new_file_freq_units", "start_time",
                     "file_duration", "file_duration_units"))
DiagFieldEntry = namedtuple('DiagFieldEntry',
                    ("module_name", "output_name", "time_sampling", "reduction_method",
                     "regional_section", "packing"))

def _fname_date(path):
    """(year, month, day) start date in a file name, or None if there is none."""

    # Date token at the end of CESM history file names, e.g. .0006.nc (yearly),
    # .0006-01.nc (monthly) or .0006-01-01.nc (daily/multi-day), optionally followed
    # by a tile number (e.g. .0006-01.nc.0003 for section transport files).
    date_re = re.compile(r'\.(\d{4})(?:-(\d{2})(?:-(\d{2}))?)?\.nc(?:\.\d+)?$')
    date_m = date_re.search(os.path.basename(path))
    if date_m is None:
        return None
    y, m, d = date_m.groups()
    return (int(y), int(m) if m else 1, int(d) if d else 1)

def filter_by_date(fpaths, start_date=None, end_date=None, key=''):
    """Returns the files in `fpaths` with data in [start_date, end_date], sorted by name.

    If start_date and/or end_date are given, only files with data in
    [start_date, end_date] are returned; ds.sel(time=slice(start_date, end_date))
    still needs to be applied afterwards. No files are opened: files are selected
    by the date at the end of their names (.YYYY.nc, .YYYY-MM.nc or .YYYY-MM-DD.nc,
    optionally followed by a tile number such as .nc.0003), taken as the start of
    each file's period:

    * files starting within [start_date, end_date] are kept;
    * the file just before the first kept one is also kept, since it may start
      before start_date but still contain data after it (it is not added when
      the first kept file starts exactly on start_date).

    Before selection:

    * if no file name has a date, all files are returned unfiltered;
    * otherwise, files whose names have no date are excluded;
    * if files of different frequencies overlap (e.g. .YYYY-MM.nc and .YYYY.nc
      for the same year), the coarser ones are excluded, since sorted names put
      finer files before the coarser file for the same period.

    No check is made for gaps in the data, such as missing files in a run of a
    single frequency, or finer files covering only part of a coarser file's
    period (e.g. .YYYY-02.nc to .YYYY-12.nc with .YYYY.nc, where the rest of that
    period is lost). xarray does not check for gaps either.

    A start_date after the last file's start, an end_date before the first file's
    start, or a range that falls within a single file's period (no file starts
    inside it) raises FileNotFoundError.

    Parameters
    ----------
    fpaths : list of str
        Paths of the files to select from.
    start_date, end_date : str, datetime.date or cftime.datetime, optional
        Bounds of the time range, as 'YYYY-MM-DD' strings or date objects.
        None (default) means no bound on that side; if both are None, all
        files are returned (after the exclusions above).
    key : str, optional
        Name used in warning and error messages (e.g. the stream or section).

    Returns
    -------
    list of str
        Paths of the selected files, sorted by name.

    Raises
    ------
    ValueError
        If start_date is the same as or after end_date.
    FileNotFoundError
        If `fpaths` is empty, the time range lies outside the files' dates,
        or no file starts within the time range.
    """
    fpaths = sorted(fpaths)
    if not fpaths:
        raise FileNotFoundError(f"No files found for stream '{key}'")

    file_dates = [_fname_date(f) for f in fpaths]

    # Check if some or all files have no date token in their names
    if not any(file_dates):
        log.warning(f"All files for '{key}' have no date token in their names; including all files.")
        return fpaths
    if not all(file_dates):
        log.warning(f"Some files for '{key}' have no date token in their names; excluding those files.")
        fpaths = [f for f, d in zip(fpaths, file_dates) if d is not None]
        file_dates = [d for d in file_dates if d is not None]

    # Check if files have mixed frequencies (e.g. monthly and yearly) and select files with the finer frequency only.
    if any(b <= a for a, b in zip(file_dates[:-1], file_dates[1:])):
        log.warning(f"Files for '{key}' have mixed frequencies; files with coarser frequency are excluded.")
        fpaths = [f for i, f in enumerate(fpaths) if i == 0 or file_dates[i] > file_dates[i-1]]
        file_dates = [d for i, d in enumerate(file_dates) if i == 0 or d > file_dates[i-1]]

    if isinstance(start_date, (cftime.datetime, datetime.date)):
        start_date = cftime.datetime(start_date.year, start_date.month, start_date.day)
    elif isinstance(start_date, str):
        start_date = cftime.datetime.strptime(start_date, "%Y-%m-%d")
    elif start_date is None:
        log.warning("start_date is None; no lower bound on file selection.")
    else:
        log.warning(f"start_date ({start_date}) is not a valid type; treating this as no lower bound on file selection.")
        start_date = None

    if isinstance(end_date, (cftime.datetime, datetime.date)):
        end_date = cftime.datetime(end_date.year, end_date.month, end_date.day)
    elif isinstance(end_date, str):
        end_date = cftime.datetime.strptime(end_date, "%Y-%m-%d")
    elif end_date is None:
        log.warning("end_date is None; no upper bound on file selection.")
    else:
        log.warning(f"end_date ({end_date}) is not a valid type; treating this as no upper bound on file selection.")
        end_date = None

    if start_date is None and end_date is None:
        return fpaths
    elif start_date is None:
        sd = None
        ed = (end_date.year, end_date.month, end_date.day)
    elif end_date is None:
        sd = (start_date.year, start_date.month, start_date.day)
        ed = None
    else:
        sd = (start_date.year, start_date.month, start_date.day)
        ed = (end_date.year, end_date.month, end_date.day)
        if sd >= ed:
            raise ValueError(f"start_date {start_date} is the same as or after end_date {end_date}")

    if sd is not None and sd > file_dates[-1]:
        raise FileNotFoundError(f"start_date {start_date} is after the last file's start date {file_dates[-1]}")
    if ed is not None and ed < file_dates[0]:
        raise FileNotFoundError(f"end_date {end_date} is before the first file's start date {file_dates[0]}")

    fnames = []
    # Select files whose start date is within the range
    for f, d in zip(fpaths, file_dates):
        if (sd is None or d >= sd) and (ed is None or d <= ed):
            fnames.append(f)

    if not fnames:
        # This check skips the marginal case where start_date and end_date fall within a single file's period
        raise FileNotFoundError(f"No files found for '{key}' in the time range {start_date} to {end_date}")

    # If first file is not the first in the list, add one more file before start_time
    if fnames[0] != fpaths[0] and _fname_date(fnames[0]) != sd:
        prev_file = fpaths[fpaths.index(fnames[0]) - 1]
        fnames.insert(0, prev_file)

    return fnames

class DiagsCase(object,):
    """ CESM case manager. Provides methods to get the values of CESM case parameters,
        to parse case files such as diag_table, and to generate datasets from history
        output files.

    Attributes
    -------
    caseroot
        Path to the case root directory (Case.CASEROOT, with $VARS and ~ expanded)
    casename
        CIME case name (cime_xmlquery(CASEROOT, 'CASE'))
    label
        Short name of the case, used to label figures and outputs (Case.SNAME)
    jobqueue_config
        Dask jobqueue cluster settings (Jobqueue section; falls back to the user's
        dask 'jobqueue.pbs' config if the section is missing)
    xrformat
        Default grid format for get_grid (constructor argument)
    start_date, end_date
        Time-averaging window (Avg.start_date, Avg.end_date); None means unbounded
    ts_start_date, ts_end_date
        Time series window (TS.start_date, TS.end_date); None means the entire record
    annual_mean
        Whether to compute annual means from monthly output data for time series plots
        (TS.annual_mean; default True). If false, the unprocessed monthly output data is used.
    transports
        Sections for volume/mass transports (Transports section; {} if missing)
    savefigs
        Whether to save figures (Misc.savefigs; default True)
    png_dir
        Directory for PNG figures (Misc.png_dir; default 'PNG'), see create_png_dir
    basin_file
        File with pre-computed basin masks (Misc.basin_file; '' means masks are computed)
    ocn_diag_root
        Directory used for diagnostic outputs (Case.OCN_DIAG_ROOT; default 'ncfiles'),
        created at construction time, see create_output_dir
    hist_dir
        Directory containing MOM6 history (output) files, read from -- distinct
        from ocn_diag_root, which is written to
    oce_cat
        Path to the ocean catalog of observational datasets (Obs.oce_cat)
    woa
        Catalog name of the WOA dataset (Obs.WOA)
    drift, equatorial, ts_levels
        Catalog names of the obs datasets used by drift.py, equatorial_comparison.py
        and TS_levels.py (Obs.Drift, Obs.Equatorial, Obs.TS_levels). Each falls back
        to `woa` if unset or "none"; a --obs command-line argument overrides it.
        `drift` may also be 'self' (see drift.py --obs).
    mld
        Catalog name of the mixed layer depth dataset (Obs.MLD)
    aaiw
        Catalog name of the obs dataset used by aaiw_pv.py (Obs.AAIW)
    drifter
        Catalog name of the surface drifter velocity dataset (Obs.Drifter)
    drifter_depth
        Depth (m) at which model velocities are compared with the drifters (Obs.Drifter_depth)

    Methods
    -------
    get_value(var, section='Case', default=None)
        Returns the value of a variable defined in yaml config file.
    get_path(var, section='Case', default=None)
        Same as get_value, with $VARS and ~ expanded (for path variables).
    get_fnames(key, start_date=None, end_date=None)
        Returns a sorted list of the history files for a given stream, optionally
        limited to files with data between start_date and end_date.
    get_grid(xrformat)
        Returns a MOM6grid instance built from this case's static and geom files
        (hist_dir/casename + the Fnames 'static'/'geom' suffixes, or the CESM defaults).
    create_png_dir(subdir)
        Creates and returns the directory used for PNG figures (independent of OCN_DIAG_ROOT).
    stage_dset(fields)
        Returns an xarray dataset that contain the specified fields.
    """

    def __init__(self, yaml_path, xrformat=False):
        """ Parameters
            ----------
            yaml_path : str
                Full path to the diag_config.yml file. Its layout:

                Case:
                    CASEROOT: ... # required; path to the case root directory
                    OCN_DIAG_ROOT: ... # optional; path to diagnostics output files (default: 'ncfiles')
                    SNAME: ... # required; short name of the case
                    HIST_FILE_PREFIX: ... # optional; prefix of history output files
                Jobqueue: ...  # required; dask cluster settings, see mom6_tools.jobqueue
                Avg:           # optional; time-averaging window (None: unbounded)
                    start_date: ...
                    end_date: ...
                TS:            # optional; time series window (None: entire record)
                    start_date: ...
                    end_date: ...
                    annual_mean: ...  # optional; if true (default), compute annual means from monthly output data
                                        for time series plots; if false, used the unprocessed monthly output data
                Fnames:        # history file suffixes per stream, see get_fnames
                    static: ...   # optional; grid file suffix used by get_grid (default: '.mom6.h.static.nc')
                    geom: ...     # optional; grid file suffix used by get_grid (default: '.mom6.h.ocean_geometry.nc')
                    ...           # other streams, e.g. z, native, sfc, rho2
                Obs:           # optional; observational datasets to use for comparison
                    oce_cat: ...  # optional; path to the ocean catalogs for observational datasets (default is
                                    '/glade/campaign/cgd/oce/projects/CESM-MOM6/diagnostics/oce-catalogs/reference-datasets.yml')
                    WOA: ...      # optional; Name of the WOA data in the ocean catalogs (default is woa-2018-tx2_3v2-annual-all,
                                    which needs to be updated once the 65-layer z-grid is used in the simulations)
                    Drift: ...    # optional; Name of the obs data used by drift.py (default: the WOA value above),
                                    or 'self' to compare against the model's own mean over reference years
                                    (set with drift.py --ref_year_start/--ref_year_end; default years 1-20)
                    Equatorial: ... # optional; Name of the obs data used by equatorial_comparison.py (default: the WOA value above)
                    TS_levels: ... # optional; Name of the obs data used by TS_levels.py (default: the WOA value above)
                    Zonal_Means: ... # optional; Name of the obs data used by zonal_means.py (default: the WOA value above)
                    MLD: ...      # optional; Name of the MLD data in the ocean catalogs (default is mld-deboyer-2023-tx2_3v2)
                    AAIW: ...     # optional; Name of the obs data used by aaiw_pv.py (default is rg-argo-2018)
                    Drifter: ...  # optional; Name of the drifter velocity data used by sfc_velocity.py
                                    (default is drifter_climo-tx2_3-monthly)
                    Drifter_depth: ... # optional; Depth (m) of the model velocities compared with the drifters in sfc_velocity.py
                                         (default is 15.0)
                Misc:          # optional
                    savefigs: ... # optional; defaults to True
                    png_dir: ...  # optional; path to output PNG figures (default: 'PNG')
                    basin_file: ... # optional; file containing pre-computed basin masks (default: '', masks are computed)
                Transports: ...   # optional; sections for volume/mass transports

            xrformat : boolean, optional
            If True, returns an xarray Dataset with the grid. Otherwise (default), returns an
            object with numpy arrays.

            Raises
            ------
            ValueError
                If a required Case key or the Jobqueue section is missing or empty.
        """

        with open(yaml_path, 'r') as f:
            self.full_config = yaml.load(f, Loader=yaml.Loader)
        self._config = self.full_config['Case']

        # Check if required keys are available and non-empty in diag_config.yml
        required_keys = ("CASEROOT", "SNAME")
        missing_keys = [key for key in required_keys if not self.get_value(key)]
        if missing_keys:
            raise ValueError(
                f"Required key(s) missing or empty: {', '.join(missing_keys)}"
            )

        self.jobqueue_config = self.full_config.get('Jobqueue')
        if not self.jobqueue_config:
            self.jobqueue_config = dask.config.get("jobqueue", {}).get("pbs")
            if not self.jobqueue_config:
                # This should fall back to some default configuration instead
                raise ValueError("'Jobqueue' section missing or empty in diag_config.yml. \n Consult https://jobqueue.dask.org/en/latest/clusters-configuration.html#configuration-files for information on how to set up a user-level jobqueue.yaml file.")

        self.caseroot = self.get_path('CASEROOT')
        self.casename = cime_xmlquery(self.caseroot, 'CASE')

        # Location of MOM6 output files
        dout_s = cime_xmlquery(self.caseroot, 'DOUT_S')
        if dout_s.strip().lower() == 'true':
            self.hist_dir = cime_xmlquery(self.caseroot, 'DOUT_S_ROOT') + '/ocn/hist/'
        else:
            self.hist_dir = cime_xmlquery(self.caseroot, 'RUNDIR')
        print('History directory is:', self.hist_dir)

        self.diag_files = None
        self.diag_fields = None
        self.xrformat = xrformat

        self.start_date = self.get_value('start_date', 'Avg')
        self.end_date = self.get_value('end_date', 'Avg')
        self.ts_start_date = self.get_value('start_date', 'TS')
        self.ts_end_date = self.get_value('end_date', 'TS')
        self.annual_mean = self.get_value('annual_mean', 'TS', True)
        self.label = self.get_value('SNAME')
        self.ocn_diag_root = self.create_output_dir()

        # `or {}` also covers a Transports section present in the yaml but left blank (loaded as None)
        self.transports = self.full_config.get('Transports') or {}

        self.oce_cat = self.get_path('oce_cat', 'Obs') or \
            '/glade/campaign/cgd/oce/projects/CESM-MOM6/diagnostics/oce-catalogs/reference-datasets.yml'
        self.woa = self.get_value('WOA', 'Obs') or 'woa-2018-tx2_3v2-annual-all'
        self.drift = self.get_value('Drift', 'Obs') or self.woa
        self.equatorial = self.get_value('Equatorial', 'Obs') or self.woa
        self.ts_levels = self.get_value('TS_levels', 'Obs') or self.woa
        self.zonal_means = self.get_value('Zonal_Means', 'Obs') or self.woa
        self.mld = self.get_value('MLD', 'Obs') or 'mld-deboyer-2023-tx2_3v2'
        self.aaiw = self.get_value('AAIW', 'Obs') or 'rg-argo-2018'
        self.drifter = self.get_value('Drifter', 'Obs') or 'drifter_climo-tx2_3-monthly'
        self.drifter_depth = float(self.get_value('Drifter_depth', 'Obs') or 15.0)

        self.savefigs = self.get_value('savefigs', 'Misc', True)
        self.png_dir = self.get_path('png_dir', 'Misc') or 'PNG'
        self.basin_file = self.get_path('basin_file', 'Misc') or ''

        if self.get_value('oce_cat', 'Misc') or self.full_config.get('oce_cat'):
            print("WARNING: 'oce_cat' must be under 'Obs'; the value found elsewhere is ignored. "
                  f"Using oce_cat = {self.oce_cat}")

    def get_fnames(self, key, start_date=None, end_date=None):
        """Returns a sorted list of the history files for a given stream, i.e. the
        files matching `hist_dir`/`casename` + `full_config['Fnames'][key]`.

        Files are selected with filter_by_date, by the date at the end of their
        names; see filter_by_date for the details. No files are opened, so
        ds.sel(time=slice(start_date, end_date)) still needs to be applied afterwards.

        Parameters
        ----------
        key : str
            Key into the yaml file's 'Fnames' section (e.g. 'native', 'z', 'rho2').
            The 'static' and 'geom' entries are read by get_grid instead.
        start_date, end_date : str, datetime.date or cftime.datetime, optional
            Bounds of the time range, as 'YYYY-MM-DD' strings or date objects.
            None (default) means no bound on that side; if both are None, all
            matching files are returned (after the exclusions in filter_by_date).

        Returns
        -------
        list of str
            Full paths of the selected files, sorted by name.

        Raises
        ------
        KeyError
            If `key` is not in the Fnames section.
        ValueError
            If start_date is the same as or after end_date.
        FileNotFoundError
            If no files match the pattern, the time range lies outside the files'
            dates, or no file starts within the time range.
        """
        fnames = self.full_config.get('Fnames') or {}
        if key not in fnames:
            raise KeyError(f"'{key}' not found in the Fnames section of diag_config.yml")
        fpaths = glob.glob(os.path.join(self.hist_dir, self.casename + fnames[key]))
        if not fpaths:
            raise FileNotFoundError(f"No files found for stream '{key}' in {self.hist_dir} matching {self.casename + fnames[key]}")

        return filter_by_date(fpaths, start_date, end_date, key=key)

    def get_grid(self, xrformat=None):
        """Returns a MOM6grid instance built from this case's static and geom files.

        The files are `hist_dir`/`casename` + the suffixes given by the 'static'
        and 'geom' keys of the yaml file's 'Fnames' section. If a key is missing,
        the CESM default ('.mom6.h.static.nc' or '.mom6.h.ocean_geometry.nc') is used.

        Parameters
        ----------
        xrformat : boolean, optional
            If provided, overrides self.xrformat for this call (e.g. to get both
            an object-with-numpy-arrays grid and an xarray-Dataset grid from the
            same case).
        """
        prefix = os.path.join(self.hist_dir, self.casename)
        static_file = prefix + self.get_value('static', 'Fnames', '.mom6.h.static.nc')
        geom_file = prefix + self.get_value('geom', 'Fnames', '.mom6.h.ocean_geometry.nc')
        return MOM6grid(static_file, geom_file,
                        xrformat=self.xrformat if xrformat is None else xrformat)

    def get_value(self, var, section='Case', default=None):
        """ Returns the value of a variable in yaml config file.

        The string "none" (any case) is returned as None; other values are
        returned as-is. Use get_path for variables holding paths.

        Parameters
        ----------
        var : string
            Variable name
        section : string, optional
            Top-level section of diag_config.yml to look in (default 'Case').
        default : optional
            Value returned if the section or variable is missing.

        """

        # `or {}` also covers sections present in the yaml but left blank (loaded as None)
        val = (self.full_config.get(section) or {}).get(var, default)

        if type(val) == type("") and val.lower() == "none":
            val = None

        log.info(f"get_value::\n\trequested variable: {section}.{var} \n\treturning value: {val}"\
                 f"\n\ttype: {type(val)}")
        return val

    def get_path(self, var, section='Case', default=None):
        """ Returns the value of a path variable in yaml config file, with
        $VARS and ~ expanded via expand_path. Missing / "none" values are
        returned as None (or `default`).

        Parameters are the same as for get_value.
        """

        val = self.get_value(var, section, default)
        return expand_path(val) if isinstance(val, str) else val

    def create_output_dir(self, subdir=None):
        """Create and return the directory used for diagnostic outputs.

        Uses OCN_DIAG_ROOT from diag_config.yml if set; otherwise defaults to
        'ncfiles' relative to the current working directory (as with create_png_dir).

        Parameters
        ----------
        subdir : str, optional
            Optional subdirectory appended beneath the output directory.

        Returns
        -------
        str
            Path to the output directory.
        """

        output_dir = self.get_path('OCN_DIAG_ROOT') or 'ncfiles'
        if subdir:
            output_dir = os.path.join(output_dir, subdir)

        os.makedirs(output_dir, exist_ok=True)
        return output_dir

    def create_png_dir(self, subdir=None):
        """Create and return the directory used for PNG figures.

        Independent of OCN_DIAG_ROOT: always relative to the current working
        directory (e.g. 'PNG/<subdir>'), since figures and diagnostic output
        files are kept in separate locations.

        Parameters
        ----------
        subdir : str, optional
            Optional subdirectory appended beneath 'PNG'.

        Returns
        -------
        str
            Path to the PNG output directory.
        """

        png_dir = os.path.join(self.png_dir, subdir) if subdir else self.png_dir
        os.makedirs(png_dir, exist_ok=True)
        return png_dir

    @staticmethod
    def convert_prefix_to_regex(prefix):
        prefix_split = prefix.split('%')

        # first add the pre-prefix:
        regex = prefix_split[0]

        # now add date sections:
        for date_str in prefix_split[1:]:
            nchars  = int(date_str[0])
            regex += f'_\d{{{nchars}}}'

        # add .nc
        regex += '.nc'

        return regex

    def get_file_prefix(self, fld_to_search:str, output_freq=None, output_freq_units=None) -> str:
        """Returns the prefix of file including a given field"""

        # first, determine all the files that include the field
        candidate_files = set()
        for fld_name,file_name in self.diag_fields:
            if fld_to_search==fld_name:
                log.info(f"{fld_to_search}, {fld_name}, {file_name}")
                candidate_files.add(file_name)
        log.info(f"{fld_to_search} found in {candidate_files}")

        # second, determine all the files with unmatcing output frequency
        if output_freq!=None or output_freq_units!=None:
            non_matching_files = set()
            for matched_file in candidate_files:
                if (output_freq and self.diag_files[matched_file].output_freq != output_freq) or\
                   (output_freq_units and self.diag_files[matched_file].output_freq_units != output_freq_units):
                    non_matching_files.add(matched_file)

            # final list of candidate files
            candidate_files -= non_matching_files

        # there must be one matching file only
        if len(candidate_files) == 0:
            raise RuntimeError(f"Cannot find '{fld_to_search}' in diag_table")
        elif len(candidate_files) > 1:
            raise RuntimeError(f"Multiple '{fld_to_search}' entries in diag_table. Provide HIST_FILE_PREFIX!")
        else: # only one file including field found
            pass

        file_prefix = candidate_files.pop()
        log.info(f"returning {file_prefix} including {fld_to_search}")
        return file_prefix


    def _parse_diag_table(self):
        diag_table_path = os.path.join(self.get_path('RUNDIR'), 'diag_table')

        with open(diag_table_path,'r') as diag_table:

            # first read the two header files:
            ctr = 0
            for line in diag_table:
                line = line.strip()
                if len(line)>0 and line[0] != '#': # not an empty line or comment line
                    ctr+=1
                    if ctr==2: break

            # now read the file and field blocks
            self.diag_files = dict()
            self.diag_fields = dict()
            within_file_list = True # if false, within field list
            for line in diag_table:
                line = line.strip()
                line = line.replace("'"," ").replace('"',' ').replace(",","")
                line_split = line.split()
                if len(line)>0 and line[0] != '#': # not an empty line or comment line

                    if len(line)>11 and line[1:12]=="ocean_model":
                        within_file_list = False

                    if within_file_list:
                        file_name = line_split[0]
                        self.diag_files[file_name] = DiagFileEntry(
                            output_freq = line_split[1],
                            output_freq_units = line_split[2],
                            file_format = line_split[3],
                            time_axis_units = line_split[4],
                            time_axis_name = line_split[5],
                            new_file_freq = line_split[6] if len(line_split)>6 else None,
                            new_file_freq_units = line_split[7] if len(line_split)>7 else None,
                            start_time = line_split[8] if len(line_split)>8 else None,
                            file_duration = line_split[9] if len(line_split)>9 else None,
                            file_duration_units = line_split[10] if len(line_split)>10 else None
                        )

                    else: # within field list
                        fld_name = line_split[1]
                        file_name = line_split[3]
                        self.diag_fields[fld_name,file_name] = DiagFieldEntry(
                            module_name = line_split[0],
                            output_name = line_split[2],
                            time_sampling = line_split[4],
                            reduction_method = line_split[5],
                            regional_section = line_split[6],
                            packing = line_split[7])


    def _get_file_list(self, fields:list):

        field0 = fields[0]

        # from diag_table, get prefix of file including field:
        hist_file_prefix = self.get_value("HIST_FILE_PREFIX")
        if hist_file_prefix == None:
            if self.diag_files == None:
                self._parse_diag_table()
            hist_file_prefix = self.get_file_prefix(field0)
            for f in fields[1:]:
                if self.get_file_prefix(f) != hist_file_prefix:
                    raise RuntimeError(f"The following fields are spreaded across multiple "+\
                                        "netcdf files with different prefixes")
        else:
            # check if given hist_file_prefix actually exists in diag_table:
            self._parse_diag_table()
            assert hist_file_prefix in self.diag_files, f"Cannot find "+hist_file_prefix+" in diag_table"

        # create a list of all files including the requested fields:
        rundir = self.get_path("RUNDIR")
        dout_s = self.get_value('DOUT_S')
        dout_s_root = self.get_path("DOUT_S_ROOT")
        regex = DiagsCase.convert_prefix_to_regex(hist_file_prefix)
        log.info(f"regex to determine all files including {field0}: {regex}")
        all_nc_files = []
        if rundir != None:
            all_nc_files += [os.path.join(rundir,f) for f in os.listdir(rundir) if f[-3:]=='.nc']
        if dout_s_root and dout_s==True:
            all_nc_files += [os.path.join(dout_s_root,f) for f in os.listdir(dout_s_root) if f[-3:]=='.nc']
        all_matched_files = [f for f in all_nc_files if re.search(regex,f)]
        all_matched_files.sort()
        log.info(f"number of files including {field0}: {len(all_matched_files)}")

        # sanity check:
        assert len(all_matched_files)>0, f"Cannot find any history files including {fields}"

        return all_matched_files

    def stage_dset(self, fields:list):
        """ Generates a dataset containing the given fields for the entire
        duration of a run

        Parameters
        ----------
        fields : list
            The list of fields of this case to include in the dataset to be generated."

        Returns
        -------
        xarray.Dataset
        """

        log.info(f"Constructing a dataset for fields: {fields}")
        file_list = self._get_file_list(fields)
        dset = xr.open_mfdataset(file_list)#, decode_times=False)

        # confine dataset to given list of fields
        if "average_T1" not in fields:
            fields.append("average_T1")
        if "average_T2" not in fields:
            fields.append("average_T2")
        dset = dset[fields]

        return dset

