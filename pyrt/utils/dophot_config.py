#!/usr/bin/python3

import argparse
import configparser
import os
from collections import OrderedDict
import logging
from pyrt.utils.camera_config import parse_camera_model

# Default configuration including filter schemas
DEFAULT_CONFIG = """
[DEFAULT]
astrometry = False
basemag = Sloan_r
verbose = False
autoupdate = False
guessbase = False
johnson = False
makak = False
filter_check = none
stars = False
use_stepwise = True
target_photometry = True
terms = .p3,.r3
catalog = atlas@localhost

[FILTER_SCHEMAS]
JohnsonU = Johnson_U, Johnson_B, Johnson_V, Johnson_R, Johnson_I
JohnsonJ = Johnson_B, Johnson_V, Johnson_R, Johnson_I, J_Vega
SloanU = Sloan_u, Sloan_g, Sloan_r, Sloan_i, Sloan_z
SloanJ = Sloan_g, Sloan_r, Sloan_i, Sloan_z, J
Gaia = BP, G, RP, BP, RP
GaiaJ = Johnson_B, Johnson_V, Johnson_R, Johnson_I, Johnson_I  # Duplicate last filter to create zero color4, avoiding mixed AB/Vega systems
PS = g, r, i, z, y
USNO = B2, R2, I, R1, B1
"""

DEFAULT_CONFIG_FILE = '~/.config/dophot3/config'

def load_config(config_file: str = None):
    """
    Load configuration, properly merging [DEFAULT] sections from both built-in defaults
    and the config file to preserve all keywords.

    :param config_file: Optional path to user config file
    :return: Dictionary containing configuration options including all DEFAULT keywords
    """
    # Load built-in defaults
    default_config = configparser.ConfigParser(default_section=None)
    default_config.read_string(DEFAULT_CONFIG)

    # Create a new config parser for the file config
    file_config = configparser.ConfigParser(default_section=None)

    # Load either the default config file or user-specified file
    if config_file:
        config_path = os.path.expanduser(config_file)
    else:
        config_path = os.path.expanduser(DEFAULT_CONFIG_FILE)

    if os.path.exists(config_path):
        file_config.read(config_path)

    # Start with all keywords from the built-in DEFAULT section
    result = dict(default_config['DEFAULT'])

    # Add all keywords from the file's DEFAULT section, overriding the defaults if they exist
    if 'DEFAULT' in file_config:
        for key, value in file_config['DEFAULT'].items():
            result[key] = value

    # Handle FILTER_SCHEMAS separately
    result['filter_schemas'] = OrderedDict()

    # First add schemas from default config
    if 'FILTER_SCHEMAS' in default_config:
        for schema_name, filters in default_config['FILTER_SCHEMAS'].items():
            result['filter_schemas'][schema_name] = [f.strip() for f in filters.split(',')]

    # Then override/add schemas from file config
    if 'FILTER_SCHEMAS' in file_config:
        for schema_name, filters in file_config['FILTER_SCHEMAS'].items():
            result['filter_schemas'][schema_name] = [f.strip() for f in filters.split(',')]

    return result

def parse_arguments(args=None):
    """
    Parse command-line arguments, integrating with config file options.

    :param args: Command line arguments (if None, sys.argv is used)
    :return: Namespace object containing all configuration options
    """
    # First, we'll create a parser just for the config file argument
    conf_parser = argparse.ArgumentParser(add_help=False)
    conf_parser.add_argument("-c", "--config", default=DEFAULT_CONFIG_FILE,
                             help="Specify config file", metavar="FILE")
    conf_args, remaining_argv = conf_parser.parse_known_args(args)

    # Now we can load the config file
    config = load_config(conf_args.config)

    # Create the main parser
    parser = argparse.ArgumentParser(
        description="Compute photometric calibration for FITS images",
        # Inherit options from config_parser
        parents=[conf_parser]
    )

    # Add arguments, using config values as defaults
    parser.add_argument("-a", "--astrometry", action="store_true", default=config.get('astrometry', 'False'), \
                        help="Refit astrometric solution using photometry-selected stars")
    parser.add_argument("-A", "--aterms", default=config.get('aterms'), help="Terms to fit for astrometry")
    parser.add_argument("--usewcs", default=config.get('usewcs'), help="Use this astrometric solution (file with header)")
    parser.add_argument("-b", "--basemag", default=config.get('basemag', None),
                        help="ID of the base filter to be used while fitting (def=\"Sloan_r\"/\"Johnson_V\")")
    parser.add_argument("-C", "--catalog", default=config.get('catalog'), help="Use this catalog as a reference")
    parser.add_argument("-d", "--date", action='store', help="what to put into the third column (char,mid,bjd), default=mid")
    parser.add_argument("-e", "--enlarge", type=float, default=config.get('enlarge'), help="Enlarge catalog search region")
    parser.add_argument("-f", "--filter", default=config.get('filter'), help="Override filter info from fits")
    parser.add_argument("--schema", default=config.get('schema'), help="Override filter schema (e.g., 'JohnsonU', 'SloanJ', 'PS')")
    parser.add_argument("-F", "--flat", help="Produce flats", action='store_true')
    parser.add_argument("-g", "--guessbase", action="store_true", default=config.get('guessbase', 'False'),
                        help="Try and set base filter from fits header (implies -j if Bessel filter is found)")
    parser.add_argument("-j", "--johnson", action="store_true", default=config.get('johnson', 'False'),
                        help="Use Stetson Johnson/Cousins filters and not SDSS")
    parser.add_argument("-X", "--tryflt", action='store_true', help="Try different filters (broken)")
    parser.add_argument("-G", "--gain", action='store', help="Provide camera gain (default: header GAIN, else cameras.ini)", type=float, default=config.get('gain'))
    parser.add_argument("-i", "--idlimit", help="Set a custom idlimit", type=float, default=config.get('idlimit'))
    parser.add_argument("-k", "--makak", help="Makak tweaks", action='store_true', default=config.get('makak','False'))
    parser.add_argument("-R", "--redlim", help="Do not get stars redder than this g-r", type=float, default=config.get("redlim"))
    parser.add_argument("-B", "--bluelim", help="Do not get stars bler than this g-r", type=float, default=config.get("bluelim"))
    parser.add_argument("-l", "--maglim", help="Do not get stars fainter than this limit", type=float, default=config.get("maglim"))
    parser.add_argument("-L", "--brightlim", help="Do not get any less than this mag from the catalog to compare", type=float)
    parser.add_argument("-m", "--margin", help="Modify the magnitude margin for star selection (default=2.0)", type=float, default=config.get("margin",2.0))
    parser.add_argument("-M", "--model", help="Read model from a file", type=str)
    parser.add_argument("--use-stepwise", action="store_true", default=config.get('use_stepwise', 'True'),
                        help="Default behavior for unmarked terms: use stepwise regression (default) vs direct fitting")
    parser.add_argument("-p", "--plot", help="Produce plots", action='store_true')
    parser.add_argument("-r", "--reject", help="No outputs for Reduced Chi^2 > value", type=float)
    parser.add_argument("--remove-spatial", help="Remove spatial terms and concentrate to color response fit", action='store_true')
    parser.add_argument("--filter-check", choices=['none', 'warn', 'strict', 'discover', 'n', 'w', 's', 'd'],
                        default=config.get('filter_check', 'none'),
                        help="Filter validation mode: none=trust header, warn=validate and warn on mismatch, strict=reject on mismatch, discover=ignore header and find best filter")
    parser.add_argument("-s", "--stars", action='store_true', default=config.get('stars', 'False'), help="Output fitted numbers to a file")
    parser.add_argument("--max-stars", type=int, default=config.get('max_stars'),
                        help="Maximum number of matched stars per image to use for fitting (randomly subsampled if exceeded)")
    parser.add_argument("--color-bin-max", type=int, default=config.get('color_bin_max'), metavar="N",
                        help="At most N matched stars per 0.1 mag of g-r (the schema's first colour) per image: "
                             "with many images the fit covers the colour axis evenly (colour response fits)")
    parser.add_argument("--workers", type=int, default=config.get('workers'),
                        help="Processes for the stepwise term search (default: in-process; 0 = one per CPU, worth it only when trials are slow, e.g. with nonlinear terms on large frames)")
    parser.add_argument("-S", "--sip", help="Maximum order of SIP refinement for the astrometric solution (0=disable); orders are added one at a time while each pays off (see --sip-gain)", type=int)
    parser.add_argument("--sip-gain", type=float, default=config.get('sip_gain'),
                        help="Minimum relative WSSR improvement for the next SIP order to be kept, besides being significant (default 0.02; 0 = significance alone)")
    parser.add_argument("-u", "--autoupdate", action='store_true', help="Update .det if .fits is newer", default=config.get('autoupdate', 'False'))
    parser.add_argument("--force-regen", action='store_true', help="Force regeneration of .det file (runs phcat+cat2det)", default=False)
    parser.add_argument("-U", "--terms",
                        help="Extended term specification: PC=0.2 (initial value), #PC=0.2 (fixed), @term (stepwise), &term (always), .p3/.r2 (macros). Supports mixed strategies (cf. terms-explained.md)",
                        type=str, default=config.get('terms', ''))
    parser.add_argument("-w", "--weight", action='store_true', help="Produce weight image")
    parser.add_argument("-W", "--save-model", help="Write model into a file", type=str)
    parser.add_argument("-y", "--fit-xy", action='store_true', help="Fit xy tilt for each image separately (i.e. terms PX/PY)")
    parser.add_argument("-z", "--refit-zpn", action='store_true', help="Refit the ZPN radial terms")
    parser.add_argument("--save-wcs", nargs='?', const=True, default=False, metavar='FILE',
                        help="Write WCS solution to .wcs file (astrometry.net format). Without FILE argument, uses input filename with .wcs extension")
    parser.add_argument("-K", "--zpn-from-camera", action='store_true',
                        help="Use the camera ZPN model of cameras.ini instead of the header WCS: with -z as the start "
                             "(even if the header holds a ZPN solution), without -z held fixed (only CD and CRVAL fitted). "
                             "Matching uses the header WCS, so start from pyrt-field-solve -K, which anchors the model to "
                             "the astrometry.net stars")
    parser.add_argument("--camera-model", metavar="MODEL", default=config.get('camera_model'),
                        help="Camera model for -K given here instead of cameras.ini (implies -K): KEY=VALUE pairs "
                             "like 'PV2_3=18.2,CRPIX1=779,CRPIX2=621' (keys proj, PV2_n, CRPIX1/2, always_fit; "
                             "CRPIX in full-frame pixels), or a solved frame (FITS, .wcs, .ecsv) to take proj, "
                             "PV2_n and CRPIX from")
    parser.add_argument("--keep-bad-wcs", action='store_true',
                        help="Write the astrometric solution even when judged ASTQUAL=BAD (for debugging)")
    parser.add_argument("-Z", "--single-zeropoint", action='store_true', help="Use single common zeropoint instead of per-image zeropoints (enables all-sky fitting)")
    parser.add_argument("--szp", action='store_true', help="use SZP while fitting astrometry")
    parser.add_argument("--target-photometry", action='store_true', 
                        default=config.get('target_photometry', 'True'),
                        help="Enable direct photometry of RTS2 target coordinates (default: True)")
    parser.add_argument("--exclude-target", action='store_true',
                        default=config.get('exclude_target', 'True'),
                        help="Exclude the target object from photometric calibration (useful for variable sources) (default: True)")

    parser.add_argument("--keep-extended", action='store_true',
                        default=config.get('keep_extended', 'False'),
                        help="Keep catalog objects without proper motion (likely galaxies) in the photometric fit")

    parser.add_argument("-v", "--verbose", action="store_true",
                        default=config.get('verbose', 'False'), help="Print debugging info")
#   parser.add_argument("files", help="Frames to process", nargs='+', action='extend', type=str)
    parser.add_argument("files", nargs='+', help="Frames to process")

    # Parse remaining arguments
    args = parser.parse_args(remaining_argv)

    # Add the filter schemas to the parsed arguments
    args.filter_schemas = config['filter_schemas']

    # Convert string 'True'/'False' to boolean for action="store_true" arguments
    for arg in ['astrometry', 'guessbase', 'johnson', 'verbose', 'makak', 'use_stepwise', 'stars', 'autoupdate', 'target_photometry', 'exclude_target', 'single_zeropoint', 'keep_extended']:
        setattr(args, arg, str(getattr(args, arg)).lower() == 'true')

    if args.camera_model:
        try:
            parse_camera_model(args.camera_model)
        except (ValueError, OSError) as e:
            parser.error(f"--camera-model: {e}")
        args.zpn_from_camera = True

    return args

# Example usage
if __name__ == "__main__":
    options = parse_arguments()
    print(options)
