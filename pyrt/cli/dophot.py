#!/usr/bin/env python3

import os
import re
import sys
import time
import logging
import signal
import argparse
from contextlib import suppress
import subprocess
import shutil
import stat

import numpy as np

import astropy.io.fits
import astropy.wcs
from astropy.table import Table

import concurrent.futures
from copy import deepcopy

# This is to silence a particular annoying warning (MJD not present in a fits file)
import warnings
from astropy.wcs import FITSFixedWarning
warnings.simplefilter('ignore', category=FITSFixedWarning)

from pyrt.core import fotfit
from pyrt.catalog.catalog import Catalog
from pyrt.cli.cat2det import remove_junk
from pyrt.core.refit_astrometry import refit_astrometry, refit_astrometry_multi
from pyrt.utils.file_utils import try_det, try_img, write_region_file, write_ecsv
from pyrt.utils.dophot_config import parse_arguments
from pyrt.utils.camera_config import CameraParams
from pyrt.core.data_handling import PhotometryData, make_pairs_to_fit, compute_zeropoints_all_filters
from pyrt.core.match_stars import process_image_with_dynamic_limits
from pyrt.core.stepwise_regression import perform_stepwise_regression, parse_terms, expand_pseudo_term

from pyrt.utils.filter_matching import determine_filter

if sys.version_info[0]*1000+sys.version_info[1]<3008:
    print(f"Error: python3.8 or higher is required (this is python {sys.version_info[0]}.{sys.version_info[1]}.{sys.version_info[2]})")
    sys.exit(-1)

def airmass(z):
    """ Compute astronomical airmass according to Rozenberg(1966) """
    cz = np.cos(z)
    return 1/(cz + 0.025 * np.exp(-11*cz) )

def summag(magarray):
    """add two magnitudes of the same zeropoint"""
    return -2.5 * np.log10(np.sum( np.power(10.0, -0.4*np.array(magarray))) )

def print_image_line(det, flt, Zo, Zoe, target=None, idnum=0):
    ''' print photometric status for an image '''
    if target==None:
        tarmag=Zo+det.meta['LIMFLX3']
        tarerr=">"
        tarstatus="not_found"
    else:
        tarmag=Zo+target['MAG_AUTO']
        tarerr="%6.3f"%(target['MAGERR_AUTO'])
        tarstatus="ok"

    print("%s %14.6f %14.6f %s %3.0f %6.3f %4d %7.3f %6.3f %7.3f %6.3f %7.3f %s %d %s %s"%(
        det.meta['FITSFILE'], det.meta['JD'], det.meta['JD']+det.meta['EXPTIME']/86400.0/2, flt, det.meta['EXPTIME'],
        det.meta['AIRMASS'], idnum, Zo, Zoe, (det.meta['LIMFLX10']+Zo),
        (det.meta['LIMFLX3']+Zo), tarmag, tarerr, 0, det.meta['OBSID'], tarstatus))

    return


# WCS keywords plus pyrt's AST* quality keys, copied together so they always describe one solution
_WCS_KEY = re.compile(r'^(WCSAXES|CTYPE\d|CUNIT\d|CRVAL\d|CRPIX\d|CDELT\d|CROTA\d|CD\d_\d|PC\d_\d|PV\d_\d+'
                      r'|[AB]P?_ORDER|[AB]P?_\d+_\d+|LONPOLE|LATPOLE|EQUINOX|RADESYS|AST[A-Z]+)$')
REFUSED_TAG = "pyrt astrometric refit refused:"

def write_refused_wcs(fitsfile, meta, reason):
    """A refused refit leaves the input solution in place: copy the input (meta) WCS
    and its AST* keys verbatim, so the header describes the WCS that is really there.
    One HISTORY card says why; an older pyrt refusal card is replaced, not stacked
    (astrometry.net-style HISTORY growth once overflowed headers)."""
    with astropy.io.fits.open(fitsfile, mode='update') as hdul:
        hdr = hdul[0].header
        for key in [k for k in hdr.keys() if _WCS_KEY.match(k)]:
            hdr.remove(key, ignore_missing=True, remove_all=True)
        for key, value in meta.items():
            if isinstance(key, str) and _WCS_KEY.match(key) and isinstance(value, (int, float, str, np.integer)):
                hdr[key] = value
        history = [str(h) for h in hdr.get('HISTORY', []) if not str(h).startswith(REFUSED_TAG)]
        hdr.remove('HISTORY', ignore_missing=True, remove_all=True)
        for h in history:
            hdr.add_history(h)
        hdr.add_history(f"{REFUSED_TAG} {reason}"[:72])

def write_stars_file(data, ffit, imgwcs, filename="stars"):
    """
    Write star data to a file for visualization purposes.

    Parameters:
    data : PhotometryData
        The PhotometryData object containing all star data
    ffit : object
        The fitting object containing the model and fit results
    filename : str, optional
        The name of the output file (default is "stars")
    """
    # Ensure we're using the most recent mask (likely the combined photometry and astrometry mask)
    #current_mask = data.get_current_mask()
    current_mask = data.get_current_mask()
    data.use_mask('default')

    # Get all required arrays
    fd_plot = data.get_fitdata('x', 'y', 'adif', 'coord_x', 'coord_y', 'color1', 'color2', 'color3', 'color4', 'img', 'dy', 'ra', 'dec', 'image_x', 'image_y', 'cat_x', 'cat_y', 'airmass')

    # Calculate model magnitudes using fotparams
    model_mags = ffit.model(np.array(ffit.fitvalues), fd_plot.fotparams)

    # Calculate astrometric residuals (if available)
    try:
        astx, asty = imgwcs.all_world2pix(fd_plot.ra, fd_plot.dec, 1)
        ast_residuals = np.sqrt((astx - fd_plot.image_x)**2 + (asty - fd_plot.image_y)**2)
    except (KeyError, ValueError, RuntimeError, AttributeError, Exception):
        # If astrometric data is not available or WCS transformations fail
        # (e.g. a photometry-only fit over many images: no single WCS)
        astx = asty = np.full_like(fd_plot.x, np.nan, dtype=float)
        ast_residuals = np.zeros_like(fd_plot.x)

    # Create a table with all the data
    stars_table = Table([
        fd_plot.x, fd_plot.adif, fd_plot.image_x, fd_plot.image_y, fd_plot.color1, fd_plot.color2, fd_plot.color3, fd_plot.color4,
        model_mags, fd_plot.dy, fd_plot.ra, fd_plot.dec, astx, asty, ast_residuals, current_mask, current_mask, current_mask, fd_plot.cat_x, fd_plot.cat_y,
        fd_plot.img
    ], names=[
        'cat_mags', 'airmass', 'image_x', 'image_y', 'color1', 'color2', 'color3', 'color4',
        'model_mags', 'mag_err', 'ra', 'dec', 'ast_x', 'ast_y', 'ast_residual', 'mask', 'mask2', 'mask3', 'cat_x', 'cat_y', 'img'
    ])

    # Add column descriptions
    stars_table['cat_mags'].description = 'Catalog magnitude'
    stars_table['airmass'].description = 'Airmass difference from mean'
    stars_table['image_x'].description = 'X coordinate in image'
    stars_table['image_y'].description = 'Y coordinate in image'
    stars_table['color1'].description = 'Color index 1'
    stars_table['color2'].description = 'Color index 2'
    stars_table['color3'].description = 'Color index 3'
    stars_table['color4'].description = 'Color index 4'
    stars_table['model_mags'].description = 'Observed magnitude'
    stars_table['mag_err'].description = 'Magnitude error'
    stars_table['ra'].description = 'Right Ascension'
    stars_table['dec'].description = 'Declination'
    stars_table['ast_x'].description = 'Model position X'
    stars_table['ast_y'].description = 'Model position Y'
    stars_table['ast_residual'].description = 'Astrometric residual'
    stars_table['mask'].description = 'Boolean mask (True for included points)'
    stars_table['mask2'].description = 'Boolean mask (True for included points)'
    stars_table['mask3'].description = 'Boolean mask (True for included points)'
    stars_table['cat_x'].description = 'X coordinate in catalog'
    stars_table['cat_y'].description = 'Y coordinate in catalog'

    # Write the table to a file
    stars_table.write(filename, format='ascii.ecsv', overwrite=True)

def terms_need_schema_reference(base_terms):
    """True when the model terms (SC, XC, F<n>) require the reference filter at schema position [1]."""
    return ('SC' in base_terms or 'XC' in base_terms or
            any(len(t) >= 2 and t[0] == 'F' and t[1:].isdigit() for t in base_terms))


def user_term_names(terms):
    """Base names of the terms in a -U string (prefixes &/#/*/., values and :n suffixes stripped)."""
    names = set()
    for t in (terms or '').split(','):
        t = t.strip().lstrip('&#*.').split('=')[0].split(':')[0]
        if t:
            names.add(t)
    return names


def perform_photometric_fitting(data, options, metadata):
    """
    Perform photometric fitting on the data using forward stepwise regression,
    with proper handling of initial values from loaded models.

    Args:
    data (PhotometryData): Object containing all photometry data.
    options (argparse.Namespace): Command line options.
    metadata (list): Metadata for the images being processed.

    Returns:
    fotfit.fotfit: The fitted photometry model.
    """
    # Set initial filter from already-determined metadata (from main loop)
    data.set_current_filter(metadata[0]['PHFILTER'])
    photometric_system = metadata[0]['PHSYSTEM']


    # Unified zeropoint computation and filter validation/discovery
    zeropoints, final_filter, filter_results = compute_zeropoints_all_filters(data, metadata, options)

    # Update photometric system and schema if filter changed
    if final_filter != metadata[0]['PHFILTER']:
        try:
            from filter_matching import get_catalog_filters, find_compatible_schema
            catalog_name = 'makak' if options.makak else options.catalog
            available_filters = get_catalog_filters(catalog_name)

            if final_filter in available_filters:
                photometric_system = available_filters[final_filter].system
                # Find new compatible schema
                new_schema = find_compatible_schema(available_filters, options.filter_schemas, final_filter)
                if new_schema:
                    metadata[0]['PHSCHEMA'] = new_schema
            else:
                photometric_system = 'AB'  # Default fallback
        except:
            photometric_system = 'AB'  # Safe fallback

        # Update metadata for all images (discover mode finds one filter for entire dataset)
        for meta in metadata:
            meta['PHFILTER'] = final_filter
            meta['PHSYSTEM'] = photometric_system
            if 'new_schema' in locals() and new_schema:
                meta['PHSCHEMA'] = new_schema

    # Check for filter consistency across all images (after any corrections)
    if len(metadata) > 1:
        filter_list = [meta['PHFILTER'] for meta in metadata]
        unique_filters = set(filter_list)
        if len(unique_filters) > 1:
            print(f"ERROR: Mixed filters detected after validation: {sorted(unique_filters)}")
            filter_counts = {}
            for f in filter_list:
                filter_counts[f] = filter_counts.get(f, 0) + 1
            print(f"Filter distribution: {filter_counts}")
            print("Cannot fit mixed filters in single run. Process images separately.")
            sys.exit(1)

    # Compute colors and apply color limits
    data.compute_colors_and_apply_limits(metadata[0]['PHSCHEMA'], options)

    # Initialize fitting object
    ffit = fotfit.fotfit(fit_xy=options.fit_xy)

    # Note: ffit.zero is obsolete - zeropoints are now handled as regular terms (Z or Z:1, Z:2, etc.)

    # Create a dictionary to store initial values from loaded model
    initial_values = {}
    if options.model:
        ffit.readmodel(options.model)
        # Store initial values from the loaded model
        for term, value in zip(ffit.fixterms + ffit.fitterms,
                             ffit.fixvalues + ffit.fitvalues):
            initial_values[term] = value
        print(f"Model imported from {options.model}")
        print(f"Loaded initial values from model for terms: {list(initial_values.keys())}")

    # Load from RESPONSE header if no model file and single image
    elif len(metadata) == 1 and 'RESPONSE' in metadata[0]:
        response_string = metadata[0]['RESPONSE']
        # Parse RESPONSE manually to get initial values and put them in ffit for stepwise to see
        for chunk in response_string.split(","):
            if '=' not in chunk:
                continue
            term, strvalue = chunk.split("=")
            if term in ['FILTER', 'SCHEMA']:
                continue
            try:
                value = float(strvalue)
                initial_values[term] = value
                # Don't add to ffit - let the unified system handle all terms identically
            except ValueError:
                continue
        print(f"Loaded initial values from RESPONSE header for terms: {list(initial_values.keys())}")
        print(f"RESPONSE: {response_string}")

    # Perform initial fit with just the zeropoints
    fd = data.get_fitdata('y', 'adif', 'coord_x', 'coord_y', 'color1', 'color2', 'color3', 'color4', 'img', 'x', 'dy', 'image_x', 'image_y', 'airmass')

    # Add zeropoint terms to initial values only if not already present
    if options.single_zeropoint:
        if 'Z' not in initial_values:
            avg_zp = np.mean(zeropoints)
            initial_values['Z'] = avg_zp
            print(f"Single zeropoint mode: Using computed Z={avg_zp:.6f} as initial value")
        else:
            print(f"Single zeropoint mode: Using loaded Z={initial_values['Z']:.6f}")
    else:
        # Use per-image zeropoints
        for i, zp in enumerate(zeropoints, 1):
            zp_term = f"Z:{i}"
            if zp_term not in initial_values:
                initial_values[zp_term] = zp
        loaded_zp_terms = [k for k in initial_values.keys() if k.startswith('Z:')]
        computed_zp_terms = [f"Z:{i}" for i in range(1, len(zeropoints) + 1)]
        print(f"Multi-image zeropoints: computed {computed_zp_terms}, loaded {loaded_zp_terms}")

    # Build terms string starting with zeropoint terms
    terms_parts = []
    if options.single_zeropoint:
        terms_parts.append("&Z")  # Always direct (forced) term
    else:
        # Add per-image zeropoint terms
        zp_terms = [f"&Z:{i}" for i in range(1, len(zeropoints) + 1)]
        terms_parts.extend(zp_terms)

    # Add per-image PX/PY terms if fit_xy is enabled (compact form)
    if options.fit_xy:
        terms_parts.append("&*.p")  # Expands to &*PX,&*PY automatically

    # Add user terms if specified
    if options.terms:
        terms_parts.append(options.terms)

    extended_terms = ",".join(terms_parts)

    # Parse extended term syntax with auto-added zeropoints
    parsed_terms = parse_terms(extended_terms, len(metadata))
    print(f"Extended terms string: {extended_terms}")
    print(f"Parsed terms: stepwise={parsed_terms['stepwise']}, direct={parsed_terms['direct']}, "
          f"fixed={list(parsed_terms['fixed'].keys())}, default={parsed_terms['default']}")

    # Check if SC or XC terms are present and validate reference filter position
    all_terms = (parsed_terms['stepwise'] + parsed_terms['direct'] +
                 list(parsed_terms['fixed'].keys()) + parsed_terms['default'])
    # Strip per-image suffixes and modifiers to get base term names
    base_terms = set()
    for term in all_terms:
        # Remove :n suffix if present
        base_term = term.split(':')[0] if ':' in term else term
        base_terms.add(base_term)

    if terms_need_schema_reference(base_terms):
        schema_name = metadata[0]['PHSCHEMA']
        if schema_name and schema_name in options.filter_schemas:
            schema = options.filter_schemas[schema_name]
            required_ref_filter = schema[1]  # SC/XC/F<n> require reference filter at position 1
            current_ref_filter = metadata[0]['PHFILTER']

            if current_ref_filter != required_ref_filter:
                print(f"WARNING: SC/XC terms require reference filter to be at position 1 in schema")
                print(f"         Schema '{schema_name}': {schema}")
                print(f"         Current reference filter: {current_ref_filter}")
                print(f"         Required reference filter: {required_ref_filter}")
                print(f"         Updating reference filter to {required_ref_filter}")

                # Update reference filter in all metadata
                for meta in metadata:
                    meta['PHFILTER'] = required_ref_filter

                # Update data object's current filter
                data.set_current_filter(required_ref_filter)

                # Need to recompute zeropoints with the new reference filter
                print(f"Recomputing zeropoints with corrected reference filter...")
                zeropoints, _, _ = compute_zeropoints_all_filters(data, metadata, options)

                # Update initial values with new zeropoints
                if options.single_zeropoint:
                    avg_zp = np.mean(zeropoints)
                    initial_values['Z'] = avg_zp
                    print(f"Updated single zeropoint: Z={avg_zp:.6f}")
                else:
                    for i, zp in enumerate(zeropoints, 1):
                        zp_term = f"Z:{i}"
                        initial_values[zp_term] = zp
                    print(f"Updated per-image zeropoints: Z:1..Z:{len(zeropoints)}")

            # F<n> terms need to map schema positions back to actual filters at
            # model-evaluation time; SC/XC don't strictly need this (they only
            # consume the already-computed color1..color4 columns), but there's
            # no harm in giving them the same information.
            ffit.set_filter_info(required_ref_filter, schema)
        elif has_flux_terms:
            raise ValueError(
                f"F<n> terms require a known photometric schema, but "
                f"PHSCHEMA={schema_name!r} is not in the configured filter_schemas."
            )

    # Merge initial values from model file and command line
    combined_initial_values = {**initial_values, **parsed_terms['initial_values']}

    # Determine term assignment based on --use-stepwise default and per-term modifiers
    if options.use_stepwise:
        # Default behavior is stepwise for unmarked terms
        stepwise_terms = parsed_terms['stepwise'] + parsed_terms['default']
        direct_terms = parsed_terms['direct']
        print(f"Default: stepwise. Stepwise terms: {stepwise_terms}, Direct terms: {direct_terms}")
    else:
        # Default behavior is direct for unmarked terms
        stepwise_terms = parsed_terms['stepwise']
        direct_terms = parsed_terms['direct'] + parsed_terms['default']
        print(f"Default: direct. Stepwise terms: {stepwise_terms}, Direct terms: {direct_terms}")

    # Set up fixed terms first
    ffit.fixall()  # Reset all terms
    if parsed_terms['fixed']:
        fixed_terms = list(parsed_terms['fixed'].keys())
        fixed_values = list(parsed_terms['fixed'].values())
        print(f"Setting fixed terms: {dict(zip(fixed_terms, fixed_values))}")
        ffit.fixterm(fixed_terms, values=fixed_values)

    # Handle the unified fitting approach
    print(f"Using unified stepwise approach:")
    print(f"  - Always selected (direct): {direct_terms}")
    print(f"  - Stepwise candidates: {stepwise_terms}")

    # Pass combined initial values to stepwise regression
    options._combined_initial_values = combined_initial_values

    # Perform stepwise regression with always-selected direct terms
    # This handles all cases: with stepwise terms, without stepwise terms, or only direct terms
    selected_stepwise_terms, final_wssrndf = perform_stepwise_regression(
        data, ffit, stepwise_terms, options, metadata, always_selected=direct_terms
    )

    # The result already includes both direct terms (always selected) and stepwise terms
    selected_terms = selected_stepwise_terms

    print(f"Final fit variance: {ffit.wssrndf}")
    if selected_terms:
        # Filter out Z:n terms from grouped display (they're shown in 2D table)
        non_z_terms = [t for t in selected_terms if not (t.startswith('Z:') or t == 'Z')]
    else:
        print("No terms selected")

    return ffit

PHQ_SYS = 0.02          # tolerated systematic offset of a cell median (mag)
PHQ_MAX_CHI2C = 3.0     # chi2/dof of per-cell median residuals
PHQ_MAX_CELL = 0.05     # a cell must also be off by this much (mag) to count

def assess_photometry(data, ffit, meta, img_idx=0):
    """
    Flag frames whose photometric residuals are not uniform over the chip (cloud
    patches, obstructions, vignetting the model cannot follow).  Only a flag: nothing
    in pyrt acts on it, the consumer decides (a photometric database may skip such
    frames, real-time processing should not).

    Uses all matched stars (not only those kept by the fit, which would clip
    the dimmed ones), medians of model residuals in 4x4 chip cells.
    Returns (PHQUAL, PHCMAX, reasons): PHQUAL is OK or PARTIAL, PHCMAX the
    largest |cell median| in mag (positive = stars fainter than the model).
    """
    mask = data._current_mask
    data.use_mask('default')
    fd = data.get_fitdata('y', 'adif', 'coord_x', 'coord_y', 'color1', 'color2', 'color3',
                          'color4', 'img', 'x', 'dy', 'image_x', 'image_y', 'airmass')
    data.use_mask(mask)

    sel = np.asarray(fd.img) == img_idx
    res = (ffit.model(np.array(ffit.fitvalues), fd.fotparams) - fd.x)[sel]   # >0: fainter than the catalogue
    x, y = fd.image_x[sel], fd.image_y[sel]
    W = meta.get('IMGAXIS1', meta.get('IMAGEW'))
    H = meta.get('IMGAXIS2', meta.get('IMAGEH'))

    good = np.isfinite(res) & (np.abs(res - np.median(res)) < 1.0)   # drop mismatches
    res, x, y = res[good], x[good], y[good]
    if len(res) < 48:
        return "OK", 0.0, ""
    # only the non-uniformity counts: a common offset (the fit's clipping or weighting
    # setting the zero point away from the median of all matches) is not a patch
    res = res - np.median(res)
    sig = 1.4826 * np.median(np.abs(res))

    ix = np.clip(((x - 0.5) / W * 4).astype(int), 0, 3)
    iy = np.clip(((y - 0.5) / H * 4).astype(int), 0, 3)
    cells = np.full(16, np.nan)
    chi2, dof = 0.0, 0
    for cell in range(16):
        c = ix + 4 * iy == cell
        n = np.sum(c)
        if n < 5:
            continue
        cells[cell] = np.median(res[c])
        chi2 += cells[cell]**2 / ((1.2533 * sig)**2 / n + PHQ_SYS**2)
        dof += 1
    chi2c = chi2 / dof if dof else np.nan
    cmax = cells[np.nanargmax(np.abs(cells))] if dof else 0.0

    grid = "/".join(" ".join("  .  " if np.isnan(v) else f"{v:+.2f}" for v in cells[4*r:4*r+4])
                    for r in range(3, -1, -1))
    reasons = []
    if chi2c > PHQ_MAX_CHI2C and abs(cmax) > PHQ_MAX_CELL:
        reasons.append(f"cells off by up to {cmax:+.2f} mag (CHI2C={chi2c:.3g}, limit {PHQ_MAX_CHI2C})")
    qual = "PARTIAL" if reasons else "OK"
    msg = f"Photometry quality [{img_idx}]: {qual} (CHI2C={chi2c:.4g} CMAX={cmax:+.3f} SIG={sig:.3f}) cells top->bottom: {grid}"
    logging.info(msg)
    print(msg)
    return qual, float(cmax), "; ".join(reasons)

def load_model_from_file(ffit, model_file):
    """
    Load a photometric model from a file.

    Args:
    ffit (fotfit.fotfit): The photometric fitting object.
    model_file (str): Path to the model file.
    """
    model_paths = [
        model_file,
        f"/home/mates/pyrt/model/{model_file}.mod"
        #f"/home/mates/pyrt/model/{model_file}-{ffit.det.meta['FILTER']}.mod"
    ]
    for path in model_paths:
#        try:
            ffit.readmodel(path)
            print(f"Model imported from {path}")
            return
#        except:
#            pass
    print(f"Cannot open model {model_file}")

def update_det_file(fitsimgf: str, options): #  -> Tuple[Optional[Table], str]:
    """Update the .det file using cat2det (pyrt-cat2det when installed)."""
    # Try installed command first, fall back to module for source runs
    import shutil
    if shutil.which("pyrt-cat2det"):
        cmd = ["pyrt-cat2det"]
    else:
        # Fall back to running as module (for source/development)
        cmd = [sys.executable, "-m", "pyrt.cli.cat2det"]

    if options.verbose:
        cmd.append("-v")
    if options.filter:
        cmd.extend(["-f", options.filter])
    if options.force_regen:
        cmd.append("--force-regen")
    cmd.append(fitsimgf)

    print(f"Running: {' '.join(cmd)}")
    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        print(f"Error running cat2det: {e}")
        return "", None

    return try_det(os.path.splitext(fitsimgf)[0] + ".det", options.verbose)

def validate_det_file_keywords(det, detf):
    """
    Validate that a .det file contains all critical keywords required for processing.

    Returns:
        tuple: (is_valid: bool, missing_keywords: list)
    """
    # Critical keywords that MUST be present in .det file (set by cat2det)
    # These are used throughout dophot and match_stars without defensive checks
    critical_keywords = [
        # WCS and field geometry (used for catalog queries and coordinate transforms)
        'FIELD',      # Field size in degrees - used in match_stars.py:271
        'CTRRA',      # Field center RA - used in match_stars.py:283
        'CTRDEC',     # Field center DEC - used in match_stars.py:284
        'CTRX',       # Image center X - used in dophot.py:476, data_handling.py:348
        'CTRY',       # Image center Y - used in dophot.py:477, data_handling.py:349
        'IMGAXIS1',   # Image width - used in dophot.py:609
        'IMGAXIS2',   # Image height - used in dophot.py:609

        # Image properties (used for PSF and background calculations)
        'FWHM',       # Full width half maximum - used in dophot.py:628
        'BGSIGMA',    # Background sigma - used in dophot.py:628

        # Observation metadata (used in output and corrections)
        'FITSFILE',   # FITS filename - used in dophot.py:63, 547, 586, 689
        'FILTER',     # Filter name - used in dophot.py:689, 820
        'JD',         # Julian date - used in dophot.py:677, 689
        'EXPTIME',    # Exposure time - used in dophot.py:63, 677, 689
        'AIRMASS',    # Airmass - used in dophot.py:567, 686, 689

        # Observatory location (used for airmass calculations in data_handling.py)
        'LATITUDE',   # Observatory latitude - used in data_handling.py:327
        'LONGITUD',   # Observatory longitude - used in data_handling.py:328
        'ALTITUDE',   # Observatory altitude - used in data_handling.py:329
    ]

    # Important keywords that should be present but have some defensive handling
    important_keywords = [
        'LIMFLX3',    # 3-sigma detection limit - used in match_stars.py:189, dophot.py:54
                      # Note: may not be set by cat2det if too few detections (see pyrt-cat2det:186)
        'OBSID',      # Observation ID - used in dophot.py:689
        'OBJRA',      # Target RA - used in match_stars.py:82, 88 (set to -100 if no target)
        'OBJDEC',     # Target DEC - used in match_stars.py:82, 88 (set to -100 if no target)
    ]

    missing_critical = []
    missing_important = []

    for keyword in critical_keywords:
        if keyword not in det.meta:
            missing_critical.append(keyword)

    for keyword in important_keywords:
        if keyword not in det.meta:
            missing_important.append(keyword)

    return (len(missing_critical) == 0, missing_critical, missing_important)

def should_update_det_file(det, fitsimg, detf, fitsimgf, options):
    """Determine if the .det file should be updated."""
    if det is None and fitsimg is not None:
        return True

    # Force regeneration if requested
    if options.force_regen:
        if fitsimg is None:
            print(f"\nERROR: Cannot regenerate .det file - no FITS file found.")
            print(f"To regenerate '{detf}', you need the corresponding FITS file.")
            import sys
            sys.exit(1)
        if det is not None:
            logging.info("Force regeneration requested (--force-regen), regenerating .det file...")
        return True

    # Validate critical keywords in .det file
    if det is not None:
        is_valid, missing_critical, missing_important = validate_det_file_keywords(det, detf)

        if not is_valid:
            print(f"\nERROR: .det file '{detf}' is missing critical keywords: {', '.join(missing_critical)}")
            print("This .det file was likely created with an older version of pyrt or is corrupted.")
            print("Please regenerate the .det file using one of these methods:")
            if fitsimgf:
                print(f"  1. Run: pyrt-dophot --force-regen {fitsimgf}")
                print(f"  2. Delete {detf} and re-run dophot with the FITS file")
                print(f"  3. Manually run: pyrt-cat2det {fitsimgf}")
            else:
                print(f"  1. Find the original FITS file and run: pyrt-cat2det <fits_file>")
                print(f"  2. Or run: pyrt-dophot --force-regen <fits_file>")
            import sys
            sys.exit(1)

        # Warn about missing important keywords but allow processing to continue
        if missing_important:
            logging.warning(f".det file '{detf}' is missing non-critical keywords: {', '.join(missing_important)}")
            logging.warning("Processing will continue but some features may not work correctly.")

    if det is not None and fitsimg is not None and options.autoupdate:
        return os.path.getmtime(fitsimgf) > os.path.getmtime(detf)
    return False

def process_input_file(arg, options):
    """Modified to handle spatial detrending"""
    detf, det = try_det(arg, options.verbose)
    if det is None: detf, det = try_det(os.path.splitext(arg)[0] + ".det", options.verbose)
    if det is None: detf, det = try_det(arg + ".det", options.verbose)

    fitsimgf, fitsimg = try_img(arg + ".fits", options.verbose)
    if fitsimg is None: fitsimgf, fitsimg = try_img(os.path.splitext(arg)[0] + ".fits", options.verbose)
    if fitsimg is None: fitsimgf, fitsimg = try_img(os.path.splitext(arg)[0], options.verbose)

    # with these, we should have the possible filenames covered, now lets see what we got
    # 1. have fitsimg, no .det: call cat2det, goto 3
    # 2. have fitsimg, have det, det is older than fitsimg: same as 1
    if should_update_det_file(det, fitsimg, detf, fitsimgf, options):
        detf, det = update_det_file(fitsimgf, options)
        logging.info("Back in dophot")

    if det is None: return None
    # print(type(det.meta)) # OrderedDict, so we can:
    with suppress(KeyError, AttributeError): det.meta.pop('comments')
    with suppress(KeyError, AttributeError): det.meta.pop('history')

    # 3. have fitsimg, have .det, note the fitsimg filename, close fitsimg and run
    # 4. have det, no fitsimg: just run, writing results into fits will be disabled
    if fitsimgf is not None: det.meta['filename'] = fitsimgf
    det.meta['detf'] = detf
    # Apply spatial correction if requested
    if options.remove_spatial and 'RESPONSE' in det.meta:
        det = fotfit.flatten_response(det)

    logging.info(f"DetF={detf}, ImgF={fitsimgf}")
    return det

def setup_logging(verbose):
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(level=level, format='%(asctime)s - %(levelname)s - %(message)s')

    # Silence matplotlib's debug spam
    logging.getLogger('matplotlib').setLevel(logging.WARNING)
    logging.getLogger('matplotlib.font_manager').setLevel(logging.WARNING)

def write_results(data, ffit, options, alldet, target, zpntest):
    zero, zerr = ffit.zero_val()

    for img, det in enumerate(alldet):
        zero_idx = min(img, len(zero) - 1)
        zerr_idx = min(img, len(zerr) - 1)

        start = time.time()
        if options.astrometry:
            try:
                astropy.io.fits.setval(os.path.splitext(det.meta['FITSFILE'])[0]+"t.fits", "LIMMAG", 0, value=zero[zero_idx]+det.meta['LIMFLX3'])
                astropy.io.fits.setval(os.path.splitext(det.meta['FITSFILE'])[0]+"t.fits", "MAGZERO", 0, value=zero[zero_idx])
                astropy.io.fits.setval(os.path.splitext(det.meta['FITSFILE'])[0]+"t.fits", "RESPONSE", 0, value=ffit.oneline_for_image(img + 1))
                if 'PHQUAL' in det.meta:
                    with astropy.io.fits.open(os.path.splitext(det.meta['FITSFILE'])[0]+"t.fits", mode='update') as hl:
                        hl[0].header['PHQUAL'] = (det.meta['PHQUAL'], 'Photometric uniformity flag OK/PARTIAL')
                        hl[0].header['PHCMAX'] = (det.meta['PHCMAX'], 'Worst 4x4 cell median residual (mag)')
                        hl[0].header['PHQREAS'] = (det.meta['PHQREAS'], 'Reasons for PHQUAL other than OK')
            except Exception as e:
                logging.warning(f"Writing LIMMAG/MAGZERO/RESPONSE to an astrometrized image failed: {e}")
        logging.info(f"Writing to astrometrized image took {time.time()-start:.3f}s")

        start = time.time()
        # Only update RESPONSE if we're not using spatial correction
        fn = os.path.splitext(det.meta['detf'])[0] + ".ecsv"
        det['MAG_CALIB'] = ffit.model(np.array(ffit.fitvalues),
            (   det['MAG_AUTO'],     # magnitude
                0,                   # airmass (relative to image center = 0)
                det['X_IMAGE']/1024 - det.meta['CTRX']/1024, # X-coord
                det['Y_IMAGE']/1024 - det.meta['CTRY']/1024, # Y-coord
                0, 0, 0, 0, # colors (zeroes, we output instrumental mag)
                img,  # image index
                0, 0, # y and dy (obviously not used in model)
                det['X_IMAGE'], # x for pixel structure
                det['Y_IMAGE'], # y for pixel structure
                det.meta['AIRMASS']) # airmass (absolute)
            )
        det['MAGERR_CALIB'] = np.sqrt(np.power(det['MAGERR_AUTO'],2)+np.power(zerr[zerr_idx],2))

        # our zeropoint is a magnitude that 10000 counts are, motivation:
        # solving nonlinearity introduced poor fix for this value during fit
        det.meta['MAGZERO'] = zero[zero_idx]
        det.meta['DMAGZERO'] = zerr[zerr_idx]
        det.meta['MAGLIMIT'] = det.meta['LIMFLX3']+zero[zero_idx]  # Now using astronomical zeropoint directly
        det.meta['WSSRNDF'] = ffit.wssrndf

        det.meta['RESPONSE'] = ffit.oneline_for_image(img + 1)

        if (zerr[zerr_idx] < 0.2) or (options.reject is None):
            write_ecsv(det, fn)
        else:
            if options.verbose:
                logging.warning("rejected (too large uncertainty in zeropoint)")
            with open("rejected", "a+") as out_file:
                out_file.write(f"{det.meta['FITSFILE']} {ffit.wssrndf:.6f} {zerr[zerr_idx]:.3f}\n")
            sys.exit(0)
        logging.info(f"Saving ECSV output took {time.time()-start:.3f}s")

        if options.flat or options.weight:
            start = time.time()
            ffData = mesh_create_flat_field_data(det, ffit)
            logging.info(f"Generating the flat field took {time.time()-start:.3f}s")
        if options.weight: save_weight_image(det, ffData, options, zpntest)
        if options.flat: save_flat_image(det, ffData, zpntest)

        target_idx = min(img, len(target) - 1) if hasattr(target, '__len__') else img
        write_output_line(det, options, zero[zero_idx], zerr[zerr_idx], ffit, target[target_idx])

def mesh_create_flat_field_data(det, ffit):
    """
    Create the flat field data array.

    :param det: Detection table containing metadata
    :param ffit: Fitting object containing the flat field model
    :return: numpy array of flat field data
    """
    logging.info("Generating the flat-field array")
    shape = (det.meta['IMGAXIS2'], det.meta['IMGAXIS1'])
    y, x = np.meshgrid(np.arange(shape[0]), np.arange(shape[1]), indexing='ij')

    return ffit.mesh_flat(x, y,
                     ctrx=det.meta['CTRX'],
                     ctry=det.meta['CTRY'],
                     img=det.meta['IMGNO'])

def save_weight_image(det, ffData, options, zpntest):
    """
    Generate and save the weight image.

    :param det: Detection table containing metadata
    :param ffData: Flat field data array
    :param options: Command line options
    """
    start = time.time()
    gain, src = CameraParams.from_header(det.meta).resolve('gain', det.meta, 'GAIN', cli=options.gain)
    if src not in ('cli', 'header'):
        gain *= float(det.meta.get('NCOMBINE', 1))   # cameras.ini gain is per readout
    wwData = np.power(10, -0.4 * (22 - ffData))
    wwData = np.power(wwData * gain, 2) / (wwData * gain + 3.1315 * np.power(det.meta['BGSIGMA'] * gain * det.meta['FWHM'] / 2, 2))
    wwHDU = astropy.io.fits.PrimaryHDU(data=wwData)
    weightfile = os.path.splitext(det.meta['filename'])[0] + "w.fits"

    if os.path.isfile(weightfile):
        logging.warning(f"Operation will overwrite an existing image: {weightfile}")
        os.unlink(weightfile)

    with astropy.io.fits.open(weightfile, mode='append') as wwFile:
        wwFile.append(wwHDU)

    if options.astrometry:
        zpntest.write(weightfile)
        astropy.io.fits.setval(os.path.splitext(det.meta['FITSFILE'])[0]+"t.fits", "WGHTFILE", 0, value=weightfile)

    logging.info(f"Weight image saved to {weightfile}")
    logging.info(f"Writing the weight file took {time.time()-start:.3f}s")

def save_flat_image(det, ffData, zpntest):
    """
    Generate and save the flat image.

    :param det: Detection table containing metadata
    :param ffData: Flat field data array
    """
    start = time.time()
    flatData = np.power(10, 0.4 * (ffData - 8.9))
    ffHDU = astropy.io.fits.PrimaryHDU(data=flatData)
    flatfile = os.path.splitext(det.meta['filename'])[0] + "f.fits"

    if os.path.isfile(flatfile):
        logging.warning(f"Operation will overwrite an existing image: {flatfile}")
        os.unlink(flatfile)

    with astropy.io.fits.open(flatfile, mode='append') as ffFile:
        ffFile.append(ffHDU)

    zpntest.write(flatfile)

    logging.info(f"Flat image saved to {flatfile}")
    logging.info(f"Writing the flatfield file took {time.time()-start:.3f}s")

def write_output_line(det, options, zero, zerr, ffit, target):
    tarid = det.meta.get('TARGET', 0)
    obsid = det.meta.get('OBSID', 0)
    if options.makak:
        tarid = det.meta.get('BGSIGMA', 0)
        obsid = det.meta.get('CCD_TEMP', 0)

    chartime = det.meta['JD'] + det.meta['EXPTIME'] / 2.0 / 86400.0
    if options.date == 'char':
        chartime = det.meta.get('CHARTIME', chartime)
    elif options.date == 'bjd':
        chartime = det.meta.get('BJD', chartime)

    if target is not None:
        tarx = target['X_IMAGE']/1024 - det.meta['CTRX']/1024
        tary = target['Y_IMAGE']/1024 - det.meta['CTRY']/1024
        data_target = np.array([[target['MAG_AUTO']], [0], [tarx], [tary], [0], [0], [0], [0], [det.meta['IMGNO']], [0], [0], [0.5], [0.5], [det.meta['AIRMASS']]])
        mo = ffit.model(np.array(ffit.fitvalues), data_target)

        out_line = f"{det.meta['FITSFILE']} {det.meta['JD']:.6f} {chartime:.6f} {det.meta['FILTER']} {det.meta['EXPTIME']:3.0f} {det.meta['AIRMASS']:6.3f} {det.meta['IDNUM']:4d} {zero:7.3f} {zerr:6.3f} {det.meta['LIMFLX3']+zero:7.3f} {ffit.wssrndf:6.3f} {mo[0]:7.3f} {target['MAGERR_AUTO']:6.3f} {tarid} {obsid} ok"
    else:
        out_line = f"{det.meta['FITSFILE']} {det.meta['JD']:.6f} {chartime:.6f} {det.meta['FILTER']} {det.meta['EXPTIME']:3.0f} {det.meta['AIRMASS']:6.3f} {det.meta['IDNUM']:4d} {zero:7.3f} {zerr:6.3f} {det.meta['LIMFLX3']+zero:7.3f} {ffit.wssrndf:6.3f}  99.999  99.999 {tarid} {obsid} not_found"

    print(out_line)

    try:
        with open("dophot.dat", "a") as out_file:
            out_file.write(out_line + "\n")
    except Exception as e:
        print(f"Error writing to dophot.dat: {e}")


# ******** main() **********

def main():
    '''Take over the world.'''
    options = parse_arguments()
    setup_logging(options.verbose)

    logging.info(f"{os.path.basename(sys.argv[0])} running in Python {sys.version_info[0]}.{sys.version_info[1]}.{sys.version_info[2]}")
    logging.info(f"Magnitude limit set to {options.maglim}")

    data = PhotometryData()

    target = []
    metadata = []
    alldet=[]
    imgno=0

    for arg in options.files:

        det = process_input_file(arg, options)
        if det is None:
            logging.warning(f"I do not know what to do with {arg}")
            continue

        catalog_name = 'makak' if options.makak else options.catalog
        det.meta['PHCAT'] = catalog_name  # so that downstream tools (transients) use the same catalog
        determine_filter(det, options, catalog_name)

        # Override schema if specified on command line
        if options.schema:
            if options.schema in options.filter_schemas:
                # Validate that catalog has all required filters for this schema
                from filter_matching import get_catalog_filters
                available_filters = get_catalog_filters(catalog_name)
                required_filters = set(options.filter_schemas[options.schema])
                available_filter_names = set(available_filters.keys())

                missing_filters = required_filters - available_filter_names
                if missing_filters:
                    logging.error(f'Cannot use schema "{options.schema}" - catalog missing filters: {sorted(missing_filters)}')
                    logging.error(f'Available filters in catalog: {sorted(available_filter_names)}')
                    sys.exit(1)

                original_schema = det.meta["PHSCHEMA"]
                original_filter = det.meta["PHFILTER"]
                det.meta["PHSCHEMA"] = options.schema

                # Set reference filter to position [1] of the new schema (for SC/XC compatibility)
                schema_filters = options.filter_schemas[options.schema]
                det.meta["PHFILTER"] = schema_filters[1]

                # Update photometric system based on the new reference filter
                if det.meta["PHFILTER"] in available_filters:
                    det.meta["PHSYSTEM"] = available_filters[det.meta["PHFILTER"]].system

                logging.info(f'Schema overridden from command line: {original_schema} -> {options.schema}')
                logging.info(f'Reference filter updated: {original_filter} -> {det.meta["PHFILTER"]} (position [1] in schema)')
            else:
                available_schemas = ', '.join(options.filter_schemas.keys())
                logging.error(f'Unknown schema "{options.schema}". Available schemas: {available_schemas}')
                sys.exit(1)

        # SC/XC/F<n> terms in -U fix the reference to schema position [1]: set it now so that
        # every message reports the reference filter the fit will actually use
        schema_name = det.meta.get("PHSCHEMA")
        if (schema_name in options.filter_schemas and
                terms_need_schema_reference(user_term_names(options.terms))):
            ref = options.filter_schemas[schema_name][1]
            if det.meta["PHFILTER"] != ref:
                logging.info(f'Reference filter set to {ref} (schema {schema_name} position [1], '
                             f'required by SC/XC/F<n> terms; heuristic choice was {det.meta["PHFILTER"]})')
                det.meta["PHFILTER"] = ref
                from filter_matching import get_catalog_filters
                cf = get_catalog_filters(catalog_name)
                if ref in cf:
                    det.meta["PHSYSTEM"] = cf[ref].system

        logging.info(f'Reference filter is {det.meta["PHFILTER"]}, '
                f'Schema: {det.meta["PHSCHEMA"]}, '
                f'System: {det.meta["PHSYSTEM"]}')

        start = time.time()

        cat, matches, imgwcs, target_match = process_image_with_dynamic_limits(det, options)
        if cat is None:
            logging.warning(f"Failed to process {arg}, skipping")
            continue

        logging.info(f"Catalog processing took {time.time()-start:.3f}s")


        det['ALPHA_J2000'], det['DELTA_J2000'] = imgwcs.all_pix2world( [det['X_IMAGE']], [det['Y_IMAGE']], 1)

        # Drop off-frame junk detections whose pixel coordinates map to NaN sky
        # coordinates through the WCS. Keeping them poisons the output .ecsv and
        # trips up any downstream consumer (e.g. KDTree in pyrt-ecsv-target).
        finite = np.asarray(np.isfinite(det['ALPHA_J2000']) & np.isfinite(det['DELTA_J2000']))
        n_bad = int(np.count_nonzero(~finite))
        if n_bad:
            logging.warning(f"Dropping {n_bad} detection(s) with non-finite sky coordinates (off-frame)")
            det = det[finite]
            # matches is one per-detection entry (from query_radius), aligned to
            # the pre-drop det; keep it aligned or make_pairs_to_fit blows up with
            # a boolean-index length mismatch.
            matches = matches[finite]

        logging.info("Reference filter is %s, Photometric schema: %s, Photometric system: %s"\
            %(det.meta['PHFILTER'],det.meta['PHSCHEMA'],det.meta['PHSYSTEM']))

        # make pairs to be fitted
        det.meta['IMGNO'] = imgno
        n_matched_stars = make_pairs_to_fit(det, cat, matches, imgwcs, options, data, None, target_match)
        det.meta['IDNUM'] = n_matched_stars

        if n_matched_stars == 0:
            logging.warning(f"No matched stars in {det.meta['FITSFILE']}, skipping image")
            continue

        metadata.append(det.meta)
        alldet.append(det)
        target.append(target_match)

        imgno += 1

    data.finalize()

    if imgno == 0:
        logging.error("No images found to work with")
        sys.exit(0)

    if len(data) == 0:
        logging.error("No objects found to work with")
        sys.exit(0)

    logging.info(f"Photometry will be fitted with {len(data)} objects from {imgno} files")
    # tady mame hvezdy ze snimku a hvezdy z katalogu nactene a identifikovane

    start = time.time()
    ffit = perform_photometric_fitting(data, options, metadata)
    logging.info(ffit)
    logging.info(f"Photometric fit took {time.time()-start:.3f}s")

    for img_n, det_n in enumerate(alldet):
        try:
            q, cmax, reason = assess_photometry(data, ffit, det_n.meta, img_n)
        except Exception as e:
            logging.warning(f"Photometry quality assessment failed: {e}")
            continue
        det_n.meta['PHQUAL'] = q
        det_n.meta['PHCMAX'] = cmax
        det_n.meta['PHQREAS'] = reason

    # Update det objects if filter was changed during discovery
    filter_check_mode = getattr(options, 'filter_check', 'none')
    if filter_check_mode in ['d', 'discover']:
        final_filter = metadata[0]['PHFILTER']
        for i, det in enumerate(alldet):
            if det.meta['FILTER'] != final_filter:
                logging.info(f"Updating det object {i}: {det.meta['FILTER']} → {final_filter}")
                det.meta['FILTER'] = final_filter

    if options.reject:
        if ffit.wssrndf > options.reject:
            logging.info("rejected (too large reduced chi2)")
            out_file = open("rejected", "a+")
            out_file.write("%s %.6f -\n"%(metadata[0]['FITSFILE'], ffit.wssrndf))
            out_file.close()
            sys.exit(0)

    if options.save_model is not None:
        ffit.savemodel(options.save_model)

    # """ REFIT ASTROMETRY """
    zpntest = None  # correct behaviour if astrometry is off
    if options.astrometry:
        start = time.time()
        if len(alldet) == 1:
            zpntest = refit_astrometry(det, data, options)
        else:
            zpntest = refit_astrometry_multi(alldet, data, options)
        logging.info(f"Astrometric fit took {time.time()-start:.3f}s")

        if zpntest is not None:
            start = time.time()
            for img_n, det_n in enumerate(alldet):
                fitsfile = det_n.meta.get('FITSFILE', '')
                fitsbase = os.path.splitext(fitsfile)[0]
                newfits = fitsbase + "t.fits"

                # A BAD solution is refused: t.fits and the ECSV keep the input WCS with its
                # own AST* keys (no ASTQUAL at all if the input was never verified by pyrt)
                refused = zpntest.astqual[img_n] == 'BAD' and not options.keep_bad_wcs
                if refused:
                    reason = zpntest.astreason[img_n]
                    logging.warning(f"{fitsfile}: astrometric refit refused, input WCS kept: {reason}")
                    det_n.meta['HISTORY'] = f"{REFUSED_TAG} {reason}"

                # 1. Copy the original FITS to create the astrometrized version
                try:
                    if os.path.isfile(newfits):
                        logging.info(f"Will overwrite {newfits}")
                        os.unlink(newfits)
                    shutil.copy2(fitsfile, newfits)
                    os.chmod(newfits, stat.S_IRUSR | stat.S_IWUSR | stat.S_IRGRP | stat.S_IROTH)
                except OSError as e:
                    logging.warning(f"Cannot create astrometrized FITS (source {fitsfile} missing or not copyable): {e}")
                    newfits = None

                # 2. Write WCS solution and keywords into the copied FITS
                if newfits is not None:
                    try:
                        for key in ['FIELD', 'PIXEL', 'FWHM']:
                            astropy.io.fits.setval(newfits, key, 0, value=det_n.meta[key])
                        if refused:
                            write_refused_wcs(newfits, det_n.meta, reason)
                        else:
                            zpntest.write(newfits, img_idx=img_n)
                    except Exception as e:
                        logging.warning(f"Failed to write WCS headers into {newfits}: {e}")

                # 3. Store WCS solution into det_n.meta for downstream use
                if refused:
                    continue
                try:
                    zpntest.write(det_n.meta, img_idx=img_n)
                except Exception as e:
                    logging.warning(f"Failed to update det_n.meta with WCS solution: {e}")

            # imgwcs for downstream use: use last image
            if zpntest.astqual[-1] != 'BAD' or options.keep_bad_wcs:
                try:
                    imgwcs = astropy.wcs.WCS(zpntest.wcs(img_idx=len(alldet)-1), relax=True)
                except Exception as e:
                    logging.warning(f"Failed to build imgwcs from final WCS solution: {e}")

            logging.info(f"Saving astrometrized FITS took {time.time()-start:.3f}s")

        if options.save_wcs:
            if zpntest is not None:
                for img_n, det_n in enumerate(alldet):
                    if zpntest.astqual[img_n] == 'BAD' and not options.keep_bad_wcs:
                        continue
                    if options.save_wcs is True:
                        base_filename = os.path.splitext(det_n.meta['FITSFILE'])[0]
                        wcs_filename = f"{base_filename}.wcs"
                    else:
                        # With explicit filename and multiple images, append image index
                        if len(alldet) > 1:
                            base, ext = os.path.splitext(options.save_wcs)
                            wcs_filename = f"{base}_{img_n}{ext}"
                        else:
                            wcs_filename = options.save_wcs
                    zpntest.write_wcs(wcs_filename, img_idx=img_n)
    # ASTROMETRY END

    if options.stars:
        start = time.time()
        write_stars_file(data, ffit, imgwcs)
        logging.info(f"Saving the stars file took {time.time()-start:.3f}s")

    if options.plot:
        # matplotlib takes ~0.3 s to import: only when plotting
        from pyrt.utils.plotting import create_residual_plots, plot_astrometric_arrows
        start = time.time()
        base_filename = os.path.splitext(det.meta['detf'])[0]
        create_residual_plots(data, base_filename, ffit, zpntest)
        # create_correction_volume_plots(data, base_filename, ffit)
        # Arrow plot for astrometric residuals on the image
        if zpntest is not None:
            image_scale = max(det.meta['IMGAXIS1'], det.meta['IMGAXIS2']) / 1024.0
            image_shape = (det.meta['IMGAXIS2'], det.meta['IMGAXIS1'])
            try:
                fitsfile = det.meta.get('filename') or det.meta.get('FITSFILE')
                if fitsfile and os.path.isfile(fitsfile):
                    image_data = astropy.io.fits.getdata(fitsfile)
                else:
                    image_data = None
                    logging.info("FITS image not available, using white background for arrow plot")
            except Exception as e:
                image_data = None
                logging.warning(f"Could not load FITS image: {e}, using white background")
            plot_astrometric_arrows(image_data, data, zpntest, base_filename,
                                    scale=image_scale, image_shape=image_shape)
        logging.info(f"Generating plots took {time.time()-start:.3f}s")

    if not options.remove_spatial:
        write_results(data, ffit, options, alldet, target, zpntest)

def _sigterm_handler(signum, frame):
    sys.exit(0)

# this way, the variables local to main() are not globally available, avoiding some programming errors
if __name__ == "__main__":
    signal.signal(signal.SIGTERM, _sigterm_handler)
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(0)
