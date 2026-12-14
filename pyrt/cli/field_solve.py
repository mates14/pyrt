#!/usr/bin/python3
# Field Recognition / Plate Solving Wrapper
#
# This is a wrapper around astrometry.net's solve-field for initial field
# recognition and WCS solution. It provides sufficient precision for subsequent
# high-precision astrometric refinement by dophot's zpnfit.
#
# Smart WCS validation:
# - Automatically called by cat2det before processing
# - Removes old PV distortion coefficients (clash with modern SIP)
# - Only runs solve-field when WCS is actually broken
# - Uses .cat file from phcat for faster, more reliable solving
#
# (C) 2010, Markus Wildi, markus.wildi@one-arcsec.org
# (C) 2011-2012, Petr Kubanek, Institute of Physics <kubanek@fzu.cz>
# (C) 2024, Martin Jelínek, ASÚ AV ČR Ondřejov
#
#  This program is free software; you can redistribute it and/or modify
#  it under the terms of the GNU General Public License as published by
#  the Free Software Foundation; either version 2, or (at your option)
#  any later version.
#
#  This program is distributed in the hope that it will be useful,
#  but WITHOUT ANY WARRANTY; without even the implied warranty of
#  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
#  GNU General Public License for more details.
#
#  You should have received a copy of the GNU General Public License
#  along with this program; if not, write to the Free Software Foundation,
#  Inc., 59 Temple Place - Suite 330, Boston, MA 02111-1307, USA.
#
#  Or visit http://www.gnu.org/licenses/gpl.html.
#

__author__ = 'kubanek@fzu.cz'

import os
import shutil
import string
import subprocess
import sys
import re
import time
import astropy.io.fits as pyfits
import astropy.table
import astropy.io.ascii
import astropy.wcs
import tempfile
import numpy
import math
import argparse

from pyrt.utils import dms
#from kapteyn import wcs

#ast_scales=[4,5,6,8,10,12,14]
ast_scales=[2,3,4] # 1,5,6,8,10,12,14]


def read_wcs_from_file(wcs_file):
    """Read WCS keywords from a .wcs file (astrometry.net output).

    The .wcs file is a FITS file with just a header containing WCS solution.
    We extract all keywords except FITS structure and comment/history junk.

    Args:
        wcs_file: Path to .wcs file containing WCS header

    Returns:
        Dictionary of WCS keywords, or None if file doesn't exist or can't be read
    """
    if not os.path.exists(wcs_file):
        return None

    try:
        with pyfits.open(wcs_file) as hdul:
            header = hdul[0].header

            # Keywords to exclude (FITS structure and junk)
            exclude_keywords = {'SIMPLE', 'BITPIX', 'NAXIS', 'EXTEND', 'DATE',
                               'COMMENT', 'HISTORY', 'IMAGEW', 'IMAGEH',
                               'comments', 'COMMENTS', 'history'}

            # Extract all keywords except excluded ones
            wcs_keywords = {}
            for key in header.keys():
                if key not in exclude_keywords:
                    wcs_keywords[key] = header[key]

            return wcs_keywords

    except Exception as e:
        print(f"Error reading WCS from {wcs_file}: {e}")
        return None


def check_wcs_needs_solving(fits_file, verbose=False):
    """Check if WCS needs to be solved or re-solved.

    Returns True if solving is needed, False if WCS is OK.

    Reasons to solve:
    1. WCS initialization fails
    2. No WCS present at all
    3. Old distortion standard (PV coefficients instead of SIP)
    4. WCS transformations don't converge (divergent solution)
    5. Round-trip transformation accuracy is poor
    """
    try:
        with pyfits.open(fits_file) as hdul:
            header = hdul[0].header

            # Check if basic WCS keywords exist
            has_wcs_keywords = all(k in header for k in ['CTYPE1', 'CTYPE2', 'CRVAL1', 'CRVAL2'])
            if not has_wcs_keywords:
                if verbose:
                    print(f"WCS keywords missing in {fits_file}")
                return True

            # Try to initialize WCS
            try:
                wcs = astropy.wcs.WCS(header)
                # Check if it has celestial axes
                if not wcs.has_celestial:
                    if verbose:
                        print(f"WCS exists but has no celestial axes in {fits_file}")
                    return True
            except Exception as e:
                if verbose:
                    print(f"WCS initialization failed for {fits_file}: {e}")
                return True

            # Test if WCS actually works - test grid across ENTIRE image including edges
            # A proper WCS should work at [0,0] and [NAXIS1,NAXIS2], not just with margin
            # IMPORTANT: Test both origin=0 and origin=1 since cat2det uses origin=0
            try:
                naxis1 = header.get('NAXIS1', 2048)
                naxis2 = header.get('NAXIS2', 2048)

                # Create a grid of test points covering the ENTIRE image including edges
                # 11x11 grid = 121 points should catch divergence anywhere
                gridsize=11
                test_x = []
                test_y = []
                for i in range(gridsize):
                    for j in range(gridsize):
                        x = i * naxis1 / (gridsize-1)  # From 0 to NAXIS1
                        y = j * naxis2 / (gridsize-1)  # From 0 to NAXIS2
                        test_x.append(x)
                        test_y.append(y)

                test_x = numpy.array(test_x)
                test_y = numpy.array(test_y)

                # Test with BOTH origin=1 (FITS convention) and origin=0 (numpy convention)
                # cat2det uses origin=0, so we must test that too
                for origin in [1, 0]:
                    # Test pix2world on all points at once
                    try:
                        ra, dec = wcs.all_pix2world(test_x, test_y, origin)
                    except Exception as e:
                        if verbose:
                            print(f"WCS pix2world (origin={origin}) failed: {e}")
                        return True

                    # Check if results are valid (RA/Dec in sensible ranges)
                    if not (numpy.all((ra >= 0) & (ra <= 360)) and numpy.all((dec >= -90) & (dec <= 90))):
                        if verbose:
                            print(f"WCS (origin={origin}) gives invalid coordinates")
                        return True

                    # Test world2pix round-trip - this catches divergent solutions
                    try:
                        x_back, y_back = wcs.all_world2pix(ra, dec, origin)
                    except astropy.wcs.wcs.NoConvergence as e:
                        if verbose:
                            print(f"WCS world2pix (origin={origin}) failed to converge (divergent solution)")
                            if e.divergent is not None:
                                print(f"  {len(e.divergent)} point(s) diverged out of {len(test_x)}")
                        return True
                    except Exception as e:
                        if verbose:
                            print(f"WCS world2pix (origin={origin}) failed: {e}")
                        return True

                    # Check round-trip accuracy for all points
                    errors = numpy.sqrt((x_back - test_x)**2 + (y_back - test_y)**2)
                    max_error = numpy.max(errors)
                    bad_points = numpy.sum(errors > 1.0)

                    if bad_points > 0:
                        if verbose:
                            print(f"WCS (origin={origin}) round-trip errors too large at {bad_points}/{len(test_x)} points")
                            print(f"  Max error: {max_error:.2f} pixels")
                        return True

                if verbose:
                    max_error_both = max(errors)  # Last origin's errors
                    print(f"WCS validation passed (max round-trip error: {max_error_both:.3f} pixels)")

            except Exception as e:
                if verbose:
                    print(f"WCS transformation test failed: {e}")
                return True

            # WCS is OK
            return False

    except Exception as e:
        if verbose:
            print(f"Error checking WCS in {fits_file}: {e}")
        return True  # If we can't check, better to try solving


def remove_pv_coefficients(fits_file, verbose=False):
    """Remove old PV distortion coefficients from FITS header.

    PV coefficients clash with modern SIP distortion. Remove them and let
    astrometry.net validate or re-solve with clean WCS.

    Returns:
        True if PV coefficients were found and removed, False otherwise
    """
    try:
        with pyfits.open(fits_file, mode='update') as hdul:
            header = hdul[0].header

            # Find all PV keywords
            pv_keywords = [k for k in header.keys() if k.startswith('PV')]

            if pv_keywords:
                if verbose:
                    print(f"Removing {len(pv_keywords)} old PV distortion coefficients from {fits_file}")

                # Remove them
                for kw in pv_keywords:
                    del header[kw]

                hdul.flush()
                return True

        return False

    except Exception as e:
        if verbose:
            print(f"Error removing PV coefficients from {fits_file}: {e}")
        return False


def is_fits_file(path):
    """True if path looks like a FITS file (starts with the SIMPLE card)"""
    try:
        with open(path, 'rb') as f:
            return f.read(6) == b'SIMPLE'
    except OSError:
        return False


# Header keywords describing a WCS solution, removed before inserting a new one
WCS_KEY_RE = re.compile(r'^(WCSAXES|CTYPE\d|CUNIT\d|CRPIX\d|CRVAL\d|CDELT\d|CROTA\d|'
                        r'CD\d_\d|PC\d_\d|PV\d_\d+|LONPOLE|LATPOLE|RADESYS|EQUINOX|'
                        r'A_ORDER|B_ORDER|AP_ORDER|BP_ORDER|A_\d+_\d+|B_\d+_\d+|'
                        r'AP_\d+_\d+|BP_\d+_\d+|A_DMAX|B_DMAX)$')


def anchor_camera_model(fits_file, corr_file, verbose=True, model=None):
    """Replace the astrometry.net TAN in fits_file by the camera model of
    cameras.ini (CRPIX, PV2_n fixed) with CRVAL/CD fitted to the stars
    astrometry.net matched (corr_file).  Returns True when the header was
    rewritten; without a camera model or with too few pairs the TAN stays.
    model (a --camera-model spec) replaces the cameras.ini model."""
    from pyrt.utils.camera_config import CameraParams, parse_camera_model
    from pyrt.core.refit_astrometry import camera_wcs_from_pairs
    try:
        corr = astropy.table.Table.read(corr_file)
    except Exception as e:
        print(f"Camera model not anchored: cannot read {corr_file}: {e}")
        return False
    with pyfits.open(fits_file, mode='update') as hdul:
        header = hdul[0].header
        cam = CameraParams.from_header(header)
        if model:
            cam.inject(parse_camera_model(model), "--camera-model")
        res = camera_wcs_from_pairs(cam, header, corr['field_x'], corr['field_y'],
                                    corr['index_ra'], corr['index_dec'])
        if res is None:
            print(f"Camera model not anchored ({cam.label}: no ZPN model with CRPIX "
                  f"or fewer than 6 of {len(corr)} pairs), astrometry.net TAN kept")
            return False
        keys, rms, n = res
        for key in [k for k in header if WCS_KEY_RE.match(k) and k not in ('RADESYS', 'EQUINOX')]:
            del header[key]
        for key, value in keys.items():
            header[key] = value
        header['CAMCONF'] = (cam.label, 'camera model anchored by pyrt-field-solve')
        hdul.flush()
    if verbose:
        print(f"Camera model {cam.label} anchored to {n}/{len(corr)} astrometry.net stars: "
              f"rms {rms:.2f} px, CRPIX=({keys['CRPIX1']:.1f}, {keys['CRPIX2']:.1f})")
    return True


def read_hints(header, scale=None, verbose=False):
    """Get (ra, dec, scale) hints from a FITS header or ecsv meta dictionary"""
    ra_hint = None
    dec_hint = None
    # RA hint: try OBJRA first (telescope commanded position), then RASC
    for key in ('OBJRA', 'RASC', 'RA', 'TELRA'):
        if key in header:
            ra_hint = float(header[key])
            break
    for key in ('OBJDEC', 'DECL', 'DEC', 'TELDEC'):
        if key in header:
            dec_hint = float(header[key])
            break
    # Scale from header if not provided on command line
    if scale is None:
        if 'CD1_1' in header:
            cd11 = header['CD1_1']
            cd12 = header.get('CD1_2', 0.0)
            scale = math.sqrt(cd11**2 + cd12**2) * 3600.0
            if verbose:
                print(f"Scale from CD matrix: {scale:.4f} arcsec/pixel")
        elif 'CDELT1' in header:
            scale = abs(header['CDELT1']) * 3600.0
            if verbose:
                print(f"Scale from CDELT1: {scale:.4f} arcsec/pixel")
    return ra_hint, dec_hint, scale


def update_catalog_wcs(cat_file, wcs_dict, verbose=False):
    """Replace the WCS keywords in an ecsv catalog's metadata"""
    cat = astropy.table.Table.read(cat_file, format='ascii.ecsv')
    for key in [k for k in cat.meta if WCS_KEY_RE.match(k)]:
        del cat.meta[key]
    for key, value in wcs_dict.items():
        cat.meta[key] = value
    tmp = cat_file + '.tmp'
    cat.write(tmp, format='ascii.ecsv', overwrite=True)
    os.replace(tmp, cat_file)
    if verbose:
        print(f"Updated WCS in {cat_file}")


def create_xyls_from_cat(cat_file, fits_file, output_xyls, verbose=False):
    """Convert a .cat file to .xyls format for astrometry.net

    The .xyls format is a FITS file with:
    - Primary HDU with AN_FILE='XYLS' marker
    - Binary table extension with X, Y coordinates and optionally FLUX

    Args:
        cat_file: Input .cat file from phcat (or any ecsv with X_IMAGE/Y_IMAGE)
        fits_file: FITS image file (to get dimensions), or None to take
                   them from the catalog metadata
        output_xyls: Output .xyls filename
        verbose: Print debugging info

    Returns:
        (success: bool, width: int, height: int) tuple
    """
    try:
        # Read the catalog
        cat = astropy.io.ascii.read(cat_file, format='ecsv')

        # Check required columns
        if 'X_IMAGE' not in cat.colnames or 'Y_IMAGE' not in cat.colnames:
            if verbose:
                print(f"Warning: {cat_file} missing X_IMAGE/Y_IMAGE columns")
            return (False, 0, 0)

        # Get image dimensions
        if fits_file is not None:
            with pyfits.open(fits_file) as hdul:
                header = hdul[0].header
                imagew = header.get('NAXIS1', 0)
                imageh = header.get('NAXIS2', 0)
        else:
            imagew = imageh = 0
            for kw, kh in (('IMAGEW', 'IMAGEH'), ('NAXIS1', 'NAXIS2'), ('IMGAXIS1', 'IMGAXIS2')):
                if kw in cat.meta and kh in cat.meta:
                    imagew = int(cat.meta[kw])
                    imageh = int(cat.meta[kh])
                    break
            if imagew <= 0 or imageh <= 0:
                if verbose:
                    print(f"Warning: {cat_file} has no image dimensions in metadata")
                return (False, 0, 0)

        # Create minimal primary HDU with AN_FILE marker
        primary = pyfits.PrimaryHDU()
        primary.header['AN_FILE'] = ('XYLS', 'Astrometry.net file type')

        # Create binary table with X, Y, and optionally FLUX
        # Use numpy arrays with explicit dtype for double precision float (format='1D')
        x_col = pyfits.Column(name='X', format='1D',
                              array=cat['X_IMAGE'].astype(numpy.float64))
        y_col = pyfits.Column(name='Y', format='1D',
                              array=cat['Y_IMAGE'].astype(numpy.float64))

        cols = [x_col, y_col]

        # Add FLUX if available (helps solve-field prioritize bright stars)
        flux = None
        for name in ('FLUX_AUTO', 'FLUX'):
            if name in cat.colnames:
                flux = numpy.asarray(cat[name], dtype=numpy.float64)
                break
        else:
            for name in ('MAG_AUTO', 'MAG_SEX'):
                if name in cat.colnames:
                    flux = 10**(-0.4 * numpy.asarray(cat[name], dtype=numpy.float64))
                    break
        if flux is not None:
            flux = numpy.where(numpy.isfinite(flux), flux, 0.0)
            cols.append(pyfits.Column(name='FLUX', format='1D', array=flux))

        # Create the binary table HDU
        tbhdu = pyfits.BinTableHDU.from_columns(cols)

        # Create HDU list and write
        hdul = pyfits.HDUList([primary, tbhdu])
        hdul.writeto(output_xyls, overwrite=True)

        if verbose:
            print(f"Created {output_xyls} with {len(cat)} sources")

        return (True, imagew, imageh)

    except Exception as e:
        if verbose:
            print(f"Error creating .xyls file: {e}")
        return (False, 0, 0)


def solve_wcs_return_header(fits_file, cat_file=None, scale=None, time_limit=15, verbose=False):
    """Solve WCS and return header keywords without modifying original file.

    This is the new approach: instead of modifying the FITS file, we solve the WCS
    and return the header keywords so they can be inserted into the .det file.

    Args:
        fits_file: FITS file to solve
        cat_file: .cat file from phcat to use for solving (recommended)
        scale: Optional pixel scale hint in arcsec/pixel
        time_limit: Time limit for solve-field in seconds
        verbose: Print debugging info

    Returns:
        Dictionary of WCS keywords if solving succeeds, None if it fails
    """
    if verbose:
        print(f"Solving WCS for {fits_file}...")

    # Auto-detect .cat file if not provided
    if cat_file is None:
        base = os.path.splitext(fits_file)[0]
        potential_cat = base + ".cat"
        if os.path.exists(potential_cat):
            cat_file = potential_cat
            if verbose:
                print(f"Found catalog file: {cat_file}")

    # Extract scale and RA/DEC hints from header if not provided
    ra_hint = None
    dec_hint = None
    if scale is None:
        try:
            with pyfits.open(fits_file) as hdul:
                header = hdul[0].header
                if 'CD1_1' in header:
                    cd11 = header['CD1_1']
                    cd12 = header.get('CD1_2', 0.0)
                    scale = math.sqrt(cd11**2 + cd12**2) * 3600.0
                    if verbose:
                        print(f"Using scale from CD matrix: {scale:.3f} arcsec/pixel")
                elif 'CDELT1' in header:
                    scale = abs(header['CDELT1']) * 3600.0
                    if verbose:
                        print(f"Using scale from header: {scale:.3f} arcsec/pixel")
                for key in ('OBJRA', 'RASC', 'RA', 'TELRA'):
                    if key in header:
                        ra_hint = float(header[key])
                        break
                for key in ('OBJDEC', 'DECL', 'DEC', 'TELDEC'):
                    if key in header:
                        dec_hint = float(header[key])
                        break
        except Exception as e:
            if verbose:
                print(f"Could not extract hints from header: {e}")

    # Run the solver with return_wcs=True
    solver = AstrometryScript(time=time_limit)

    # Pass 1: fast solve with RA/DEC hints
    if ra_hint is not None and dec_hint is not None:
        if verbose:
            print(f"Pass 1: trying with RA/DEC hints (RA={ra_hint:.4f} Dec={dec_hint:.4f})...")
        result = solver.run(fits_file, scale=scale, ra=ra_hint, dec=dec_hint,
                            zoom=2, replace=False, cat_file=cat_file, return_wcs=True)
        if result is not None:
            ra, dec, wcs_dict = result
            if verbose:
                print(f"Field solved with hints! RA={ra:.6f} Dec={dec:.6f}")
            return wcs_dict
        if verbose:
            print("Pass 1 failed, trying without RA/DEC hints...")

    # Pass 2: no RA/DEC hints, try multiple zoom levels
    for zoom in ast_scales:
        if verbose:
            print(f"Trying solve-field with zoom={zoom}...")
        result = solver.run(fits_file, scale=scale, zoom=zoom, replace=False,
                           cat_file=cat_file, return_wcs=True)
        if result is not None:
            ra, dec, wcs_dict = result
            if verbose:
                print(f"Field solved successfully! RA={ra:.6f} Dec={dec:.6f}")
            return wcs_dict

    # Solving failed
    if verbose:
        print(f"Failed to solve field for {fits_file}")
    return None


def validate_and_fix_wcs(fits_file, cat_file=None, scale=None, time_limit=15, verbose=False):
    """Validate WCS and fix it if needed.

    This function handles WCS validation and fixing with smart heuristics:
    1. Removes old PV distortion coefficients (clash with modern SIP)
    2. Checks if WCS is valid (can initialize, has celestial axes)
    3. Only runs solve-field if WCS is actually broken
    4. Uses provided .cat file for faster solving

    Args:
        fits_file: FITS file to check/fix
        cat_file: .cat file from phcat to use for solving (recommended)
        scale: Optional pixel scale hint in arcsec/pixel
        time_limit: Time limit for solve-field in seconds
        verbose: Print debugging info

    Returns:
        True if WCS is now valid, False if fixing failed
    """
    # First, check for and remove old PV coefficients (they clash with modern SIP)
    pv_removed = remove_pv_coefficients(fits_file, verbose=verbose)

    if pv_removed and verbose:
        print("Old PV coefficients removed, re-checking WCS...")

    # Check if solving is needed
    needs_solving = check_wcs_needs_solving(fits_file, verbose=verbose)

    if not needs_solving:
        if verbose:
            print(f"WCS in {fits_file} is OK, no solving needed")
        return True

    # WCS needs fixing - run solve-field
    if verbose:
        print(f"WCS in {fits_file} needs solving...")

    # Auto-detect .cat file if not provided
    if cat_file is None:
        base = os.path.splitext(fits_file)[0]
        potential_cat = base + ".cat"
        if os.path.exists(potential_cat):
            cat_file = potential_cat
            if verbose:
                print(f"Found catalog file: {cat_file}")

    # Extract scale and RA/DEC hints from header if not provided
    ra_hint = None
    dec_hint = None
    if scale is None:
        try:
            with pyfits.open(fits_file) as hdul:
                header = hdul[0].header
                if 'CD1_1' in header:
                    cd11 = header['CD1_1']
                    cd12 = header.get('CD1_2', 0.0)
                    scale = math.sqrt(cd11**2 + cd12**2) * 3600.0
                    if verbose:
                        print(f"Using scale from CD matrix: {scale:.3f} arcsec/pixel")
                elif 'CDELT1' in header:
                    scale = abs(header['CDELT1']) * 3600.0
                    if verbose:
                        print(f"Using scale from header: {scale:.3f} arcsec/pixel")
                for key in ('OBJRA', 'RASC', 'RA', 'TELRA'):
                    if key in header:
                        ra_hint = float(header[key])
                        break
                for key in ('OBJDEC', 'DECL', 'DEC', 'TELDEC'):
                    if key in header:
                        dec_hint = float(header[key])
                        break
        except Exception as e:
            if verbose:
                print(f"Could not extract hints from header: {e}")

    # Run the solver
    solver = AstrometryScript(time=time_limit)

    # Pass 1: fast solve with RA/DEC hints
    if ra_hint is not None and dec_hint is not None:
        if verbose:
            print(f"Pass 1: trying with RA/DEC hints (RA={ra_hint:.4f} Dec={dec_hint:.4f})...")
        result = solver.run(fits_file, scale=scale, ra=ra_hint, dec=dec_hint,
                            zoom=2, replace=True, cat_file=cat_file)
        if result is not None:
            if verbose:
                print(f"Field solved with hints! RA={result[0]:.6f} Dec={result[1]:.6f}")
            return True
        if verbose:
            print("Pass 1 failed, trying without RA/DEC hints...")

    # Pass 2: no RA/DEC hints, try multiple zoom levels
    for zoom in ast_scales:
        if verbose:
            print(f"Trying solve-field with zoom={zoom}...")
        result = solver.run(fits_file, scale=scale, zoom=zoom, replace=True, cat_file=cat_file)
        if result is not None:
            if verbose:
                print(f"Field solved successfully! RA={result[0]:.6f} Dec={result[1]:.6f}")
            return True

    # Solving failed
    if verbose:
        print(f"Failed to solve field for {fits_file}")
    return False


class WCSAxisProjection:
    def __init__(self,fkey):
        self.wcs_axis = None
        self.projection_type = None
        self.sip = False

        for x in fkey.split('-'):
            if x == 'RA' or x == 'DEC':
                self.wcs_axis = x
            elif x == 'TAN':
                self.projection_type = x
            elif x == 'SIP':
                self.sip = True
        if self.wcs_axis is None or self.projection_type is None:
            raise Exception('uknown projection type {0}'.format(fkey))

def xy2wcs(x, y, fitsh):
    """Transform XY pixel coordinates to WCS coordinates"""

    proj = wcs.Projection(fitsh)
    (ra, dec) = proj.toworld((x, y))
    return [ra, dec]

#    wcs1 = WCSAxisProjection(fitsh['CTYPE1'])
#    wcs2 = WCSAxisProjection(fitsh['CTYPE2'])
#    # retrieve CD matrix
#    cd = numpy.array([[fitsh['CD1_1'],fitsh['CD1_2']],[fitsh['CD2_1'],fitsh['CD2_2']]])
#    # subtract reference pixel
#    xy = numpy.array([x,y]) - numpy.array([fitsh['CRPIX1'],fitsh['CRPIX2']])
#    xy = numpy.dot(cd,xy)
#
#    if wcs1.wcs_axis == 'RA' and wcs2.wcs_axis == 'DEC':
#        dec = xy[1] + fitsh['CRVAL2']
#        if wcs1.projection_type == 'TAN':
#            if abs(dec) != 90:
#                xy[0] /= math.cos(math.radians(dec))
#        return [xy[0] + fitsh['CRVAL1'],dec]
#
#    if wcs1.wcs_axis == 'DEC' and wcs2.wcs_axis == 'RA':
#        dec = xy[0] + fitsh['CRVAL1']
#        if wcs2.projection_type == 'TAN':
#            if abs(dec) != 90:
#                xy[1] /= math.cos(math.radians(dec))
#        return [xy[1] + fitsh['CRVAL2'],dec]
#    raise Exception('unsuported axis combination {0} {1}'.format(wcs1.wcs_axis,wcs2.wcs_axis))

class AstrometryScript:
    def __init__(self, odir=None, scale_relative_error=0.25, astrometry_bin=None, zoom=1.0, poly=2, time=30):
        """initialize the registration pipeline"""
        self.scale_relative_error = scale_relative_error
        if astrometry_bin is None:
            # solve-field from PATH, else the usual install locations (FRAM has
            # astrometry.net in /usr/local/astrometry, outside any default PATH)
            found = shutil.which('solve-field')
            if found:
                astrometry_bin = os.path.dirname(found)
            else:
                astrometry_bin = next((d for d in ('/usr/local/astrometry/bin', '/usr/local/bin', '/usr/bin')
                                       if os.access(os.path.join(d, 'solve-field'), os.X_OK)), '/usr/bin')
        self.astrometry_bin = astrometry_bin
        self.zoom = zoom
        self.poly = poly
        self.time = time
        self.odir = odir

    def run(self, fits_file, scale=None, ra=None, dec=None, replace=False, naxis1=None, naxis2=None, zoom=None, cat_file=None, return_wcs=False, camera_model=False):
        """Run the field recognition pipeline

        Args:
            fits_file: FITS image file to solve, or an ecsv catalog
                       (X_IMAGE/Y_IMAGE + image size in meta) to solve
                       without the image; its meta WCS gets replaced
            scale: Pixel scale in arcsec/pixel
            ra: Initial RA guess in degrees (optional, greatly speeds up solving)
            dec: Initial Dec guess in degrees (optional, greatly speeds up solving)
            replace: If True, replace original file with solved version (ignored if return_wcs=True)
            naxis1, naxis2: Image dimensions (optional)
            zoom: Downsample factor for solve-field
            cat_file: Optional .cat file from pyrt-phcat to use for star positions
                     instead of letting solve-field detect stars
            return_wcs: If True, return (ra, dec, wcs_dict) instead of modifying original file

        Returns:
            If return_wcs=False: [ra, dec] or None
            If return_wcs=True: (ra, dec, wcs_dict) or None
        """

        # Use context manager for temporary directory
        with tempfile.TemporaryDirectory(suffix='', prefix='field-solve.') as odir:

            # Catalog-only mode: the input itself is the source list
            catalog_only = not is_fits_file(fits_file)
            if catalog_only:
                cat_file = fits_file
                infpath = None
            else:
                infpath = os.path.join(odir, 'input.fits')
                shutil.copy(fits_file, infpath)

            # Handle catalog file if provided
            xyls_file = None
            img_width = None
            img_height = None
            if cat_file and os.path.exists(cat_file):
                xyls_file = os.path.join(odir, 'input.xyls')
                success, img_width, img_height = create_xyls_from_cat(
                    cat_file, None if catalog_only else fits_file, xyls_file, verbose=True)
                if not success and catalog_only:
                    print(f"Error: Could not create .xyls from {cat_file}")
                    return None
                if not success:
                    xyls_file = None
                    img_width = None
                    img_height = None
                    print(f"Warning: Could not create .xyls from {cat_file}, solve-field will detect stars")

            solve_field=[self.astrometry_bin + '/solve-field', '-D', odir,'--no-plots']

            if zoom is None:
                zoom = self.zoom

            if scale is not None:
                scale_low=scale*(1-self.scale_relative_error)
                scale_high=scale*(1+self.scale_relative_error)
                solve_field.append('-u')
                solve_field.append('app')
                solve_field.append('-L')
                solve_field.append(str(scale_low))
                solve_field.append('-H')
                solve_field.append(str(scale_high))

            if ra is not None and dec is not None:
                solve_field.append('--ra')
                solve_field.append(str(ra))
                solve_field.append('--dec')
                solve_field.append(str(dec))
                solve_field.append('--radius')
                solve_field.append('5')

            solve_field.append('-T')
            solve_field.append('-l%d'%self.time)
            solve_field.append('-z%d'%zoom)
            solve_field.append('-y')
            solve_field.append('--uniformize')
            solve_field.append('10')
            # Without --no-verify, solve-field first verifies the WCS already in the
            # header and, if it passes, returns it unchanged as "the solution" - the
            # rough telescope WCS (SBT: ~7 px off, reference pixel at the chip edge)
            # survived field-solve that way.  --crpix-center puts the reference
            # pixel at the chip centre instead of wherever the matched quad was.
            solve_field.append('--no-verify')
            solve_field.append('--crpix-center')

            # Pass the FITS image if we have one
            if infpath is not None:
                solve_field.append(infpath)

            # If we have a .xyls file from the catalog, also pass it
            # solve-field will use it for source positions instead of running source extraction
            if xyls_file:
                solve_field.append('--width')
                solve_field.append(str(img_width))
                solve_field.append('--height')
                solve_field.append(str(img_height))
                # Sort by FLUX (brightest first - descending order is default)
                with pyfits.open(xyls_file) as xy:
                    has_flux = 'FLUX' in xy[1].columns.names
                if has_flux:
                    solve_field.append('--sort-column')
                    solve_field.append('FLUX')
                solve_field.append(xyls_file)

            proc = subprocess.Popen(solve_field, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

            radecline=re.compile(r'Field center: \(RA H:M:S, Dec D:M:S\) = \(([^,]*),(.*)\).')

            ret = None

            while True:
                a=proc.stdout.readline().decode("utf-8")
                if a == '':
                    break
            #    print(a)
                match=radecline.match(a)
                if match:
                    ret=[dms.parseDMS(match.group(1)), dms.parseDMS(match.group(2))]

            # Handle the solved files based on return_wcs flag
            if ret is not None:
                new_file = os.path.join(odir, 'input.new')
                wcs_file = os.path.join(odir, 'input.wcs')

                if return_wcs or catalog_only:
                    # Extract WCS from .wcs file and return it (don't modify original)
                    if os.path.exists(wcs_file):
                        wcs_dict = read_wcs_from_file(wcs_file)
                        if wcs_dict is not None:
                            if return_wcs:
                                return (ret[0], ret[1], wcs_dict)
                            if replace:
                                update_catalog_wcs(fits_file, wcs_dict, verbose=True)
                            return ret
                        else:
                            print(f"Warning: Could not read WCS from {wcs_file}")
                            return None
                    else:
                        print(f"Warning: solve-field succeeded but no .wcs file found")
                        return None
                else:
                    # Original behavior: overwrite the original file
                    if os.path.exists(new_file):
                        try:
                            shutil.move(new_file, fits_file)
                        except (OSError, PermissionError) as e:
                            print(f"Error: Could not update {fits_file}: {e}")
                            print("Solve succeeded but the original file was not updated.")
                            return None
                        if camera_model:
                            anchor_camera_model(fits_file, os.path.join(odir, 'input.corr'),
                                                model=camera_model if isinstance(camera_model, str) else None)

            # Temporary directory cleanup happens automatically via context manager

        return ret

def main():
    """Main entry point for field-solve command"""
    parser = argparse.ArgumentParser(
        description='Field recognition / plate solving wrapper for astrometry.net',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
This tool wraps astrometry.net's solve-field for initial field recognition.
It provides sufficient WCS precision for subsequent high-precision refinement
by dophot's zpnfit.

The tool runs in a temporary directory to avoid cluttering the working directory
with solve-field's intermediate files.

Examples:
  # Basic usage (solve-field detects stars):
  %(prog)s image.fits

  # Use existing catalog from pyrt-phcat (recommended):
  %(prog)s image.fits --cat image.cat

  # Specify pixel scale hint:
  %(prog)s image.fits --scale 1.2

  # With both catalog and scale:
  %(prog)s image.fits --cat image.cat --scale 1.2

  # Catalog only, no image (WCS is written into the ecsv metadata):
  %(prog)s image.ecsv
        """)

    parser.add_argument('fits_file', help='FITS image file to solve, or an ecsv catalog '
                        '(e.g. .cat or dophot .ecsv) to solve without the image')
    parser.add_argument('--cat', dest='cat_file', metavar='FILE',
                        help='Use catalog from pyrt-phcat instead of letting solve-field detect stars')
    parser.add_argument('--scale', type=float, metavar='ARCSEC',
                        help='Pixel scale hint in arcsec/pixel (helps solve-field)')
    parser.add_argument('--hints-only', action='store_true',
                        help='With RA/DEC from the header, no blind solve when that fails: a frame that '
                             'knows where it points and does not solve there is empty (clouds, a closed '
                             'dome), and the blind passes only cost minutes (real-time trigger frames)')
    parser.add_argument('--time', type=int, default=15, metavar='SEC',
                        help='Time limit for solve-field in seconds (default: 15)')
    parser.add_argument('-K', '--zpn-from-camera', action='store_true',
                        help='Write the camera model of cameras.ini (CRPIX, PV2_n) with CRVAL/CD '
                             'fitted to the stars astrometry.net matched, instead of its TAN '
                             '(start for pyrt-dophot -K); cameras without a model keep the TAN')

    parser.add_argument('--camera-model', metavar='MODEL',
                        help="Camera model for -K given here instead of cameras.ini (implies -K): KEY=VALUE pairs "
                             "like 'PV2_3=18.2,CRPIX1=779,CRPIX2=621' (keys proj, PV2_n, CRPIX1/2, always_fit; "
                             "CRPIX in full-frame pixels), or a solved frame (FITS, .wcs, .ecsv) to take them from")

    args = parser.parse_args()
    if args.camera_model:
        from pyrt.utils.camera_config import parse_camera_model
        try:
            parse_camera_model(args.camera_model)
        except (ValueError, OSError) as e:
            parser.error(f"--camera-model: {e}")
        args.zpn_from_camera = args.camera_model    # a string: -K with this model

    # Check if FITS file exists
    if not os.path.exists(args.fits_file):
        print(f"Error: FITS file '{args.fits_file}' not found")
        sys.exit(1)

    # Check if catalog file exists (if specified)
    if args.cat_file and not os.path.exists(args.cat_file):
        print(f"Warning: Catalog file '{args.cat_file}' not found, solve-field will detect stars")
        args.cat_file = None

    # Read hints from FITS header (or catalog metadata)
    ra_hint = None
    dec_hint = None
    scale = args.scale
    try:
        if is_fits_file(args.fits_file):
            with pyfits.open(args.fits_file, 'readonly') as ff:
                hdr = ff[0].header
        else:
            hdr = astropy.table.Table.read(args.fits_file, format='ascii.ecsv').meta
        ra_hint, dec_hint, scale = read_hints(hdr, scale, verbose=True)
    except Exception as e:
        print(f"Warning: Could not read hints from {args.fits_file}: {e}")

    if ra_hint is not None and dec_hint is not None:
        print(f"Hints from header: RA={ra_hint:.4f} Dec={dec_hint:.4f}")

    a = AstrometryScript(time=args.time)

    # Pass 1: fast solve with RA/DEC hints + scale (if hints available)
    ret = None
    if ra_hint is not None and dec_hint is not None:
        print("Pass 1: trying with RA/DEC hints...")
        ret = a.run(args.fits_file, scale=scale, ra=ra_hint, dec=dec_hint,
                    zoom=2, replace=True, cat_file=args.cat_file,
                    camera_model=args.zpn_from_camera)
        if ret is not None:
            print(f"Field solved with hints: RA={ret[0]:.6f} Dec={ret[1]:.6f}")

    if ret is None and ra_hint is not None and dec_hint is not None and args.hints_only:
        print("Field solving failed at the header position (--hints-only: no blind solve)")
        sys.exit(1)

    # Pass 2: no RA/DEC hints, but still use scale; try multiple zoom levels
    if ret is None:
        if ra_hint is not None:
            print("Pass 2: hints failed or unavailable, trying without RA/DEC hints...")
        for zoom in ast_scales:
            ret = a.run(args.fits_file, scale=scale, zoom=zoom, replace=True, cat_file=args.cat_file,
                        camera_model=args.zpn_from_camera)
            if ret is not None:
                print(f"Field solved at zoom level {zoom}: RA={ret[0]:.6f} Dec={ret[1]:.6f}")
                break

    if ret is None:
        print("Field solving failed")
        sys.exit(1)

    sys.exit(0)


if __name__ == '__main__':
    main()
