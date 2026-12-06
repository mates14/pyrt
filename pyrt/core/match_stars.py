import os
import sys
import time
import logging
import argparse
from contextlib import suppress
import subprocess

import numpy as np

import astropy.wcs

import concurrent.futures
from copy import deepcopy

# This is to silence a particular annoying warning (MJD not present in a fits file)
import warnings
from astropy.wcs import FITSFixedWarning
warnings.simplefilter('ignore', category=FITSFixedWarning)

from scipy.spatial import cKDTree

from pyrt.core import zpnfit
from pyrt.core import fotfit
#from catalogs import get_atlas, get_catalog
from pyrt.catalog.catalog import Catalog, CatalogFilter
from pyrt.utils.astrometry import apply_parallax_correction, apply_proper_motion
from pyrt.cli.cat2det import remove_junk
from pyrt.core.refit_astrometry import refit_astrometry
from pyrt.utils.file_utils import try_det, try_img, write_region_file
from pyrt.utils.dophot_config import parse_arguments
#from config import load_config
from pyrt.core.data_handling import PhotometryData, make_pairs_to_fit, compute_initial_zeropoints

def _query_radius(points, queries, r):
    """For each query point the indices of points within r, closest first,
    and their distances: object arrays of int and float arrays, as
    sklearn's KDTree.query_radius gave them (sorted here by distance)."""
    lists = cKDTree(points).query_ball_point(queries, r)
    ind = np.empty(len(queries), dtype=object)
    dist = np.empty(len(queries), dtype=object)
    for i, found in enumerate(lists):
        found = np.asarray(found, dtype=np.intp)
        d = np.hypot(*(points[found] - queries[i]).T) if len(found) else np.empty(0)
        order = np.argsort(d)
        ind[i], dist[i] = found[order], d[order]
    return ind, dist

def match_stars(det, cat, imgwcs, idlimit=2.0):
    """
    Match detected stars with catalog stars using a KD-tree.

    Args:
        det: Detection table with X_IMAGE, Y_IMAGE
        cat: Catalog table with radeg, decdeg
        imgwcs: WCS object for coordinate transformation
        idlimit: Match radius in pixels (default: 2.0)

    Returns:
        nearest_indices: Indices into the catalog as given (catalog stars
        that do not project into the image are left out of the matching)
    """
    # Transform catalog coordinates to pixel space
    try:
        cat_x, cat_y = imgwcs.all_world2pix(cat['radeg'], cat['decdeg'], 1)
    except astropy.wcs.wcs.NoConvergence as e:
        # Some catalog coordinates failed to converge (likely outside valid WCS region)
        # This is normal - catalog queries include stars around the field, some outside image
        logging.warning(f"WCS transformation: {len(e.divergent) if e.divergent is not None else 0} catalog stars failed to converge")

        # Get best solution and filter out divergent points
        if e.best_solution is None:
            logging.error("NoConvergence with best_solution=None - WCS completely broken")
            return None

        # best_solution is a numpy array with shape (N, 2) where each row is [x, y]
        if hasattr(e.best_solution, 'shape') and len(e.best_solution.shape) == 2 and e.best_solution.shape[1] == 2:
            cat_x = e.best_solution[:, 0]
            cat_y = e.best_solution[:, 1]
        else:
            logging.error(f"Unexpected best_solution format")
            logging.error(f"  type: {type(e.best_solution)}")
            if hasattr(e.best_solution, 'shape'):
                logging.error(f"  shape: {e.best_solution.shape}")
            return None

        # Create mask for valid coordinates: exclude divergent stars
        # e.divergent contains indices of stars that failed to converge
        valid_mask = np.ones(len(cat), dtype=bool)
        if e.divergent is not None and len(e.divergent) > 0:
            valid_mask[e.divergent] = False

        # Also check for NaN/inf (shouldn't happen, but be safe)
        valid_mask &= np.isfinite(cat_x) & np.isfinite(cat_y)

        if not np.any(valid_mask):
            logging.error("All catalog stars failed WCS transformation")
            return None

        n_removed = len(cat) - np.sum(valid_mask)
        logging.info(f"Filtered out {n_removed} catalog stars outside valid WCS region, "
                     f"continuing with {np.sum(valid_mask)} stars")
        # divergent stars may have finite (but wrong) positions: drop them below
        cat_x = np.where(valid_mask, cat_x, np.nan)
        cat_y = np.where(valid_mask, cat_y, np.nan)

    except Exception as e:
        # Any other transformation failure is a real error
        logging.error(f"WCS transformation failed: {type(e).__name__}: {e}")
        return None

    # Only catalog stars with a pixel position take part.  The indices the
    # tree returns count those; the caller indexes the whole catalog, so
    # they are mapped back to its rows.
    kept = np.flatnonzero(np.isfinite(cat_x) & np.isfinite(cat_y))
    det_coords = np.array([det['X_IMAGE'], det['Y_IMAGE']]).T
    cat_coords = np.array([cat_x[kept], cat_y[kept]]).T

    nearest_ind, _ = _query_radius(cat_coords, det_coords, idlimit)
    for i in range(len(nearest_ind)):
        nearest_ind[i] = kept[nearest_ind[i]]
    return nearest_ind

def find_target(det, imgwcs, idlimit=2.0):
    """
    Find the target object in the detection list.

    Args:
        det: Detection table with target coordinates in meta
        imgwcs: WCS object for coordinate transformation
        idlimit: Match radius in pixels

    Returns:
        object: Matched detection or None if not found
    """
    try:
        if det.meta['OBJRA'] < -99 or det.meta['OBJDEC'] < -99:
            logging.info("Target was not defined")
            return None
    except:
        return None

    logging.info(f"Target coordinates: {det.meta['OBJRA']:.6f} {det.meta['OBJDEC']:+.6f}")

    try:
        # Transform target coordinates to pixel space
        target_x, target_y = imgwcs.all_world2pix(
            [det.meta['OBJRA']],
            [det.meta['OBJDEC']],
            1
        )

        if np.isnan(target_x[0]) or np.isnan(target_y[0]):
            logging.warning("Target transforms to NaN")
            return None

        # Create coordinate arrays
        target_coords = np.array([[target_x[0], target_y[0]]])
        det_coords = np.array([det['X_IMAGE'], det['Y_IMAGE']]).T

        object_ind, object_dist = _query_radius(det_coords, target_coords, idlimit)

        # Find closest match if any
        if len(object_ind[0]) > 0:
            mindist = np.inf
            target_match = None
            for idx, dist in zip(object_ind[0], object_dist[0]):
                if dist < mindist:
                    target_match = det[idx]
                    mindist = dist
            if target_match is not None:
                logging.info(f"Target is object id {target_match['NUMBER']} at distance {mindist:.2f} px")
                return target_match

    except Exception as e:
        logging.warning(f"Target search failed: {e}")

    return None

def estimate_rough_zeropoint(det, nearest_ind, cat, valid_cat_mask):
    """
    Estimate initial zeropoint from bright star matches.

    Args:
        det: Detection table
        matches: (indices, distances) from KDTree matching
        cat: Catalog table
        valid_cat_mask: Boolean mask for valid catalog entries

    Returns:
        float: Estimated zeropoint
    """

    # Get only entries with matches
    valid_matches = [i for i, inds in enumerate(nearest_ind) if len(inds) > 0]

    if not valid_matches:
        logging.warning(f"estimate_rough_zeropoint: no valid matches -> returning 0")
        return 0.0

    # Get matched magnitudes
    inst_mags = det['MAG_AUTO'][valid_matches]
    cat_mags = []

    # Get catalog indices accounting for the valid_cat_mask
    for i, inds in enumerate(nearest_ind):
        if len(inds) > 0:
            cat_mags.append(cat[det.meta['PHFILTER']][inds[0]])

    cat_mags = np.array(cat_mags)

    # Use brightest 30% of stars for initial estimate
    bright_limit = np.percentile(inst_mags, 30)
    bright_mask = inst_mags < bright_limit

    if np.sum(bright_mask) > 0:
        zp = np.median(cat_mags[bright_mask] - inst_mags[bright_mask])
        logging.info(f"Initial zeropoint estimate: {zp:.3f} using {np.sum(bright_mask)} bright stars")
        return zp

    logging.warning(f"estimate_rough_zeropoint: default end -> returning 0")
    return 0.0


def apply_catalog_astrometric_corrections(cat, jd):
    """
    Apply proper motion and parallax corrections to catalog positions.

    This corrects catalog coordinates from their reference epoch to the
    observation epoch, accounting for both stellar motion and parallactic
    shift due to Earth's orbital position.

    Args:
        cat: Catalog table with radeg, decdeg, pmra, pmdec columns
             and optionally parallax column
        jd: Julian date of observation

    Returns:
        Catalog with corrected radeg, decdeg columns (modified in place)
    """
    # Get reference epoch from catalog metadata
    # Default to Gaia DR2/ATLAS epoch (2015.5 = JD 2457204.5)
    ref_epoch_jd = cat.meta.get('astepoch', 2015.5)
    if ref_epoch_jd < 3000:  # It's a year, not JD
        # Convert year to JD: J2000.0 = 2451545.0
        ref_epoch_jd = 2451545.0 + (ref_epoch_jd - 2000.0) * 365.2425

    # Apply proper motion correction
    if 'pmra' in cat.colnames and 'pmdec' in cat.colnames:
        epoch_years = (jd - ref_epoch_jd) / 365.2425
        # pmra is mu_alpha*cos(dec) (motion on the sky), the RA coordinate moves pmra/cos(dec)
        cat['radeg'], cat['decdeg'] = apply_proper_motion(
            np.asarray(cat['radeg'], dtype=np.float64), np.asarray(cat['decdeg'], dtype=np.float64),
            np.asarray(cat['pmra'], dtype=np.float64), np.asarray(cat['pmdec'], dtype=np.float64),
            jd, ref_epoch_jd)
        logging.info(f"Applied proper motion correction: {epoch_years:.2f} years from epoch {ref_epoch_jd:.1f}")

    # Apply parallax correction
    if 'parallax' in cat.colnames:
        # Check if we have any meaningful parallax values
        valid_parallax = cat['parallax'] > 0
        if np.any(valid_parallax):
            cat['radeg'], cat['decdeg'] = apply_parallax_correction(
                cat['radeg'], cat['decdeg'], cat['parallax'], jd
            )
            n_corrected = np.sum(valid_parallax)
            logging.info(f"Applied parallax correction to {n_corrected} stars with measured parallax")

    return cat


def get_catalog_with_dynamic_limit(det, estimated_zp, options):
    """
    Get catalog data with magnitude limit scaled from detection limit.

    Args:
        det: Detection table
        estimated_zp: Initial zeropoint estimate
        options: Command line options
        safety_margin: How many magnitudes above detection limit to use

    Returns:
        Catalog: New catalog instance with appropriate magnitude limit
    """

    # Calculate magnitude limit based on detection limit
    detection_limit = det.meta['LIMFLX3'] + estimated_zp
    maglim = detection_limit - options.margin

    # configuration option is a pure override
    if options.maglim is not None:
        maglim = options.maglim

    det.meta['MAGLIM'] = maglim

    logging.info(f"Detection limit: {detection_limit:.2f}, using catalog limit: {maglim:.2f}")

    # Get catalog with calculated magnitude limit
    enlarge = options.enlarge if options.enlarge is not None else 1.0
    catalog_name = 'makak' if options.makak else options.catalog

    cat = Catalog(
        ra=det.meta['CTRRA'],
        dec=det.meta['CTRDEC'],
        width=enlarge * det.meta['FIELD'],
        height=enlarge * det.meta['FIELD'],
        mlim=maglim,
        catalog=catalog_name
    )

    return cat

def estimate_magnitude_limit(field_size_deg, desired_stars, galactic_lat):
    """
    Estimate the magnitude limit needed to get desired number of stars
    using a simplified Bahcall-Soneira model.

    Args:
        field_size_deg (float): Field size in degrees
        desired_stars (int): Desired number of stars in the field
        galactic_lat (float): Absolute galactic latitude in degrees

    Returns:
        float: Estimated magnitude limit to get the desired number of stars
    """
    # Convert field size to square degrees
    area_sq_deg = field_size_deg * field_size_deg

    # Adjust constant based on galactic latitude
    abs_lat = abs(galactic_lat)
    if abs_lat < 20:
        # Near galactic plane - more stars
        C = 3.5
    elif abs_lat < 40:
        # Mid latitudes
        C = 3.8
    else:
        # High latitude fields
        C = 4.0

    # Using the formula N ≈ 10^(0.6m - C) * area
    # Solve for m given N:
    # log10(N/area) = 0.6m - C
    # m = (log10(N/area) + C) / 0.6
    mag_limit = (np.log10(desired_stars / area_sq_deg) + C) / 0.6

    return mag_limit

def compute_effective_idlimit(det, options):
    """
    Determine the matching radius to use for KDTree queries.

    Priority:
      1. Explicit user -i / options.idlimit
      2. ASTSIGMA + ASTVAR from a previous pass (object-specific 95th-pct radius)
      3. Hard-wired fallback of 2.0 px

    When ASTSIGMA/ASTVAR are present, per-object radii are sampled from the
    detection table using sigma_total = sqrt(ASTSIGMA² + (ERRX2+ERRY2)·ASTVAR),
    matching the formula used by transients.py:compute_object_specific_idlimit.
    The 95th-pct is taken as a conservative single radius, clamped to [0.5, 10] px.
    """
    if options.idlimit:
        return options.idlimit

    astsigma = det.meta.get('ASTSIGMA', None)
    astvar   = det.meta.get('ASTVAR',   None)

    if astsigma is not None and astvar is not None:
        s0 = astsigma ** 2
        sc = max(float(astvar), 0.0)
        radii = []
        for row in det[:min(200, len(det))]:
            errx2 = float(row['ERRX2_IMAGE']) if 'ERRX2_IMAGE' in det.colnames else 0.0
            erry2 = float(row['ERRY2_IMAGE']) if 'ERRY2_IMAGE' in det.colnames else 0.0
            if not np.isfinite(errx2) or errx2 < 0: errx2 = 0.0
            if not np.isfinite(erry2) or erry2 < 0: erry2 = 0.0
            sigma_total = np.sqrt(s0 + sc * (errx2 + erry2))
            radii.append(3.0 * sigma_total)
        effective = float(np.percentile(radii, 95))
        effective = min(max(effective, 0.5), 10.0)
        logging.info(f"Object-specific idlimit (95th pct): {effective:.2f} px "
                     f"(ASTSIGMA={astsigma:.3f}, ASTVAR={astvar:.2f})")
        return effective

    return 2.0


def process_image_with_dynamic_limits(det, options):
    """
    Process a single image with dynamic magnitude limits.

    Args:
        det: Detection table
        options: Command line options

    Returns:
        tuple: (catalog, matches, imgwcs, target) or (None, None, None, None) on failure
    """
    if True:
        # Set up WCS
        imgwcs = astropy.wcs.WCS(det.meta)

        effective_idlimit = compute_effective_idlimit(det, options)

        target_match = find_target(det, imgwcs, idlimit=effective_idlimit)

        enlarge = options.enlarge if options.enlarge is not None else 1.0

        field_size = enlarge * det.meta['FIELD']

        # If we have galactic coordinates, use them
        galactic_lat = abs(det.meta.get('GLAT', 45.0))  # default to mid-latitude if not available

        # Get star count estimate and recommended magnitude limit
        recommended_mag = estimate_magnitude_limit(field_size, 2000, galactic_lat)

        logging.info(f"Field size: {field_size:.2f} deg, using initial magnitude limit: {options.maglim or recommended_mag:.1f}")

        # Initial catalog search with bright stars
        cat = Catalog(
            ra=det.meta['CTRRA'],
            dec=det.meta['CTRDEC'],
            width=enlarge*det.meta['FIELD'],
            height=enlarge*det.meta['FIELD'],
            # Use bright stars for initial estimate
            mlim=options.maglim or recommended_mag,
            catalog='makak' if options.makak else options.catalog
        )

        # Check if catalog is empty (e.g., SDSS outside coverage area)
        if len(cat) == 0:
            logging.warning(f"Empty catalog from {options.catalog} - no reference stars available")
            return None, None, None, None

        if options.maglim is None:
            # this is for the adaptive magnitude limit
            # Match stars
            matches = match_stars(det, cat, imgwcs, idlimit=effective_idlimit)
            if matches is None:
                return None, None, None, None

            # Estimate zeropoint
            estimated_zp = estimate_rough_zeropoint(det, matches, cat, None)

            # Calculate magnitude limit based on detection limit
            detection_limit = det.meta['LIMFLX3'] + estimated_zp
            maglim = detection_limit - options.margin

            # For shallow images the margin formula can be over-restrictive (e.g.
            # detection limit ~11 mag → catalog limit ~9 → only ~30 matched stars,
            # too few for the astrometric model).  Use the initial query limit as
            # a floor so we never end up with fewer stars than the first query gave.
            if maglim < recommended_mag:
                logging.info(f"Catalog limit {maglim:.2f} raised to initial query limit {recommended_mag:.1f}")
                maglim = recommended_mag

            det.meta['MAGLIM'] = maglim

            logging.info(f"Detection limit: {detection_limit:.2f}, using catalog limit: {maglim:.2f}")

            # Get catalog with calculated magnitude limit
            catalog_name = 'makak' if options.makak else options.catalog

            cat = Catalog(
                ra=det.meta['CTRRA'],
                dec=det.meta['CTRDEC'],
                width=enlarge * det.meta['FIELD'],
                height=enlarge * det.meta['FIELD'],
                mlim=maglim,
                catalog=catalog_name
            )

            # Check if catalog is empty (e.g., SDSS outside coverage area)
            if len(cat) == 0:
                logging.warning(f"Empty catalog from {catalog_name} - no reference stars available")
                return None, None, None, None

        # Apply proper motion and parallax corrections to catalog positions
        # This corrects from catalog epoch to observation epoch
        cat = apply_catalog_astrometric_corrections(cat, det.meta['JD'])

        logging.info(f"Matching {len(det)} objects from file with {len(cat)} objects from the catalog")
        # Final matching with full catalog
        final_matches = match_stars(det, cat, imgwcs, idlimit=effective_idlimit)

        return cat, final_matches, imgwcs, target_match
