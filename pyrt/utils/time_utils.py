"""Frame time handling shared by cat2det and combine.

A FITS header may carry the exposure start in up to four forms
(CTIME+USEC, DATE-OBS, MJD/MJD-OBS, JD/JD_START).  header_ctime() reads
them all, reports any disagreement and picks one by a fixed priority,
so that every tool takes the same exposure start from the same header.
"""

from contextlib import suppress

import numpy as np
from astropy.time import Time

UNIX_EPOCH_JD = 2440587.5
UNIX_EPOCH_MJD = 40587.0


def header_ctime(hdr, verbose=False):
    """Exposure start of a frame as Unix time (s), or NaN if the header has none.

    Priority: CTIME+USEC, DATE-OBS, MJD-OBS (MJD), JD (JD_START).
    In older RTS2 frames CTIME alone is rounded, CTIME+USEC/1e6 is the precise one.
    """
    jd_ctime = np.nan   # from JD
    do_ctime = np.nan   # from DATE-OBS
    ux_ctime = np.nan   # CTIME+USEC
    mjd_ctime = np.nan  # from MJD

    # This keyword is mandatory in an astronomical FITS image header
    with suppress(KeyError, ValueError): do_ctime = Time(hdr['DATE-OBS']).to_value('unix')
    if verbose and np.isnan(do_ctime): print("No DATE-OBS? That's BAD!")

    with suppress(KeyError, TypeError, ValueError): jd_ctime = (float(hdr['JD_START']) - UNIX_EPOCH_JD) * 86400
    with suppress(KeyError, TypeError, ValueError): jd_ctime = (float(hdr['JD']) - UNIX_EPOCH_JD) * 86400
    with suppress(KeyError, TypeError, ValueError): mjd_ctime = (float(hdr['MJD']) - UNIX_EPOCH_MJD) * 86400
    with suppress(KeyError, TypeError, ValueError): mjd_ctime = (float(hdr['MJD-OBS']) - UNIX_EPOCH_MJD) * 86400
    usec = 0
    with suppress(KeyError, TypeError, ValueError): usec = float(hdr['USEC'])
    with suppress(KeyError, TypeError, ValueError): ux_ctime = np.float64(float(hdr['CTIME']) + usec/1000000.)

    # up to four sources of time: report those which are out of sync
    if verbose:
        pairs = (("ux/jd ", ux_ctime, jd_ctime), ("ux/mjd", ux_ctime, mjd_ctime),
                 ("ux/do ", ux_ctime, do_ctime), ("jd/mjd", jd_ctime, mjd_ctime),
                 ("jd/do ", jd_ctime, do_ctime), ("mjd/do", mjd_ctime, do_ctime))
        for name, a, b in pairs:
            d = a - b
            if not np.isnan(d) and np.abs(d) > 0.001:
                print(f"{name} time info differ by {d:.3f}s!")

    for value, source in ((ux_ctime, "CTIME+USEC"), (do_ctime, "DATE-OBS"),
                          (mjd_ctime, "MJD-OBS"), (jd_ctime, "JD")):
        if not np.isnan(value):
            if verbose: print(f"CTIME set based on {source} to CTIME={value:.6f}")
            return value
    return np.nan


def ctime_to_jd(ctime):
    """Unix time (s) -> JD"""
    return UNIX_EPOCH_JD + ctime/86400.


def point_time(start, span, t0=None):
    """The time a light-curve point stands for, from the bin's start and its time span (same
    units, e.g. JD and days): with the trigger time t0 known and the bin after it, the
    logarithmic mean of the bin's ends since t0, (t2 - t1) / ln(t2 / t1) - the time at which a
    t^-1 decay has the bin's mean flux, and the point that sits right on a log time axis (an
    early bin of 42..91 s is at 63 s, not at 66 s or at its 42 s start); otherwise the middle.
    Works on scalars and arrays."""
    start = np.asarray(start, dtype=float)
    span = np.asarray(span, dtype=float)
    mid = start + span / 2
    if t0 is None or not np.isfinite(t0) or t0 <= 0:
        return mid if mid.ndim else float(mid)
    t1 = start - t0
    t2 = t1 + span
    with np.errstate(invalid='ignore', divide='ignore'):
        lm = t0 + (t2 - t1) / np.log(t2 / t1)
    out = np.where((t1 > 0) & (span > 0) & np.isfinite(lm), lm, mid)
    return out if out.ndim else float(out)
