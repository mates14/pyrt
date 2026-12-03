"""AAVSO VSX lookup: known variable stars among flare candidates.

The catalogue is the VizieR B/vsx dump as ECSV (columns oid name f ra dec vtype max maxp g min
minp epoch period h; g == '(' means `min` is an amplitude).  Reading 2 M rows of ECSV takes ~20 s,
so a compact .npz is built next to it (or in ~/.cache/pyrt) on first use.
"""
import os
import numpy as np

VSX_PATH = os.environ.get('PYRT_VSX', os.path.expanduser('~/cat/vsx.ecsv'))

# a star of these classes varies within its catalogued range by itself: a "flare" no larger than
# that range is the star's own cycle (ORM 102838, IceCube 260708.964: an RRab on its descending
# branch, 15.73 -> 16.02 in 2 h, read as a 0.33 mag flare)
PERIODIC = ('RR', 'CEP', 'DCEP', 'CW', 'ACEP', 'BLAP', 'DSCT', 'HADS', 'SXPHE', 'GDOR', 'BCEP', 'SPB',
            'RV', 'M', 'SR', 'L', 'LPV', 'PULS', 'ZZ', 'ACV',
            'E', 'EA', 'EB', 'EW', 'EC', 'ED', 'ESD', 'ELL', 'EP', 'HB', 'R')

_cache = {}


def _npz_path(path):
    cand = os.path.splitext(path)[0] + '-v2.npz'
    if os.access(os.path.dirname(cand) or '.', os.W_OK):
        return cand
    d = os.path.expanduser('~/.cache/pyrt')
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, 'vsx-v2.npz')


def load(path=VSX_PATH):
    """The catalogue sorted by dec: dict of ra, dec, name, vtype, amp (nan if unknown), period."""
    if path in _cache:
        return _cache[path]
    if not os.path.exists(path):
        _cache[path] = None
        return None
    npz = _npz_path(path)
    if not os.path.exists(npz) or os.path.getmtime(npz) < os.path.getmtime(path):
        from astropy.table import Table
        t = Table.read(path, format='ascii.ecsv')
        mx = np.ma.filled(np.ma.asarray(t['max'], dtype=np.float64), np.nan)
        mn = np.ma.filled(np.ma.asarray(t['min'], dtype=np.float64), np.nan)
        isamp = np.asarray(t['g']).astype(str) == '('
        amp = np.where(isamp, mn, mn - mx)
        # an absolute minimum in another band than the maximum is no amplitude
        same = np.asarray(t['maxp']).astype(str) == np.asarray(t['minp']).astype(str)
        amp = np.where(isamp | same, amp, np.nan)
        amp[~(amp > 0)] = np.nan
        per = np.ma.filled(np.ma.asarray(t['period'], dtype=np.float64), np.nan)
        dec = np.asarray(t['dec'], dtype=np.float64)
        o = np.argsort(dec)
        np.savez(npz, ra=np.asarray(t['ra'], dtype=np.float64)[o], dec=dec[o],
                 name=np.char.encode(np.asarray(t['name']).astype(str), 'ascii', 'replace').astype('S30')[o],
                 vtype=np.char.encode(np.asarray(t['vtype']).astype(str), 'ascii', 'replace').astype('S30')[o],
                 amp=amp[o].astype(np.float32), period=per[o])
    z = np.load(npz)
    cat = {k: z[k] for k in z.files}
    _cache[path] = cat
    return cat


def match(ra, dec, radius=5.0, path=VSX_PATH):
    """Nearest VSX entry within radius [arcsec] of each position: list of dicts or None."""
    cat = load(path)
    out = [None]*len(ra)
    if cat is None:
        return out
    r = radius/3600.0
    for i, (a, d) in enumerate(zip(ra, dec)):
        lo, hi = np.searchsorted(cat['dec'], [d - r, d + r])
        if hi <= lo:
            continue
        dra = (cat['ra'][lo:hi] - a + 180.0) % 360.0 - 180.0
        sep = np.hypot(dra*np.cos(np.radians(d)), cat['dec'][lo:hi] - d)
        j = int(np.argmin(sep))
        if sep[j] <= r:
            k = lo + j
            out[i] = dict(name=cat['name'][k].decode().strip(), vtype=cat['vtype'][k].decode().strip(),
                          amp=float(cat['amp'][k]), period=float(cat['period'][k]), sep=float(sep[j])*3600.0)
    return out


def is_periodic(vtype):
    """All the alternatives of a VSX type ('EB|EW', 'RRAB/BL', 'SRS:') are of a periodic class."""
    parts = [p for p in vtype.replace('/', '|').replace('+', '|').split('|') if p.strip()]
    if not parts:
        return False
    def per(p):
        p = p.strip().rstrip(':').upper()
        return any(p == c or (p.startswith(c) and c not in ('E', 'M', 'L', 'R', 'HB', 'EP')) for c in PERIODIC)
    return all(per(p) for p in parts)
