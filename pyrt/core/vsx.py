"""AAVSO VSX lookup: known variable stars among flare candidates.

The catalogue is the VizieR B/vsx dump as ECSV (columns oid name f ra dec vtype max maxp g min
minp epoch period h; g == '(' means `min` is an amplitude).  Reading 2 M rows of ECSV takes ~20 s,
so on first use an index is built next to it, <catalogue>.idx/ (or in ~/.cache/pyrt): one .npy per
column, sorted by dec, opened memory-mapped -- a cone search is a bisection on dec, no database.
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
FIELDS = ('ra', 'dec', 'name', 'vtype', 'amp', 'period')


def _idx_dir(path):
    """<catalogue>.idx/ next to the catalogue, or in ~/.cache/pyrt when that is not writable."""
    d = os.path.splitext(path)[0] + '.idx'
    if os.path.isdir(d) or os.access(os.path.dirname(d) or '.', os.W_OK):
        return d
    return os.path.join(os.path.expanduser('~/.cache/pyrt'), os.path.basename(d))


def build(path=VSX_PATH):
    """Write the index: one .npy per column, all sorted by dec (needs ~4 GB once, ~25 s).  Built in
    a temporary directory and renamed, so parallel runs never see half of it."""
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
    dec = np.asarray(t['dec'], dtype=np.float64)
    o = np.argsort(dec, kind='stable')
    cols = dict(ra=np.asarray(t['ra'], dtype=np.float64)[o], dec=dec[o],
                name=np.char.encode(np.asarray(t['name']).astype(str), 'ascii', 'replace').astype('S30')[o],
                vtype=np.char.encode(np.asarray(t['vtype']).astype(str), 'ascii', 'replace').astype('S30')[o],
                amp=amp[o].astype(np.float32),
                period=np.ma.filled(np.ma.asarray(t['period'], dtype=np.float64), np.nan)[o])
    d = _idx_dir(path)
    tmp = '%s.tmp%d' % (d, os.getpid())
    os.makedirs(tmp)
    for k, v in cols.items():
        np.save(os.path.join(tmp, k + '.npy'), v)
    if os.path.isdir(d):
        import shutil
        shutil.rmtree(d)
    os.rename(tmp, d)
    return d


def load(path=VSX_PATH):
    """The catalogue sorted by dec, memory-mapped: dict of ra, dec, name, vtype, amp (nan if
    unknown), period.  Opening costs milliseconds; a lookup reads only the pages it touches
    (the dec bisection, ~20 pages, and the rows of the band)."""
    if path in _cache:
        return _cache[path]
    if not os.path.exists(path):
        _cache[path] = None
        return None
    d = _idx_dir(path)
    if not os.path.exists(os.path.join(d, 'dec.npy')) or os.path.getmtime(d) < os.path.getmtime(path):
        d = build(path)
    cat = {k: np.load(os.path.join(d, k + '.npy'), mmap_mode='r') for k in FIELDS}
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
        dra = (np.asarray(cat['ra'][lo:hi]) - a + 180.0) % 360.0 - 180.0
        sep = np.hypot(dra*np.cos(np.radians(d)), np.asarray(cat['dec'][lo:hi]) - d)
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
