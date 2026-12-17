"""Shared on-disk cache of catalogue queries, across processes and observations.

Every bin, frame and step of an observation asks for (nearly) the same field again: each
pyrt process queried the catalogue anew -- the local ATLAS-RefCat2 (0.1-0.8 s an ORM field,
more for SBT's 2.5 deg), and worse the online services (Gaia, Pan-STARRS, VizieR: seconds to
minutes, HTTP 429 when asked too often; a rerun report went out without its known objects
because the Gaia answer took over 20 s).

Entries are pickled tables under CACHE_DIR/<kind>/<key>/, the region in the file name:
  rectangles (pyrt.catalog.Catalog): half-extents along the great circles through the centre,
    as `atlas -rect`; a miss is fetched ENLARGE times larger so that the next frame's pointing
    still hits, and every answer is cut to the request by the same definition (an ATLAS
    answer is then row for row what the direct query gives);
  cones (pyrt.core.deepfield.known_sources): reused when they cover the requested cone.
An entry marked incomplete (a service did not answer) is used only for INCOMPLETE_AGE.
PYRT_CATALOG_CACHE sets the directory, PYRT_CATALOG_CACHE=off disables the cache.
"""
import os
import time
import pickle
import numpy as np

CACHE_DIR = os.environ.get('PYRT_CATALOG_CACHE', os.path.expanduser('~/.cache/pyrt/catalog'))
ENABLED = CACHE_DIR.lower() not in ('off', 'no', '0', '')
ENLARGE = 1.25            # a miss is fetched this much larger (half-extents)
INCOMPLETE_AGE = 3600.0   # [s] an incomplete entry is retried after this
MAX_BYTES = 4e9           # pruned, oldest first, above this
MLIM_STEP = 0.5           # a miss is fetched this much fainter (and to the next half magnitude)


def _dir(kind, key):
    safe = lambda s: ''.join(ch if ch.isalnum() or ch in '.+-_' else '_' for ch in str(s))
    return os.path.join(CACHE_DIR, safe(kind), safe(key))


def _gc_offsets(ra0, dec0, ra, dec):
    from pyrt.catalog.catalog import _gc_offsets as g
    return g(ra0, dec0, ra, dec)


def rect_outline(ra0, dec0, width, height, n=11):
    """(ra, dec) [deg] of points along the outline of the rectangle of half-extents width,
    height (arcs along the great circles through ra0, dec0, as atlas -rect)."""
    a0, d0 = np.radians(ra0), np.radians(dec0)
    east = np.array([-np.sin(a0), np.cos(a0), 0.0])
    north = np.array([-np.sin(d0) * np.cos(a0), -np.sin(d0) * np.sin(a0), np.cos(d0)])
    front = np.array([np.cos(d0) * np.cos(a0), np.cos(d0) * np.sin(a0), np.sin(d0)])
    t = np.linspace(-1, 1, n)
    sa = np.sin(np.radians(np.concatenate([t * width, t * width, np.full_like(t, -width), np.full_like(t, width)])))
    sb = np.sin(np.radians(np.concatenate([np.full_like(t, -height), np.full_like(t, height), t * height, t * height])))
    v = sa[:, None] * east + sb[:, None] * north + np.sqrt(np.clip(1 - sa**2 - sb**2, 0, 1))[:, None] * front
    return np.degrees(np.arctan2(v[:, 1], v[:, 0])) % 360, np.degrees(np.arcsin(np.clip(v[:, 2], -1, 1)))


def cut_rect(table, ra0, dec0, width, height, racol='radeg', deccol='decdeg'):
    """The rows of table inside the rectangle (the same definition as the ATLAS query's cut)."""
    if table is None or not len(table) or racol not in table.colnames:
        return table
    dr, dd, front = _gc_offsets(ra0, dec0, np.asarray(table[racol], float), np.asarray(table[deccol], float))
    return table[(np.abs(dr) <= width) & (np.abs(dd) <= height) & front]


def _entries(kind, key):
    d = _dir(kind, key)
    try:
        names = os.listdir(d)
    except OSError:
        return []
    out = []
    for n in names:
        if not n.endswith('.pkl'):
            continue
        try:
            vals = [float(x) for x in n[:-4].split('_')[:-1]]
        except ValueError:
            continue
        out.append((os.path.join(d, n), vals, n[:-4].split('_')[-1] == 'inc'))
    return out


def _usable(path, incomplete):
    if not incomplete:
        return True
    try:
        return time.time() - os.path.getmtime(path) < INCOMPLETE_AGE
    except OSError:
        return False


def _load(path):
    try:
        with open(path, 'rb') as f:
            return pickle.load(f)
    except Exception:
        return None


def _store(kind, key, name, table, incomplete=False):
    d = _dir(kind, key)
    try:
        os.makedirs(d, exist_ok=True)
        path = os.path.join(d, name + ('_inc' if incomplete else '_ok') + '.pkl')
        tmp = '%s.%d.tmp' % (path, os.getpid())
        with open(tmp, 'wb') as f:
            pickle.dump(table, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, path)
        if not incomplete:                    # a complete answer replaces an incomplete one
            other = path[:-len('_ok.pkl')] + '_inc.pkl'
            if os.path.exists(other):
                os.remove(other)
        _prune()
    except OSError:
        pass


def _prune():
    files = []
    for root, _, names in os.walk(CACHE_DIR):
        for n in names:
            if n.endswith('.pkl'):
                p = os.path.join(root, n)
                try:
                    st = os.stat(p)
                except OSError:
                    continue
                files.append((st.st_mtime, st.st_size, p))
    total = sum(s for _, s, _ in files)
    for _, s, p in sorted(files):
        if total <= MAX_BYTES:
            break
        try:
            os.remove(p)
            total -= s
        except OSError:
            pass


def rect(kind, key, ra, dec, width, height, fetch, mlim=None, magcut=None):
    """The table for the rectangle (ra, dec, half-extents width, height) from the cache, or
    fetch(width', height'[, mlim']) of a larger one stored and cut.  fetch returns a table with
    radeg, decdeg (None or an empty table: not cached, possibly a failure).  With mlim, an entry
    fetched to a fainter limit serves too, cut by magcut(table, mlim) (a miss is fetched
    MLIM_STEP fainter, so that the next frame's limit still hits)."""
    if not ENABLED or ra is None or dec is None:
        return fetch(width, height) if mlim is None else fetch(width, height, mlim)
    req = rect_outline(ra, dec, width, height)
    for path, vals, inc in _entries(kind, key):
        if len(vals) != (4 if mlim is None else 5) or not _usable(path, inc):
            continue
        cra, cdec, cw, ch = vals[:4]
        if mlim is not None and vals[4] < mlim - 1e-6:
            continue
        dr, dd, front = _gc_offsets(cra, cdec, *req)
        if np.all(front) and np.all(np.abs(dr) <= cw) and np.all(np.abs(dd) <= ch):
            t = _load(path)
            if t is not None:
                c = cut_rect(t, ra, dec, width, height)
                if len(t) and not len(c):
                    continue      # an entry with no rows here does not hold this region (a bad fetch)
                return c if mlim is None or vals[4] <= mlim + 1e-6 else magcut(c, mlim)
    w2, h2 = width * ENLARGE, height * ENLARGE
    if mlim is None:
        t = fetch(w2, h2)
        name = '%.6f_%+.6f_%.6f_%.6f' % (ra, dec, w2, h2)
    else:
        m2 = np.ceil((mlim + MLIM_STEP) * 2) / 2
        t = fetch(w2, h2, m2)
        name = '%.6f_%+.6f_%.6f_%.6f_%.2f' % (ra, dec, w2, h2, m2)
    c = cut_rect(t, ra, dec, width, height)
    if t is not None and len(t) and len(c):   # rows, but none in the request: not stored
        _store(kind, key, name, t)
    t = c
    return t if mlim is None or t is None or not len(t) else magcut(t, mlim)


def cone_get(kind, key, ra, dec, radius):
    """A cached table covering the cone (sep + radius <= its radius), or None."""
    if not ENABLED:
        return None
    for path, vals, inc in _entries(kind, key):
        if len(vals) != 3 or not _usable(path, inc):
            continue
        cra, cdec, cr = vals
        a1, d1, a2, d2 = map(np.radians, (cra, cdec, ra, dec))
        sep = np.degrees(np.arccos(np.clip(np.sin(d1) * np.sin(d2) + np.cos(d1) * np.cos(d2) * np.cos(a1 - a2), -1, 1)))
        if sep + radius <= cr:
            t = _load(path)
            if t is not None:
                return t
    return None


def cone_put(kind, key, ra, dec, radius, table, incomplete=False):
    if ENABLED and table is not None:
        _store(kind, key, '%.6f_%+.6f_%.6f' % (ra, dec, radius), table, incomplete)


def exact(kind, key, fetch):
    """The table cached under exactly this request key, or fetch() stored (non-empty only)."""
    if not ENABLED:
        return fetch()
    d = _dir(kind, key)
    path = os.path.join(d, 'q_ok.pkl')
    if os.path.exists(path):
        t = _load(path)
        if t is not None:
            return t
    t = fetch()
    if t is not None and len(t):
        _store(kind, key, 'q', t)
    return t
