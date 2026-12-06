#!/usr/bin/env python3
"""
Per-camera parameters, resolved from the FITS header.

The camera is identified by pyrt.utils.chip_id (the same registry the
calibration library uses), the telescope by TELESCOP, the epoch by DATE-OBS.
Parameters come from INI files, read in this order (a later file wins within
the same section):

    pyrt/utils/cameras.ini          shipped with pyrt (calibration history in git)
    ~/.config/pyrt/cameras.ini      local additions and overrides

Section names, least to most specific:

    [DEFAULT]                       every camera
    [mi6166]                        the camera wherever it is mounted (detector)
    [mi6166/2026-10-02]             the camera from that date on
    [mi6166@SBT]                    the camera on that telescope (optics)
    [mi6166@SBT/2026-10-02]         ... from that date on

A section may name several cameras: [andor46,fli534@D50].  A camera the
registry does not know is named after CCD_NAME instead: [ccd:SROT1].  Epochs are
cumulative: all dated sections up to DATE-OBS apply in date order, so a
recalibration only lists what changed.  More specific sections win over less
specific ones, regardless of the file they come from.

Values the header may also carry (gain, ...) are taken by resolve():
command line > force.<key> > header > <key>.
"""

import os
import re
import logging
import configparser
from functools import lru_cache

from pyrt.utils.chip_id import get_camera_id, KNOWN_CAMERAS

PACKAGED_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cameras.ini')
USER_FILE = '~/.config/pyrt/cameras.ini'

_SECTION_RE = re.compile(r'^(?P<cams>[^@/]+)(?:@(?P<tel>[^@/]+))?(?:/(?P<date>\d{4}-\d{2}-\d{2}))?$')


KINETIC_MODES = ('kinetics', 'kinetic series', '3')


def readouts(hdr):
    """Readouts summed into the frame of this header (gain is unchanged by summing, bias,
    saturation and read noise scale with it).

    COADDS is the authority: the rts2ng Andor driver writes it since 2026-11-03 for every
    frame (ACCNUM in Accumulate, KINNUM x ACCNUM in a kinetic series, which became a sum
    then; 1 otherwise), and whatever sums frames afterwards (asarina kinphot sub-frames,
    kinstep and framestep bins) must write its own total there.  Without COADDS (older
    frames, other cameras):
      - Accumulate: ACCNUM,
      - an asarina kinetic sub-frame (KINBIN): KINBIN x ACCNUM,
      - a kinetic series frame (then a 16-bit mean of its scans): ACCNUM,
      - 1 otherwise."""
    try:
        n = int(hdr.get('COADDS') or 0)
        if n >= 1:
            return n
        acc = max(int(hdr.get('ACCNUM') or 1), 1)
        mode = str(hdr.get('ACQMODE', '')).strip().lower()
        if mode == 'accumulate':
            return acc
        if hdr.get('KINBIN'):
            return acc * max(int(hdr['KINBIN']), 1)
        if mode in KINETIC_MODES:
            return acc
    except (KeyError, ValueError, TypeError):
        pass
    return 1


@lru_cache(maxsize=None)
def _load(files):
    """[(file, ConfigParser)] for the files that exist"""
    parsers = []
    for f in files:
        path = os.path.expanduser(f)
        if not os.path.exists(path):
            continue
        cp = configparser.ConfigParser(default_section=None, interpolation=None)
        cp.optionxform = str    # keep the case of FITS-like keys (PV2_3, CRPIX1)
        cp.read(path)
        parsers.append((path, cp))
    return parsers


def _matching_sections(section_names, camera, telescope, date):
    """Names of the sections that apply, least specific first"""
    found = []
    for name in section_names:
        if name == 'DEFAULT':
            found.append(((0, ''), name))
            continue
        m = _SECTION_RE.match(name)
        if m is None:
            logging.warning(f"camera_config: cannot parse section [{name}], ignored")
            continue
        if camera not in [c.strip() for c in m['cams'].split(',')]:
            continue
        tel = m['tel'].strip() if m['tel'] else None
        if tel is not None and tel != telescope:
            continue
        if m['date'] is not None and (date is None or m['date'] > date):
            continue
        level = 1 if tel is None else 2
        found.append(((level, m['date'] or ''), name))
    return [name for _, name in sorted(set(found))]


class CameraParams:
    """Merged parameters for one frame, with the origin of each value"""

    def __init__(self, camera, telescope, date, files=(PACKAGED_FILE, USER_FILE)):
        self.camera, self.telescope, self.date = camera, telescope, date
        self.values, self.source = {}, {}
        parsers = _load(tuple(files))
        names = {s for _, cp in parsers for s in cp.sections()}
        self.sections = _matching_sections(names, camera, telescope, date)
        for section in self.sections:
            for path, cp in parsers:
                if not cp.has_section(section):
                    continue
                for key, value in cp.items(section):
                    self.values[key] = value
                    self.source[key] = f"{os.path.basename(path)}[{section}]"

    @classmethod
    def from_header(cls, header, **kw):
        """Camera from CAMERA_ID (cat2det) or the registry, else ccd:CCD_NAME;
        telescope from TELESCOP, epoch from DATE-OBS"""
        camera = header.get('CAMERA_ID') or get_camera_id(header)
        ccd_name = str(header.get('CCD_NAME', '')).strip()
        if camera not in KNOWN_CAMERAS and ccd_name:
            camera = f"ccd:{ccd_name}"
        telescope = str(header.get('TELESCOP', '')).strip() or None
        date = str(header.get('DATE-OBS', ''))[:10] or None
        return cls(camera, telescope, date, **kw)

    def __contains__(self, key):
        return key in self.values

    def get(self, key, default=None, type=float):
        """Value converted by type, default when absent"""
        if key not in self.values:
            return default
        if type is bool:
            return self.values[key].strip().lower() in ('1', 'true', 'yes', 'on')
        return type(self.values[key])

    def resolve(self, key, header=None, header_key=None, cli=None, type=float):
        """(value, origin) for a value the header may carry as well:
        cli > force.<key> > header[header_key] > <key>; (None, None) if nowhere"""
        if cli is not None:
            return type(cli), 'cli'
        if f'force.{key}' in self.values:
            return self.get(f'force.{key}', type=type), self.source[f'force.{key}']
        if header is not None and header_key is not None and header.get(header_key) is not None:
            try:
                return type(header[header_key]), 'header'
            except (TypeError, ValueError):
                logging.warning(f"camera_config: unusable {header_key}={header[header_key]!r} in the header")
        if key in self.values:
            return self.get(key, type=type), self.source[key]
        return None, None

    @property
    def label(self):
        """Most specific section applied, for the output header (CAMCONF)"""
        specific = [s for s in self.sections if s != 'DEFAULT']
        return specific[-1] if specific else f"{self.camera}:none"

    def inject(self, model, label):
        """Replace the camera model (proj, PV2_n, CRPIX, always_fit) of cameras.ini by
        model, a dict of string values as parse_camera_model gives it; label names
        the source in self.label (CAMCONF) and self.source"""
        for key in [k for k in self.values if _MODEL_KEY.fullmatch(k)]:
            del self.values[key]
            self.source.pop(key, None)
        for key, value in model.items():
            self.values[key] = value
            self.source[key] = label
        self.sections = self.sections + [label]

    def __repr__(self):
        return (f"CameraParams({self.camera}@{self.telescope} {self.date}: "
                f"{len(self.values)} values from {self.sections})")


# keys of a camera model, the part of a cameras.ini section --camera-model replaces
_MODEL_KEY = re.compile(r'proj|PV2_\d+|CRPIX[12]|always_fit')
_PROJECTIONS = ("TAN", "ZPN", "ZEA", "AZP", "SZP", "ARC")    # zpnfit.projections


def _model_from_header(header):
    """Camera model of a solved frame's WCS: proj from CTYPE1, PV2_n, CRPIX in
    full-frame pixels (the frame's own LTV/LTM crop undone, as cameras.ini holds it)"""
    ctype = str(header.get('CTYPE1', ''))
    proj = ctype[5:8]
    if proj not in _PROJECTIONS:
        raise ValueError(f"projection of CTYPE1={ctype!r} is not one of {', '.join(_PROJECTIONS)}")
    model = {'proj': proj}
    for key in header:
        if re.fullmatch(r'PV2_\d+', str(key)) and not (proj == 'ZPN' and key == 'PV2_1'):
            model[key] = str(float(header[key]))    # ZPN PV2_1 is always 1 (fixed by the fit)
    if 'CRPIX1' not in header or 'CRPIX2' not in header:
        raise ValueError("no CRPIX1/CRPIX2 in the header")
    ltm11 = float(header.get('LTM1_1', 1.0) or 1.0)
    ltm22 = float(header.get('LTM2_2', 1.0) or 1.0)
    model['CRPIX1'] = str(float(header['CRPIX1']) * ltm11 + float(header.get('LTV1', 0.0)))
    model['CRPIX2'] = str(float(header['CRPIX2']) * ltm22 + float(header.get('LTV2', 0.0)))
    return model


def _read_header(path):
    """Header of a FITS image/.wcs file, or the metadata of an ECSV table (.ecsv/.det)"""
    import astropy.io.fits
    try:
        return astropy.io.fits.getheader(path)
    except OSError:
        pass
    import astropy.table
    return astropy.table.Table.read(path, format='ascii.ecsv').meta


@lru_cache(maxsize=None)
def _parse_camera_model(spec):
    if os.path.isfile(os.path.expanduser(spec)):
        return _model_from_header(_read_header(os.path.expanduser(spec)))
    model = {}
    for chunk in spec.replace(';', ',').split(','):
        chunk = chunk.strip()
        if not chunk:
            continue
        if '=' not in chunk:
            raise ValueError(f"{chunk!r} is neither KEY=VALUE nor an existing file")
        key, value = (s.strip() for s in chunk.split('=', 1))
        if key.lower() == 'proj':
            key, value = 'proj', value.upper()
            if value not in _PROJECTIONS:
                raise ValueError(f"proj={value} is not one of {', '.join(_PROJECTIONS)}")
        elif key.lower() == 'always_fit':
            key = 'always_fit'
        elif _MODEL_KEY.fullmatch(key.upper()):
            key = key.upper()
            float(value)    # ValueError for a non-number
        else:
            raise ValueError(f"unknown camera model key {key!r} (proj, PV2_n, CRPIX1, CRPIX2, always_fit)")
        model[key] = value
    if model.get('proj', 'ZPN') == 'ZPN':
        model.pop('PV2_1', None)    # always 1 in ZPN, fixed by the fit
    if not any(re.fullmatch(r'PV2_\d+|CRPIX[12]', k) for k in model):
        raise ValueError(f"camera model {spec!r} has no PV2_n or CRPIX")
    return model


def parse_camera_model(spec):
    """Camera model given on the command line (--camera-model), as a dict of string
    values like a cameras.ini section: either KEY=VALUE pairs separated by commas
    ('PV2_3=18.2,CRPIX1=779,CRPIX2=621', keys proj, PV2_n, CRPIX1/2, always_fit), or
    the path of a solved frame (FITS, .wcs or dophot .ecsv) to take proj, PV2_n and
    CRPIX from. CRPIX is in full-frame pixels, as in cameras.ini. Raises ValueError."""
    return dict(_parse_camera_model(spec))
