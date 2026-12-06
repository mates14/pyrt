"""Proper motion of catalogue stars: pmra is mu_alpha*cos(dec), the motion on the sky."""
import numpy as np
import pytest
from astropy.coordinates import SkyCoord
from astropy.table import Table
import astropy.units as u

from pyrt.utils.astrometry import apply_proper_motion
from pyrt.core.match_stars import apply_catalog_astrometric_corrections

MAS = 1 / 3.6e6     # deg
REF = 2457204.5     # 2015.5
JD = REF + 10 * 365.2425


@pytest.mark.parametrize('dec', [0.0, 58.9, 80.0])
@pytest.mark.parametrize('pmra, pmdec', [(100.0, 0.0), (0.0, 100.0), (-60.0, 80.0)])
def test_moves_by_the_proper_motion_on_the_sky(dec, pmra, pmdec):
    ra, de = apply_proper_motion(3.9, dec, pmra * MAS, pmdec * MAS, JD, REF)
    sep = SkyCoord(3.9 * u.deg, dec * u.deg).separation(SkyCoord(ra * u.deg, de * u.deg)).to(u.mas).value
    assert sep == pytest.approx(10 * np.hypot(pmra, pmdec), rel=1e-4)


def test_catalogue_correction():
    cat = Table({'radeg': [3.9, 3.9], 'decdeg': [58.9, 0.0],
                 'pmra': [-184.9 * MAS, 50 * MAS], 'pmdec': [10 * MAS, 0.0]}, meta={'astepoch': REF})
    out = apply_catalog_astrometric_corrections(cat.copy(), JD)
    for i in range(2):
        sep = SkyCoord(cat['radeg'][i] * u.deg, cat['decdeg'][i] * u.deg).separation(
            SkyCoord(out['radeg'][i] * u.deg, out['decdeg'][i] * u.deg)).to(u.mas).value
        assert sep == pytest.approx(10 * np.hypot(cat['pmra'][i], cat['pmdec'][i]) / MAS, rel=1e-4)
