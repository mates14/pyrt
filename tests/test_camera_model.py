"""--camera-model: a camera model for -K given on the command line instead of cameras.ini
(pyrt.utils.camera_config.parse_camera_model, CameraParams.inject)."""
from types import SimpleNamespace

import astropy.io.fits as fits
import pytest
from astropy.table import Table

from pyrt.utils.camera_config import CameraParams, parse_camera_model
from pyrt.utils.dophot_config import parse_arguments
from pyrt.core.refit_astrometry import _from_camera, _has_model


def test_inline():
    assert parse_camera_model('PV2_3=18.2, CRPIX1=779,CRPIX2=621') == \
        {'PV2_3': '18.2', 'CRPIX1': '779', 'CRPIX2': '621'}


def test_inline_case_proj_and_zpn_pv1():
    m = parse_camera_model('proj=azp,pv2_1=-0.97,crpix1=779,crpix2=621')
    assert m == {'proj': 'AZP', 'PV2_1': '-0.97', 'CRPIX1': '779', 'CRPIX2': '621'}
    # ZPN PV2_1 is always 1 and fixed by the fit: not part of the model
    assert 'PV2_1' not in parse_camera_model('PV2_1=1,PV2_3=18.2')


@pytest.mark.parametrize('spec', ['PV2_3', 'GAIN=1.5,PV2_3=18', 'PV2_3=abc', 'proj=XYZ,PV2_3=1',
                                  'proj=ZPN', 'no-such-file.fits'])
def test_inline_errors(spec):
    with pytest.raises(ValueError):
        parse_camera_model(spec)


def _solved_header(**extra):
    h = fits.Header()
    h['CTYPE1'], h['CTYPE2'] = 'RA---ZPN', 'DEC--ZPN'
    h['CRPIX1'], h['CRPIX2'] = 779.0, 621.0
    h['PV2_1'], h['PV2_3'] = 1.0, 18.2
    for k, v in extra.items():
        h[k] = v
    return h


def test_from_fits(tmp_path):
    f = tmp_path / 'solved.fits'
    fits.PrimaryHDU(header=_solved_header()).writeto(f)
    assert parse_camera_model(str(f)) == {'proj': 'ZPN', 'PV2_3': '18.2', 'CRPIX1': '779.0', 'CRPIX2': '621.0'}


def test_from_fits_crop_to_full_frame(tmp_path):
    # a 2x2-binned sub-frame starting at full-frame pixel 101: CRPIX goes back to full frame
    f = tmp_path / 'crop.fits'
    fits.PrimaryHDU(header=_solved_header(LTM1_1=0.5, LTM2_2=0.5, LTV1=-50.0, LTV2=-50.0)).writeto(f)
    m = parse_camera_model(str(f))
    # the inverse of refit_astrometry._crpix_for_crop: sub = (full - LTV)/LTM, full = sub*LTM + LTV
    assert float(m['CRPIX1']) == pytest.approx(779 * 0.5 - 50)
    from pyrt.core.refit_astrometry import _crpix_for_crop
    hdr = {'LTM1_1': 0.5, 'LTM2_2': 0.5, 'LTV1': -50.0, 'LTV2': -50.0}
    assert _crpix_for_crop(float(m['CRPIX1']), float(m['CRPIX2']), hdr) == pytest.approx((779, 621))


def test_from_ecsv_azp(tmp_path):
    f = tmp_path / 'solved.ecsv'
    t = Table({'X_IMAGE': [1.0]})
    t.meta.update({'CTYPE1': 'RA---AZP-SIP', 'CTYPE2': 'DEC--AZP-SIP', 'PV2_1': -0.972, 'PV2_2': 0.0,
                   'CRPIX1': 779.0, 'CRPIX2': 621.0})
    t.write(f, format='ascii.ecsv')
    m = parse_camera_model(str(f))
    assert m['proj'] == 'AZP' and float(m['PV2_1']) == -0.972 and float(m['PV2_2']) == 0.0


def test_inject_replaces_ini_model():
    cam = CameraParams('nonexistent-camera', None, None)
    cam.values.update({'PV2_3': '8.2', 'PV2_5': '450', 'CRPIX1': '1', 'CRPIX2': '2', 'gain': '0.81'})
    cam.inject({'PV2_3': '18.2', 'CRPIX1': '779', 'CRPIX2': '621'}, '--camera-model')
    assert 'PV2_5' not in cam.values                     # nothing of the ini model left over
    assert cam.get('PV2_3') == 18.2 and cam.get('CRPIX1') == 779
    assert cam.get('gain') == 0.81                       # non-model values stay
    assert cam.label == '--camera-model'


def test_from_camera_injects():
    cam = CameraParams('nonexistent-camera', None, None)
    assert not _has_model(cam)
    opts = SimpleNamespace(zpn_from_camera=True, camera_model='PV2_3=18.2,CRPIX1=779,CRPIX2=621')
    assert _from_camera(opts, cam)
    assert cam.get('PV2_3') == 18.2
    # without -K nothing is injected
    cam2 = CameraParams('nonexistent-camera', None, None)
    assert not _from_camera(SimpleNamespace(zpn_from_camera=False, camera_model='PV2_3=1'), cam2)
    assert not _has_model(cam2)


def test_dophot_option_implies_K(tmp_path):
    cfg = tmp_path / 'none.cfg'    # no user config
    a = parse_arguments(['-c', str(cfg), '--camera-model', 'PV2_3=18.2,CRPIX1=779,CRPIX2=621', 'f.ecsv'])
    assert a.zpn_from_camera and a.files == ['f.ecsv']
    assert not parse_arguments(['-c', str(cfg), 'f.ecsv']).zpn_from_camera


def test_dophot_option_rejects_bad_model(tmp_path):
    with pytest.raises(SystemExit):
        parse_arguments(['-c', str(tmp_path / 'none.cfg'), '--camera-model', 'GAIN=2', 'f.ecsv'])
