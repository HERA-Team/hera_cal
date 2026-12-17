# -*- coding: utf-8 -*-
# Copyright 2019 the HERA Project
# Licensed under the MIT License

"""Unit tests for the hera_cal.apply_cal module."""

import pytest
import numpy as np
import os
import sys

from .. import io, noise
from ..data import DATA_PATH
from ..utils import split_pol
from ..apply_cal import apply_cal

pytestmark = pytest.mark.filterwarnings(
    "ignore:.*Using known values for HERA",
)


@pytest.mark.filterwarnings("ignore:It seems that the latitude and longitude are in radians")
@pytest.mark.filterwarnings("ignore:The default for the `center` keyword has changed")
class Test_Noise(object):

    def test_interleaved_noise_variance_estimate(self):
        const_test = noise.interleaved_noise_variance_estimate(np.ones((10, 10)))
        np.testing.assert_array_equal(const_test, 0)

        np.random.seed(21)
        gauss_test = np.mean(noise.interleaved_noise_variance_estimate(np.random.randn(1000, 1000)))
        np.testing.assert_almost_equal(gauss_test, 1, decimal=2)

        kernels = [('2x2 diff', [[1, -1], [-1, 1]]),
                   ('2D plus', [[0, 1, 0], [1, -4, 1], [0, 1, 0]]),
                   ('2D box', [[1, 1, 1], [1, -8, 1], [1, 1, 1]]),
                   ('2D hybrid', [[1, -2, 1], [-2, 4, -2], [1, -2, 1]]),
                   ('1D 2-term', [[1, -1]]),
                   ('1D 3-term', [[1, -2, 1]]),
                   ('1D 5-term', [[-1, 4, -6, 4, -1]]),
                   ('1D 7-term', [[2, -9, 18, -22, 18, -9, 2]])]
        for kname, kernel in kernels:
            gauss_test = np.mean(noise.interleaved_noise_variance_estimate(np.random.randn(1000, 1000), kernel=kernel))
            np.testing.assert_almost_equal(gauss_test, 1, decimal=2)

        with pytest.raises(AssertionError):
            noise.interleaved_noise_variance_estimate(np.random.randn(10, 10), kernel=[[.5, 1.0, .5]])
        with pytest.raises(AssertionError):
            noise.interleaved_noise_variance_estimate(np.random.randn(10, 10), kernel=[-1, 1])

    def test_infer_dt(self):
        times_by_bl = {(0, 0): [1., 2.], (0, 1): [1.5]}

        assert noise.infer_dt(times_by_bl, (0, 0)) == 1.0
        assert noise.infer_dt(times_by_bl, (0, 0, 'ee')) == 1.0
        assert noise.infer_dt(times_by_bl, (0, 1)) == 2.0
        assert noise.infer_dt(times_by_bl, (0, 1), 'ee') == 2.0

        times_by_bl = {(0, 0): [], (0, 1): [1.5]}
        assert noise.infer_dt(times_by_bl, (0, 0), default_dt=.1) == .1
        assert noise.infer_dt(times_by_bl, (0, 1), default_dt=.1) == .1
        with pytest.raises(ValueError):
            noise.infer_dt(times_by_bl, (0, 0))
        with pytest.raises(ValueError):
            noise.infer_dt(times_by_bl, (0, 1))

    def test_predict_noise_variance_from_autos(self):
        hd = io.HERAData(os.path.join(DATA_PATH, 'zen.2458098.43124.subband.uvh5'))
        data, flags, nsamples = hd.read()
        for k in data.keys():
            if k[0] != k[1]:
                sigmasq = noise.predict_noise_variance_from_autos(k, data)
                noise_var = noise.interleaved_noise_variance_estimate(data[k])
                np.testing.assert_array_equal(np.abs(np.mean(np.mean(noise_var, axis=0) / np.mean(sigmasq, axis=0)) - 1) <= .1, True)

                times = hd.times_by_bl[k[:2]]
                sigmasq2 = noise.predict_noise_variance_from_autos(k, data, df=(hd.freqs[1] - hd.freqs[0]), dt=((times[1] - times[0]) * 24. * 3600.))
                np.testing.assert_array_equal(sigmasq, sigmasq2)

                nsamples[k] *= 2
                sigmasq3 = noise.predict_noise_variance_from_autos(k, data, nsamples=nsamples)
                np.testing.assert_array_equal(sigmasq / 2.0, sigmasq3)

                sigmasq4 = noise.predict_noise_variance_from_autos(k, data, noise_excess=1.1)
                np.testing.assert_allclose(sigmasq4, 1.1 * sigmasq)

    def test_smooth_autos(self):
        rng = np.random.default_rng(0)
        freqs = 100e6 + np.arange(512) * 122070.3125
        truth = 50 * (freqs / 150e6)**-2.5 * (1 + .1 * np.sin(2 * np.pi * freqs * 50e-9))
        autos = {key: truth * (1 + .01 * rng.standard_normal((3, 512))) for key in [(0, 0, 'ee'), (1, 1, 'ee')]}
        flags = {key: np.zeros((3, 512), dtype=bool) for key in autos}
        flags[0, 0, 'ee'][:, 200:215] = True  # a gap,
        flags[0, 0, 'ee'][1, :20] = True  # an integration that starts late,
        flags[1, 1, 'ee'][1, np.arange(512) % 16 > 0] = True  # one with too few unflagged channels to fit,
        flags[1, 1, 'ee'][2] = True  # and one that is flagged entirely
        autos[0, 0, 'ee'][0, 300] = 0  # unusable without being flagged
        smoothed = noise.smooth_autos(autos, flags, freqs, smoothing_delay=100e-9)
        for key in autos:
            ok = ~flags[key] & (np.mean(~flags[key], axis=1, keepdims=True) > .1)
            np.testing.assert_allclose(smoothed[key][ok], np.broadcast_to(truth, (3, 512))[ok], rtol=.02)  # worst at the edges
            assert np.std(smoothed[key][ok] / np.broadcast_to(truth, (3, 512))[ok] - 1) < .004  # noise of .01 averaged down
        assert np.all(np.isnan(smoothed[0, 0, 'ee'][1, :20])) and np.all(np.isfinite(smoothed[0, 0, 'ee'][:, 200:215]))
        assert np.all(np.isnan(smoothed[1, 1, 'ee'][1:])) and np.isfinite(smoothed[0, 0, 'ee'][0, 300])
        # two bands fit separately give the same answer for a spectrum that is smooth across the split
        split = noise.smooth_autos(autos, flags, freqs, smoothing_delay=100e-9, band_split_freq=130e6)
        np.testing.assert_allclose(split[1, 1, 'ee'][0], smoothed[1, 1, 'ee'][0], rtol=.01)

    def test_correlator_noise_covariance(self):
        # HERA's SNAP correlator, the defaults
        cov = {kind: noise.correlator_noise_covariance(kind, max_lag=2) for kind in ['sum', 'diff', 'even', 'odd']}
        for kind, excess, rho1 in [('sum', 1.092629, 0.006265), ('diff', 1.019034, 0.003465), ('even', 1.055832, 0.004914)]:
            assert len(cov[kind]) == 3
            np.testing.assert_allclose(cov[kind][0], excess, atol=1e-6)
            np.testing.assert_allclose(cov[kind][1] / cov[kind][0], rho1, atol=1e-6)
            assert np.abs(cov[kind][2]) < 1e-7
        np.testing.assert_allclose(cov['even'], cov['odd'])

        # the interleave changes diffs, but not sums
        for spectra_per_interleave in [1, 4]:
            np.testing.assert_allclose(noise.correlator_noise_covariance('sum', spectra_per_interleave=spectra_per_interleave),
                                       cov['sum'][:2])
        diff_excess = [noise.correlator_noise_covariance('diff', spectra_per_interleave=b)[0] for b in [1, 2, 4, 8]]
        np.testing.assert_allclose(diff_excess, [0.9568, 1.0190, 1.0558, 1.0742], atol=1e-4)

        # a plain FFT with a rectangular window and no channel sum is exactly the radiometer equation
        for kind in ['sum', 'diff', 'even', 'odd']:
            plain_fft = noise.correlator_noise_covariance(kind, n_taps=1, window='boxcar', fwidth=0, n_fft=64, fine_channels_summed=1)
            np.testing.assert_allclose(plain_fft, [1, 0], atol=1e-12)

        with pytest.raises(ValueError):
            noise.correlator_noise_covariance('even-odd')

    def test_per_antenna_noise_std(self):
        infile = os.path.join(DATA_PATH, 'zen.2458098.43124.downsample.uvh5')
        hd = io.HERAData(infile)
        data, _, _ = hd.read()
        n = noise.per_antenna_noise_std(data)
        for bl in data.keys():
            if (bl[0] == bl[1]) and (split_pol(bl[2])[0] == split_pol(bl[2])[1]):
                assert bl in n
                assert n[bl].shape == data[bl].shape
                np.testing.assert_array_equal(n[bl].imag, 0.0)
            else:
                assert bl not in n

    def test_write_per_antenna_noise_std_from_autos(self):
        infile = os.path.join(DATA_PATH, 'zen.2458098.43124.downsample.uvh5')
        calfile = os.path.join(DATA_PATH, 'test_input/zen.2458098.43124.downsample.omni.calfits')
        outfile = os.path.join(DATA_PATH, 'test_output/noise.uvh5')
        noise.write_per_antenna_noise_std_from_autos(infile, outfile, calfile=calfile, add_to_history='testing', clobber=True)

        hd = io.HERAData(outfile)
        assert 'testing' in hd.history.replace('\n', '').replace(' ', '')
        assert 'Thisfilewasproducedbythefunction' in hd.history.replace('\n', '').replace(' ', '')
        n, f, _ = hd.read()
        hc = io.HERACal(calfile)
        g, gf, _, _ = hc.read()
        for bl in n.keys():
            assert bl[0] == bl[1]
            assert split_pol(bl[2])[0] == split_pol(bl[2])[1]
            np.testing.assert_array_equal(n[bl].imag, 0.0)
            np.testing.assert_array_equal(f[bl], gf[bl[0], split_pol(bl[2])[0]])
        os.remove(outfile)

    def test_noise_std_argparser(self):
        sys.argv = [sys.argv[0], 'a', 'b', '--calfile', 'd']
        a = noise.noise_std_argparser()
        args = a.parse_args()
        assert args.infile == 'a'
        assert args.outfile == 'b'
        assert args.calfile == ['d']
