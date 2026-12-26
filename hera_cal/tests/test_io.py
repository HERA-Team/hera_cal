# -*- coding: utf-8 -*-
# Copyright 2019 the HERA Project
# Licensed under the MIT License

'''Tests for io.py'''

import pytest
import numpy as np
import os
import warnings
import shutil
import copy
from collections import OrderedDict as odict
import pyuvdata
from pyuvdata import UVCal, UVData, UVFlag
from pyuvdata.utils import parse_polstr, parse_jpolstr
import glob
import sys
from .mock_uvdata import create_mock_hera_obs
from tempfile import TemporaryDirectory
from pyuvdata.uvdata import FastUVH5Meta

from .. import io
from ..io import HERACal, HERAData
from ..datacontainer import DataContainer
from ..utils import polnum2str, polstr2num, jnum2str, jstr2num, reverse_bl, split_bl
from ..data import DATA_PATH
from hera_qm.data import DATA_PATH as QM_DATA_PATH

pytestmark = pytest.mark.filterwarnings(
    "ignore:.*Using known values for HERA",
    "ignore:The uvw_array does not match",
)


class Test_HERACal:
    def setup_method(self):
        self.fname_xx = os.path.join(DATA_PATH, "test_input/zen.2457698.40355.xx.HH.uvc.omni.calfits")
        self.fname_yy = os.path.join(DATA_PATH, "test_input/zen.2457698.40355.yy.HH.uvc.omni.calfits")
        self.fname_2pol = os.path.join(DATA_PATH, "test_input/zen.2457698.40355.HH.omni.calfits")
        self.fname = os.path.join(DATA_PATH, "test_input/zen.2457698.40355.HH.uvcA.omni.calfits")
        self.fname_t0 = os.path.join(DATA_PATH, 'test_input/zen.2458101.44615.xx.HH.uv.abs.calfits_54x_only')
        self.fname_t1 = os.path.join(DATA_PATH, 'test_input/zen.2458101.45361.xx.HH.uv.abs.calfits_54x_only')
        self.fname_t2 = os.path.join(DATA_PATH, 'test_input/zen.2458101.46106.xx.HH.uv.abs.calfits_54x_only')

    def test_init(self):
        hc = HERACal(self.fname_xx)
        assert hc.filepaths == [self.fname_xx]
        hc = HERACal([self.fname_xx, self.fname_yy])
        assert hc.filepaths == [self.fname_xx, self.fname_yy]
        hc = HERACal((self.fname_xx, self.fname_yy))
        assert hc.filepaths == [self.fname_xx, self.fname_yy]
        with pytest.raises(TypeError):
            hc = HERACal([0, 1])
        with pytest.raises(ValueError):
            hc = HERACal(None)

    def test_read(self):
        # test one file with both polarizations and a non-None total quality array
        hc = HERACal(self.fname)
        gains, flags, quals, total_qual = hc.read()
        uvc = UVCal()
        uvc.read_calfits(self.fname)
        np.testing.assert_array_equal(uvc.gain_array[0, :, :, 0].T, gains[9, parse_jpolstr('jxx', x_orientation=hc.telescope.get_x_orientation_from_feeds())])
        np.testing.assert_array_equal(uvc.flag_array[0, :, :, 0].T, flags[9, parse_jpolstr('jxx', x_orientation=hc.telescope.get_x_orientation_from_feeds())])
        np.testing.assert_array_equal(uvc.quality_array[0, :, :, 0].T, quals[9, parse_jpolstr('jxx', x_orientation=hc.telescope.get_x_orientation_from_feeds())])
        np.testing.assert_array_equal(uvc.total_quality_array[:, :, 0].T, total_qual[parse_jpolstr('jxx', x_orientation=hc.telescope.get_x_orientation_from_feeds())])
        np.testing.assert_array_equal(np.unique(uvc.freq_array), hc.freqs)
        np.testing.assert_array_equal(np.unique(uvc.time_array), hc.times)
        assert hc.pols == [parse_jpolstr('jxx', x_orientation=hc.telescope.get_x_orientation_from_feeds()), parse_jpolstr('jyy', x_orientation=hc.telescope.get_x_orientation_from_feeds())]
        assert set([ant[0] for ant in hc.ants]) == set(uvc.ant_array)

        # test list loading
        hc = HERACal([self.fname_xx, self.fname_yy])
        gains, flags, quals, total_qual = hc.read()
        assert len(gains.keys()) == 36
        assert len(flags.keys()) == 36
        assert len(quals.keys()) == 36
        assert hc.freqs.shape == (1024,)
        assert hc.times.shape == (3,)
        assert sorted(hc.pols) == [parse_jpolstr('jxx', x_orientation=hc.telescope.get_x_orientation_from_feeds()), parse_jpolstr('jyy', x_orientation=hc.telescope.get_x_orientation_from_feeds())]

    def test_read_select(self):
        # test read multiple files and select times
        hc = io.HERACal([self.fname_t0, self.fname_t1, self.fname_t2])
        g, _, _, _ = hc.read()
        g2, _, _, _ = hc.read(times=hc.times[30:90])
        np.testing.assert_array_equal(g2[54, 'Jee'], g[54, 'Jee'][30:90, :])

        # test read multiple files and select freqs/chans
        hc = io.HERACal([self.fname_t0, self.fname_t1, self.fname_t2])
        g, _, _, _ = hc.read()
        g2, _, _, _ = hc.read(frequencies=hc.freqs[0:100])
        g3, _, _, _ = hc.read(freq_chans=np.arange(100))
        np.testing.assert_array_equal(g2[54, 'Jee'], g[54, 'Jee'][:, 0:100])
        np.testing.assert_array_equal(g3[54, 'Jee'], g[54, 'Jee'][:, 0:100])

        # test select on antenna numbers
        hc = io.HERACal([self.fname_xx, self.fname_yy])
        g, _, _, _ = hc.read(antenna_nums=[9, 10])
        hc2 = io.HERACal(self.fname_2pol)
        g2, _, _, _ = hc2.read(antenna_nums=[9, 10])
        for k in g2:
            assert k[0] in [9, 10]
            np.testing.assert_array_equal(g[k], g2[k])

        # test select on pols
        hc = io.HERACal(self.fname_xx)
        g, _, _, _ = hc.read()
        hc2 = io.HERACal(self.fname_2pol)
        g2, _, _, _ = hc2.read(pols=['Jee'])
        for k in g2:
            np.testing.assert_array_equal(g[k], g2[k])

    @pytest.mark.parametrize("inplace", [True, False])
    def test_select_then_update(self, inplace):
        hc = HERACal(self.fname_2pol)
        hc.read()
        ant, pol = hc.ants[-1]
        original_ants = hc.ants.copy()
        result = hc.select(antenna_nums=[ant], jones=[hc.jones_array[-1]],
                           freq_chans=[1, 2], times=hc.times[:2], inplace=inplace)
        if inplace:
            assert result is None
            result = hc
        else:
            assert hc.ants == original_ants

        assert result.ants == [(ant, pol)]
        assert result.pols == [pol]
        np.testing.assert_array_equal(result.times, result.time_array)
        np.testing.assert_array_equal(result.freqs, result.freq_array)
        marker = np.array([[1j, 2j], [3j, 4j]])
        result.update(gains={(ant, pol): marker})
        np.testing.assert_array_equal(result.gain_array[0, :, :, 0], marker.T)

    def test_update_after_reorder(self):
        hc = HERACal(self.fname)
        gains, flags, quals, total = hc.read()
        key = hc.ants[0]
        pol = key[1]
        hc.reorder_antennas(order=np.arange(hc.Nants_data)[::-1])
        hc.reorder_jones(order=np.array([1, 0]))

        marker = np.full_like(gains[key], 4 - 11j)
        hc.update(gains={key: marker}, flags={key: ~flags[key]},
                  quals={key: quals[key] + 1}, total_qual={pol: total[pol] + 2})
        np.testing.assert_array_equal(hc.gain_array[-1, :, :, -1], marker.T)
        np.testing.assert_array_equal(hc.flag_array[-1, :, :, -1], ~flags[key].T)
        np.testing.assert_array_equal(hc.quality_array[-1, :, :, -1], quals[key].T + 1)
        np.testing.assert_array_equal(hc.total_quality_array[:, :, -1], total[pol].T + 2)
        assert hc.ants[-1] == key

    def test_update(self):
        hc = io.HERACal(self.fname)
        g, f, q, tq = hc.read()
        for ant in hc.ants:
            g[ant] *= (2.0 + 1.0j)
            f[ant] = np.logical_not(f[ant])
            q[ant] += 1
        for pol in hc.pols:
            tq[pol] += 2
        hc.update(gains=g, flags=f, quals=q, total_qual=tq)
        g2, f2, q2, tq2 = hc.build_calcontainers()
        for ant in hc.ants:
            np.testing.assert_array_almost_equal(g[ant], g2[ant])
            np.testing.assert_array_equal(f[ant], f2[ant])
            np.testing.assert_array_equal(q[ant], q2[ant])
        for pol in hc.pols:
            np.testing.assert_array_equal(tq[pol], tq2[pol])

        # test with slicing
        hc = io.HERACal(self.fname)
        g, f, q, tq = hc.read()
        g0, f0, q0, tq0 = hc.read()
        is_updated = np.zeros((hc.Ntimes, hc.Nfreqs), dtype=bool)
        is_updated[slice(0, 11), slice(500, 600)] = True
        for ant in hc.ants:
            g[ant] = g[ant][slice(0, 1), slice(500, 600)]
            f[ant] = f[ant][slice(0, 1), slice(500, 600)]
            q[ant] = q[ant][slice(0, 1), slice(500, 600)]
            g[ant] *= (2.0 + 1.0j)
            f[ant] = np.logical_not(f[ant])
            q[ant] += 1
        for pol in hc.pols:
            tq[pol] = tq[pol][slice(0, 1), slice(500, 600)]
            tq[pol] += 2

        hc.update(gains=g, flags=f, quals=q, total_qual=tq, tSlice=slice(0, 1), fSlice=slice(500, 600))
        g2, f2, q2, tq2 = hc.build_calcontainers()
        for ant in hc.ants:
            np.testing.assert_array_almost_equal(g[ant].flatten(), g2[ant][is_updated])
            np.testing.assert_array_equal(f[ant].flatten(), f2[ant][is_updated])
            np.testing.assert_array_equal(q[ant].flatten(), q2[ant][is_updated])
            np.testing.assert_array_almost_equal(g0[ant][~is_updated], g2[ant][~is_updated])
            np.testing.assert_array_equal(f0[ant][~is_updated], f2[ant][~is_updated])
            np.testing.assert_array_equal(q0[ant][~is_updated], q2[ant][~is_updated])
        for pol in hc.pols:
            np.testing.assert_array_equal(tq[pol].flatten(), tq2[pol][is_updated])
            np.testing.assert_array_equal(tq0[pol][~is_updated], tq2[pol][~is_updated])

    def test_write(self):
        hc = HERACal(self.fname)
        gains, flags, quals, total_qual = hc.read()
        for key in gains.keys():
            gains[key] *= 2.0 + 1.0j
            flags[key] = np.logical_not(flags[key])
            quals[key] *= 2.0
        for key in total_qual.keys():
            total_qual[key] *= 2
        # remove total quality array to test handling absence.
        hc.total_quality_array = None
        hc.update(gains=gains, flags=flags, quals=quals, total_qual=total_qual)
        hc.write_calfits('test.calfits', clobber=True)

        gains_in, flags_in, quals_in, total_qual_in = hc.read()
        hc2 = HERACal('test.calfits')
        gains_out, flags_out, quals_out, total_qual_out = hc2.read()
        for key in gains_in.keys():
            np.testing.assert_array_equal(gains_in[key] * (2.0 + 1.0j), gains_out[key])
            np.testing.assert_array_equal(np.logical_not(flags_in[key]), flags_out[key])
            np.testing.assert_array_equal(quals_in[key] * (2.0), quals_out[key])
        for key in total_qual.keys():
            np.testing.assert_array_equal(total_qual_in[key] * (2.0), total_qual_out[key])

        os.remove('test.calfits')


@pytest.mark.filterwarnings("ignore:It seems that the latitude and longitude are in radians")
@pytest.mark.filterwarnings("ignore:The default for the `center` keyword has changed")
@pytest.mark.filterwarnings("ignore:Mean of empty slice")
@pytest.mark.filterwarnings("ignore:invalid value encountered in double_scalars")
class Test_HERAData(object):
    def setup_method(self):
        self.uvh5_1 = os.path.join(DATA_PATH, "zen.2458116.61019.xx.HH.XRS_downselected.uvh5")
        self.uvh5_2 = os.path.join(DATA_PATH, "zen.2458116.61765.xx.HH.XRS_downselected.uvh5")
        self.uvh5_bda = os.path.join(DATA_PATH, "zen.2459122.30030.sum.bda.downsampled.uvh5")
        self.miriad_1 = os.path.join(DATA_PATH, "zen.2458043.12552.xx.HH.uvORA")
        self.miriad_2 = os.path.join(DATA_PATH, "zen.2458043.13298.xx.HH.uvORA")
        self.uvfits = os.path.join(DATA_PATH, 'zen.2458043.12552.xx.HH.uvA.vis.uvfits')
        self.four_pol = [os.path.join(DATA_PATH, 'zen.2457698.40355.{}.HH.uvcA'.format(pol))
                         for pol in ['xx', 'yy', 'xy', 'yx']]

    def test_init(self):
        # single uvh5 file
        hd = HERAData(self.uvh5_1)
        assert hd.filepaths == [self.uvh5_1]
        assert not hd.upsample
        assert not hd.downsample
        for meta in hd.HERAData_metas:
            assert getattr(hd, meta) is not None
        assert len(hd.freqs) == 1024
        assert len(hd.bls) == 3
        assert len(hd.times) == 60
        assert len(hd.lsts) == 60
        assert hd._writers == {}

        # multiple uvh5 files
        files = [self.uvh5_1, self.uvh5_2]
        hd = HERAData(files)
        individual_hds = {files[0]: HERAData(files[0]), files[1]: HERAData(files[1])}
        assert hd.filepaths == files
        for meta in hd.HERAData_metas:
            assert getattr(hd, meta) is not None
        for f in files:
            assert len(hd.freqs[f]) == 1024
            np.testing.assert_array_equal(hd.freqs[f], individual_hds[f].freqs)
            assert len(hd.bls[f]) == 3
            np.testing.assert_array_equal(hd.bls[f], individual_hds[f].bls)
            assert len(hd.times[f]) == 60
            np.testing.assert_array_equal(hd.times[f], individual_hds[f].times)
            assert len(hd.lsts[f]) == 60
            np.testing.assert_array_equal(hd.lsts[f], individual_hds[f].lsts)
        assert not hasattr(hd, '_writers')

        # miriad
        hd = HERAData(self.miriad_1, filetype='miriad')
        assert hd.filepaths == [self.miriad_1]
        for meta in hd.HERAData_metas:
            assert getattr(hd, meta) is None

        # uvfits
        hd = HERAData(self.uvfits, filetype='uvfits')
        assert hd.filepaths == [self.uvfits]
        for meta in hd.HERAData_metas:
            assert getattr(hd, meta) is not None

        # bda upsample/downsample
        hd = HERAData(self.uvh5_bda, upsample=True)
        assert hd.upsample
        assert not hd.downsample
        assert hd.shortest_integration == pytest.approx(9.66367642)
        hd = HERAData(self.uvh5_bda, downsample=True)
        assert not hd.upsample
        assert hd.downsample
        assert hd.longest_integration == pytest.approx(77.30941133)

        # test errors
        with pytest.raises(TypeError):
            hd = HERAData([1, 2])
        with pytest.raises(ValueError):
            hd = HERAData(None)
        with pytest.raises(NotImplementedError):
            hd = HERAData(self.uvh5_1, filetype='not a real type')
        with pytest.raises(IOError):
            hd = HERAData('fake path')
        with pytest.raises(ValueError):
            hd = HERAData(self.uvh5_bda, upsample=True, downsample=True)

    def test_add(self):
        hd = HERAData(self.uvh5_1)
        hd.read()

        # test add
        hd2 = copy.deepcopy(hd)
        hd2.polarization_array[0] = -6
        hd3 = hd + hd2
        assert len(hd3._polnum_indices) == 2

    def test_select(self):
        hd = HERAData(self.uvh5_1)
        hd.read()
        hd2 = copy.deepcopy(hd)
        hd2.polarization_array[0] = -6
        hd += hd2

        # blt select
        d1 = hd.get_data(53, 54, 'xx')
        hd.select(bls=[(53, 54)])
        assert len(hd._blt_slices) == 1
        d2 = hd.get_data(53, 54, 'xx')
        np.testing.assert_array_almost_equal(d1, d2)
        hd.select(times=np.unique(hd.time_array)[-5:])
        d3 = hd.get_data(53, 54, 'xx')
        np.testing.assert_array_almost_equal(d2[-5:], d3)

        # pol select
        hd.select(polarizations=['yy'])
        assert len(hd._polnum_indices) == 1

    def test_reset(self):
        hd = HERAData(self.uvh5_1)
        hd.read()
        hd.reset()
        assert hd.data_array is None
        assert hd.flag_array is None
        assert hd.nsample_array is None
        assert hd.filepaths == [self.uvh5_1]
        for meta in hd.HERAData_metas:
            assert getattr(hd, meta) is not None
        assert len(hd.freqs) == 1024
        assert len(hd.bls) == 3
        assert len(hd.times) == 60
        assert len(hd.lsts) == 60
        assert hd._writers == {}

    def test_get_metadata_dict(self):
        hd = HERAData(self.uvh5_1)
        metas = hd.get_metadata_dict()
        for meta in hd.HERAData_metas:
            assert meta in metas
        assert len(metas['freqs']) == 1024
        assert len(metas['bls']) == 3
        assert len(metas['times']) == 60
        assert len(metas['lsts']) == 60
        np.testing.assert_array_equal(metas['times'], np.unique(list(metas['times_by_bl'].values())))
        np.testing.assert_array_equal(metas['lsts'], np.unique(list(metas['lsts_by_bl'].values())))

    def test_determine_blt_slicing(self):
        hd = HERAData(self.uvh5_1)
        for s in hd._blt_slices.values():
            assert isinstance(s, slice)
        for bl, s in hd._blt_slices.items():
            np.testing.assert_array_equal(np.arange(180)[np.logical_and(hd.ant_1_array == bl[0],
                                                                        hd.ant_2_array == bl[1])], np.arange(180)[s])
        # test check for non-regular spacing
        with pytest.raises(NotImplementedError):
            hd.select(blt_inds=[0, 1, 3, 5, 23, 48])
            hd._determine_blt_slicing()

    def test_determine_pol_indexing(self):
        hd = HERAData(self.uvh5_1)
        assert hd._polnum_indices == {-5: 0}
        hd = HERAData(self.four_pol, filetype='miriad')
        hd.read(bls=[(53, 53)], axis='polarization')
        assert hd._polnum_indices == {-8: 3, -7: 2, -6: 1, -5: 0}

    def test_get_slice(self):
        hd = HERAData(self.uvh5_1)
        hd.read()
        for bl in hd.bls:
            np.testing.assert_array_equal(hd._get_slice(hd.data_array, bl), hd.get_data(bl))
        np.testing.assert_array_equal(hd._get_slice(hd.data_array, (54, 53, 'EE')),
                                      hd.get_data((54, 53, 'EE')))
        np.testing.assert_array_equal(hd._get_slice(hd.data_array, (53, 54))[parse_polstr('XX', x_orientation=hd.telescope.get_x_orientation_from_feeds())],
                                      hd.get_data((53, 54, 'EE')))
        np.testing.assert_array_equal(hd._get_slice(hd.data_array, 'EE')[(53, 54)],
                                      hd.get_data((53, 54, 'EE')))
        with pytest.raises(KeyError):
            hd._get_slice(hd.data_array, (1, 2, 3, 4))

        hd = HERAData(self.four_pol, filetype='miriad')
        d, f, n = hd.read(bls=[(80, 81)])
        for p in d.pols():
            np.testing.assert_array_almost_equal(hd._get_slice(hd.data_array, (80, 81, p)),
                                                 hd.get_data((80, 81, p)))
            np.testing.assert_array_almost_equal(hd._get_slice(hd.data_array, (81, 80, p)),
                                                 hd.get_data((81, 80, p)))

    def test_set_slice(self):
        hd = HERAData(self.uvh5_1)
        hd.read()
        np.random.seed(21)

        for bl in hd.bls:
            new_vis = np.random.randn(60, 1024) + np.random.randn(60, 1024) * 1.0j
            hd._set_slice(hd.data_array, bl, new_vis)
            np.testing.assert_array_almost_equal(new_vis, hd.get_data(bl))

        new_vis = np.random.randn(60, 1024) + np.random.randn(60, 1024) * 1.0j
        hd._set_slice(hd.data_array, (54, 53, 'xx'), new_vis)
        np.testing.assert_array_almost_equal(np.conj(new_vis), hd.get_data((53, 54, 'xx')))

        new_vis = np.random.randn(60, 1024) + np.random.randn(60, 1024) * 1.0j
        hd._set_slice(hd.data_array, (53, 54), {'xx': new_vis})
        np.testing.assert_array_almost_equal(new_vis, hd.get_data((53, 54, 'xx')))

        new_vis = np.random.randn(60, 1024) + np.random.randn(60, 1024) * 1.0j
        to_set = {(53, 54): new_vis, (54, 54): 2 * new_vis, (53, 53): 3 * new_vis}
        hd._set_slice(hd.data_array, 'XX', to_set)
        np.testing.assert_array_almost_equal(new_vis, hd.get_data((53, 54, 'xx')))

        with pytest.raises(KeyError):
            hd._set_slice(hd.data_array, (1, 2, 3, 4), None)

    def test_build_datacontainers(self):
        hd = HERAData(self.uvh5_1)
        d, f, n = hd.read()
        for bl in hd.bls:
            np.testing.assert_array_almost_equal(d[bl], hd.get_data(bl))
            np.testing.assert_array_almost_equal(f[bl], hd.get_flags(bl))
            np.testing.assert_array_almost_equal(n[bl], hd.get_nsamples(bl))
        for dc in [d, f, n]:
            assert isinstance(dc, DataContainer)
            for k in dc.antpos.keys():
                assert np.all(dc.antpos[k] == hd.antpos[k])
            assert len(dc.antpos) == 52
            assert len(hd.antpos) == 52
            for k in dc.data_antpos.keys():
                assert np.all(dc.data_antpos[k] == hd.data_antpos[k])
            assert len(dc.data_antpos) == 2
            assert len(hd.data_antpos) == 2
            assert np.all(dc.freqs == hd.freqs)
            assert np.all(dc.times == hd.times)
            assert np.all(dc.lsts == hd.lsts)
            for k in dc.times_by_bl.keys():
                assert np.all(dc.times_by_bl[k] == hd.times_by_bl[k])
                assert np.all(dc.times_by_bl[k] == dc.times_by_bl[(k[1], k[0])])
                assert np.all(dc.lsts_by_bl[k] == hd.lsts_by_bl[k])
                assert np.all(dc.lsts_by_bl[k] == dc.lsts_by_bl[(k[1], k[0])])

    def test_write_read_filter_cache_scratch(self):
        # most of write_filter_cache_scratch and all of read_filter_cache_scratch are covered in
        # test_delay_filter.test_load_dayenu_filter_and_write()
        # This test covers a few odds and ends that are not covered.
        # The case not covered is writing a filter cache with no skip_keys
        # or filter directory.
        io.write_filter_cache_scratch(filter_cache={'crazy': 'universe'})
        # make sure file (and only one file) was written.
        assert len(glob.glob(os.getcwd() + '/*.filter_cache')) == 1
        # make sure read works and read cache is identical to written cache.
        cache = io.read_filter_cache_scratch(os.getcwd())
        assert cache['crazy'] == 'universe'
        assert len(cache) == 1
        # now cleanup cache files.
        cleanup = glob.glob(os.getcwd() + '/*.filter_cache')
        for file in cleanup:
            os.remove(file)

    @pytest.mark.filterwarnings("ignore:miriad does not support partial loading")
    @pytest.mark.filterwarnings("ignore:Polarization xy is not present")
    def test_read(self):
        # uvh5
        hd = HERAData(self.uvh5_1)
        d, f, n = hd.read(bls=(53, 54, 'xx'), frequencies=hd.freqs[0:100], times=hd.times[0:10])
        assert hd.last_read_kwargs['bls'] == (53, 54, parse_polstr('XX'))
        assert hd.last_read_kwargs['polarizations'] is None
        for dc in [d, f, n]:
            assert len(dc) == 1
            assert list(dc.keys()) == [(53, 54, parse_polstr('XX', x_orientation=hd.telescope.get_x_orientation_from_feeds()))]
            assert dc[53, 54, 'ee'].shape == (10, 100)
        with pytest.raises(ValueError):
            d, f, n = hd.read(polarizations=['xy'])

        # assert return data = False
        o = hd.read(bls=[(53, 53), (53, 54)], return_data=False)
        assert o is None

        # assert __getitem__ isn't a read when key exists
        o = hd[(53, 53, 'ee')]
        assert len(hd._blt_slices) == 2

        # assert __getitem__ is a read when key does not exist
        o = hd[(54, 54, 'ee')]
        assert len(hd._blt_slices) == 1

        # test read with extra UVData kwargs
        hd = HERAData(self.uvh5_1)
        d, f, n = hd.read(bls=hd.bls[:2], frequencies=hd.freqs[:100], multidim_index=True)
        k = list(d.keys())[0]
        assert len(d) == 2
        assert d[k].shape == (hd.Ntimes, 100)

        # test read list
        hd = HERAData([self.uvh5_1, self.uvh5_2])
        d, f, n = hd.read(axis='blt')
        for dc in [d, f, n]:
            assert len(dc) == 3
            assert len(dc.times) == 120
            assert len(dc.lsts) == 120
            assert len(dc.freqs) == 1024
            for i in [53, 54]:
                for j in [53, 54]:
                    assert (i, j, 'ee') in dc
            for bl in dc:
                assert dc[bl].shape == (120, 1024)

        # miriad
        hd = HERAData(self.miriad_1, filetype='miriad')
        d, f, n = hd.read()
        hd = HERAData(self.miriad_1, filetype='miriad')
        d, f, n = hd.read(bls=(52, 53), polarizations=['XX'], frequencies=d.freqs[0:30], times=d.times[0:10])
        assert hd.last_read_kwargs['polarizations'] == ['XX']
        for dc in [d, f, n]:
            assert len(dc) == 1
            assert list(dc.keys()) == [(52, 53, parse_polstr('XX', x_orientation=hd.telescope.get_x_orientation_from_feeds()))]
            assert dc[52, 53, 'ee'].shape == (10, 30)
        with pytest.raises(NotImplementedError):
            d, f, n = hd.read(read_data=False)

        # uvfits
        hd = HERAData(self.uvfits, filetype='uvfits')
        hd.read(read_data=False)
        ant_pairs = hd.get_antpairs()
        d, f, n = hd.read(bls=(ant_pairs[0][0], ant_pairs[0][1], 'xx'), freq_chans=list(range(10)))
        assert hd.last_read_kwargs['freq_chans'] == list(range(10))
        for dc in [d, f, n]:
            assert len(dc) == 1
            assert list(dc.keys()) == [
                (ant_pairs[0][0], ant_pairs[0][1], parse_polstr('XX', x_orientation=hd.telescope.get_x_orientation_from_feeds()))
            ]
            assert dc[ant_pairs[0][0], ant_pairs[0][1], 'ee'].shape == (60, 10)

    def test_read_bda(self):
        # no upsampling or downsampling
        hd = HERAData(self.uvh5_bda)
        assert np.max(hd.integration_time) == pytest.approx(77.30941133)
        assert np.min(hd.integration_time) == pytest.approx(9.66367642)
        assert len(np.unique(hd.time_array)) > 8
        assert len(hd.times) == 8
        assert len(hd.times_by_bl[117, 118]) == 1
        assert len(hd.times_by_bl[104, 117]) == 8
        d, f, n = hd.read()
        assert len(d.times_by_bl[117, 118]) == 1
        assert len(d.times_by_bl[104, 117]) == 8

    def test_read_bda_upsample(self):
        # show that upsampling works properly even with partial i/o
        hd = HERAData(self.uvh5_bda, upsample=True)
        assert len(hd.times_by_bl[117, 118]) == 8
        d, f, n = hd.read(bls=[(117, 118, 'ee')])
        assert d[(117, 118, 'ee')].shape == (8, len(hd.freqs))
        np.testing.assert_array_almost_equal(hd.integration_time, 9.66367642)
        np.testing.assert_array_almost_equal(np.diff(d.times), 9.66367642 / 24 / 3600)
        assert len(d.times_by_bl[117, 118]) == 8
        np.testing.assert_array_almost_equal(np.diff(d.times_by_bl[117, 118]), 9.66367642 / 24 / 3600)

    def test_read_bda_downsample(self):
        # show that downsampling works properly even with partial i/o
        hd = HERAData(self.uvh5_bda, downsample=True)
        assert len(hd.times_by_bl[104, 117]) == 1
        d, f, n = hd.read(bls=[(104, 117, 'ee')])
        assert d[(104, 117, 'ee')].shape == (1, len(hd.freqs))
        np.testing.assert_array_almost_equal(hd.integration_time, 77.30941133)
        np.testing.assert_array_almost_equal(np.diff(d.times), 77.30941133 / 24 / 3600)
        assert len(d.times_by_bl[104, 117]) == 1
        np.testing.assert_array_almost_equal(np.diff(d.times_by_bl[104, 117]), 77.30941133 / 24 / 3600)

    def test_getitem(self):
        hd = HERAData(self.uvh5_1)
        hd.read()
        for bl in hd.bls:
            np.testing.assert_array_almost_equal(hd[bl], hd.get_data(bl))

    def test_update(self):
        hd = HERAData(self.uvh5_1)
        d, f, n = hd.read()
        for bl in hd.bls:
            d[bl] *= (2.0 + 1.0j)
            f[bl] = np.logical_not(f[bl])
            n[bl] += 1
        hd.update(data=d, flags=f, nsamples=n)
        d2, f2, n2 = hd.build_datacontainers()
        for bl in hd.bls:
            np.testing.assert_array_almost_equal(d[bl], d2[bl])
            np.testing.assert_array_equal(f[bl], f2[bl])
            np.testing.assert_array_equal(n[bl], n2[bl])

        # test with slicing
        hd = HERAData(self.uvh5_1)
        d0, f0, n0 = hd.read()
        d, f, n = hd.read()
        is_updated = np.zeros((hd.Ntimes, hd.Nfreqs), dtype=bool)
        is_updated[slice(3, 10), slice(500, 600)] = True
        for bl in hd.bls:
            d[bl] = d[bl][slice(3, 10), slice(500, 600)]
            f[bl] = f[bl][slice(3, 10), slice(500, 600)]
            n[bl] = n[bl][slice(3, 10), slice(500, 600)]
            d[bl] *= (2.0 + 1.0j)
            f[bl] = np.logical_not(f[bl])
            n[bl] += 1
        hd.update(data=d, flags=f, nsamples=n, tSlice=slice(3, 10), fSlice=slice(500, 600))
        d2, f2, n2 = hd.build_datacontainers()
        for bl in hd.bls:
            np.testing.assert_array_almost_equal(d[bl].flatten(), d2[bl][is_updated])
            np.testing.assert_array_equal(f[bl].flatten(), f2[bl][is_updated])
            np.testing.assert_array_equal(n[bl].flatten(), n2[bl][is_updated])
            np.testing.assert_array_almost_equal(d0[bl][~is_updated], d2[bl][~is_updated])
            np.testing.assert_array_equal(f0[bl][~is_updated], f2[bl][~is_updated])
            np.testing.assert_array_equal(n0[bl][~is_updated], n2[bl][~is_updated])

        # test 4pol update when you have baselines of the form (1, 1, 'en') but are missing (1, 1, 'ne') from d.keys()
        # (which is especially the case when using a RedDataContainer)
        hd = HERAData(self.four_pol, filetype='miriad')
        d, f, n = hd.read()
        hd.empty_arrays()
        d2, f2, n2 = hd.build_datacontainers()
        for bl in list(d.keys()):
            if bl[0] == bl[1] and bl[2] == 'en':
                np.testing.assert_array_equal(d2[bl], 0)
                del d[bl]
        hd.update(data=d)
        d3, f3, n3 = hd.build_datacontainers()
        for bl in d:
            if bl[0] == bl[1] and bl[2] == 'en':
                np.testing.assert_array_equal(d3[bl], d3[(bl[0], bl[1], 'ne')].conj())

    def test_partial_write(self):
        hd = HERAData(self.uvh5_1)
        assert hd._writers == {}
        d, f, n = hd.read(bls=hd.bls[0])
        assert hd.last_read_kwargs['bls'] == (53, 53, parse_polstr('XX', x_orientation=hd.telescope.get_x_orientation_from_feeds()))
        d[(53, 53, 'EE')] *= 2.0
        hd.partial_write('out.h5', data=d, clobber=True)
        assert 'out.h5' in hd._writers
        assert isinstance(hd._writers['out.h5'], HERAData)
        for meta in hd.HERAData_metas:
            try:
                assert np.all(getattr(hd, meta) == getattr(hd._writers['out.h5'], meta))
            except BaseException:
                for k in getattr(hd, meta).keys():
                    assert np.all(getattr(hd, meta)[k] == getattr(hd._writers['out.h5'], meta)[k])

        d, f, n = hd.read(bls=hd.bls[1])
        assert hd.last_read_kwargs['bls'] == (53, 54, parse_polstr('XX', x_orientation=hd.telescope.get_x_orientation_from_feeds()))
        d[(53, 54, 'EE')] *= 2.0
        hd.partial_write('out.h5', data=d, clobber=True)

        d, f, n = hd.read(bls=hd.bls[2])
        assert hd.last_read_kwargs['bls'] == (54, 54, parse_polstr('XX', x_orientation=hd.telescope.get_x_orientation_from_feeds()))
        d[(54, 54, 'EE')] *= 2.0
        hd.partial_write('out.h5', data=d, clobber=True, inplace=True)
        d_after, _, _ = hd.build_datacontainers()
        np.testing.assert_array_almost_equal(d[(54, 54, 'EE')], d_after[(54, 54, 'EE')])

        hd = HERAData(self.uvh5_1)
        d, f, n = hd.read()
        hd2 = HERAData('out.h5')
        d2, f2, n2 = hd2.read()
        for bl in hd.bls:
            np.testing.assert_array_almost_equal(d[bl] * 2.0, d2[bl])
            np.testing.assert_array_equal(f[bl], f2[bl])
            np.testing.assert_array_equal(n[bl], n2[bl])
        os.remove('out.h5')

        # test errors
        hd = HERAData(self.miriad_1, filetype='miriad')
        with pytest.raises(NotImplementedError):
            hd.partial_write('out.uv')
        hd = HERAData([self.uvh5_1, self.uvh5_2])
        with pytest.raises(NotImplementedError):
            hd.partial_write('out.h5')
        hd = HERAData(self.uvh5_1)

    def test_iterate_over_bls(self):
        hd = HERAData(self.uvh5_1)
        for (d, f, n) in hd.iterate_over_bls(Nbls=2):
            for dc in (d, f, n):
                assert len(dc.keys()) == 1 or len(dc.keys()) == 2
                assert list(dc.values())[0].shape == (60, 1024)

        hd = HERAData([self.uvh5_1, self.uvh5_2])
        for (d, f, n) in hd.iterate_over_bls():
            for dc in (d, f, n):
                assert len(d.keys()) == 1
                assert list(d.values())[0].shape == (120, 1024)

        # try cover include_autos = False.
        hd = HERAData([self.uvh5_1, self.uvh5_2])
        for (d, f, n) in hd.iterate_over_bls(include_autos=False):
            for dc in (d, f, n):
                assert len(d.keys()) == 1
                bl = list(d.keys())[0]
                # make sure no autos present.
                assert bl[0] != bl[1]
                assert list(d.values())[0].shape == (120, 1024)

        hd = HERAData(self.miriad_1, filetype='miriad')
        d, f, n = next(hd.iterate_over_bls(bls=[(52, 53, 'xx')]))
        assert list(d.keys()) == [(52, 53, parse_polstr('XX', x_orientation=hd.telescope.get_x_orientation_from_feeds()))]
        with pytest.raises(NotImplementedError):
            next(hd.iterate_over_bls())

        hd = HERAData(self.uvh5_1)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="baseline group of length 2 encountered")
            for (d, f, n) in hd.iterate_over_bls(chunk_by_redundant_group=True, Nbls=1):
                # check that all baselines in chunk are redundant
                # this will be the case when Nbls = 1
                bl_lens = np.asarray([hd.antpos[bl[0]] - hd.antpos[bl[1]] for bl in d])
                assert np.all(np.isclose(bl_lens - bl_lens[0], 0., atol=1.0))
                for dc in (d, f, n):
                    assert list(d.values())[0].shape == (60, 1024)

        hd = HERAData([self.uvh5_1, self.uvh5_2])
        for (d, f, n) in hd.iterate_over_bls(chunk_by_redundant_group=True):
            for dc in (d, f, n):
                assert list(d.values())[0].shape == (120, 1024)

        with pytest.raises(NotImplementedError):
            hd = HERAData(self.miriad_1, filetype='miriad')
            d, f, n = next(hd.iterate_over_bls(bls=[(52, 53, 'xx')], chunk_by_redundant_group=True))

    def test_iterate_over_freqs(self):
        hd = HERAData(self.uvh5_1)
        for (d, f, n) in hd.iterate_over_freqs(Nchans=256):
            for dc in (d, f, n):
                assert len(dc.keys()) == 3
                assert list(dc.values())[0].shape == (60, 256)

        hd = HERAData([self.uvh5_1, self.uvh5_2])
        for (d, f, n) in hd.iterate_over_freqs(Nchans=512):
            for dc in (d, f, n):
                assert len(dc.keys()) == 3
                assert list(dc.values())[0].shape == (120, 512)

        hd = HERAData(self.uvfits, filetype='uvfits')
        d, f, n = hd.read()
        d, f, n = next(hd.iterate_over_freqs(Nchans=2, freqs=d.freqs[0:2]))
        for value in d.values():
            assert value.shape == (60, 2)
        with pytest.raises(NotImplementedError):
            next(hd.iterate_over_bls())

    def test_iterate_over_times(self):
        hd = HERAData(self.uvh5_1)
        for (d, f, n) in hd.iterate_over_times(Nints=20):
            for dc in (d, f, n):
                assert len(dc.keys()) == 3
                assert list(dc.values())[0].shape == (20, 1024)

        hd.read(frequencies=hd.freqs[0:512])
        hd.write_uvh5('out1.h5', clobber=True)
        hd.read(frequencies=hd.freqs[512:])
        hd.write_uvh5('out2.h5', clobber=True)
        hd = HERAData(['out1.h5', 'out2.h5'])
        for (d, f, n) in hd.iterate_over_times(Nints=30):
            for dc in (d, f, n):
                assert len(dc.keys()) == 3
                assert list(dc.values())[0].shape == (30, 1024)
        os.remove('out1.h5')
        os.remove('out2.h5')

        hd = HERAData(self.uvfits, filetype='uvfits')
        d, f, n = hd.read()
        d, f, n = next(hd.iterate_over_times(Nints=2, times=d.times[0:2]))
        for value in d.values():
            assert value.shape == (2, 64)
        with pytest.raises(NotImplementedError):
            next(hd.iterate_over_times())

    def test_uvflag_compatibility(self):
        # Test that UVFlag is able to successfully init from the HERAData object
        uv = UVData()
        uv.read_uvh5(self.uvh5_1)
        uvf1 = UVFlag(uv)
        hd = HERAData(self.uvh5_1)
        hd.read()
        uvf2 = UVFlag(hd)
        assert uvf1 == uvf2

    def init_HERACal(self):
        hd = HERAData(self.uvh5_1)
        hc = hd.init_HERACal(gain_convention='divide', cal_style='redundant')

        # check some metadata
        assert hd.Ntimes == hc.Ntimes
        assert hc.Nants_data == hd.Nants_data
        assert hc.telescope.name == hd.telescope.name

        # check that arrays have been initialized
        assert hc.gain_array is not None
        np.testing.assert_array_equal(hc.gain_array, 1 + 0j)
        assert hc.flag_array is not None
        np.testing.assert_array_equal(hc.flag_array, True)
        assert hc.quality_array is not None
        np.testing.assert_array_equal(hc.quality_array, 0)
        assert hc.total_quality_array is not None
        np.testing.assert_array_equal(hc.total_quality_array, 0)

    def test_to_dataarray(self):
        hd = HERAData(self.uvh5_1)
        d, f, n = hd.read()

        original_data_array = hd.data_array.copy()

        data_array_copy = hd.set_data_array_with_datacontainer(d, hd.data_array.copy())
        data_array_inplace = hd.set_data_array_with_datacontainer(d, hd.data_array)

        assert np.all(data_array_copy == data_array_inplace)

        data_array_inplace += 1

        assert np.all(data_array_copy != data_array_inplace)
        # Ensure that the data_array inside the instance is changed since we did no copy.
        assert np.all(hd.data_array == original_data_array + 1)

        flag_array = hd.set_data_array_with_datacontainer(f, hd.flag_array.copy())
        assert flag_array.dtype == bool

        nsample_array = hd.set_data_array_with_datacontainer(n, hd.nsample_array.copy())
        assert nsample_array.dtype == n.dtype


class Test_ReadHeraHdf5(object):
    def setup_method(self):
        self.uvh5_1 = os.path.join(DATA_PATH, "zen.2458116.61019.xx.HH.XRS_downselected.uvh5")
        self.uvh5_2 = os.path.join(DATA_PATH, "zen.2458116.61765.xx.HH.XRS_downselected.uvh5")
        self.uvh5_pol = os.path.join(DATA_PATH, "zen.2458116.61019.xx.HH.XRS_downselected.uvh5_poltranspose")
        self.uvh5_blt = os.path.join(DATA_PATH, "zen.2459114.60020.sum.downsample_transpose.uvh5")

    def test_basic_read(self):
        for replace in ['.uvh5', '.new_shape.uvh5']:
            rv = io.read_hera_hdf5([self.uvh5_1.replace('.uvh5', replace), self.uvh5_2.replace('.uvh5', replace)],
                                   read_flags=False, read_nsamples=False, verbose=True,
                                   dtype=np.complex128, check=True)
            assert 'info' in rv
            assert 'data' in rv
            assert 'flags' not in rv
            assert 'nsamples' not in rv
            assert len(rv['info']['bls']) * len(rv['info']['pols']) == len(rv['data'])
            assert rv['info']['times'].size == np.unique(rv['info']['times']).size
            for bl, data in rv['data'].items():
                assert data.shape == (rv['info']['times'].size, rv['info']['freqs'].size)
                assert data.dtype == np.complex128

    def test_broken_read(self):
        with pytest.raises(ValueError):
            rv = io.read_hera_hdf5([self.uvh5_1, self.uvh5_2], bls=[(999, 999, 'xx')],
                                   read_flags=False, read_nsamples=False, verbose=True,
                                   dtype=np.complex128, check=True)

    def test_info_only(self):
        rv = io.read_hera_hdf5([self.uvh5_1, self.uvh5_2], verbose=True, check=True,
                               read_data=False, read_flags=False, read_nsamples=False)
        assert 'info' in rv
        assert 'data' not in rv
        assert 'flags' not in rv
        assert 'nsamples' not in rv

    def test_read_all(self):
        rv = io.read_hera_hdf5([self.uvh5_1, self.uvh5_2], verbose=True, check=True,
                               read_flags=True, read_nsamples=True)
        assert 'info' in rv
        assert 'data' in rv
        assert 'flags' in rv
        assert 'nsamples' in rv
        assert len(rv['info']['bls']) * len(rv['info']['pols']) == len(rv['data'])
        assert len(rv['info']['bls']) * len(rv['info']['pols']) == len(rv['flags'])
        assert len(rv['info']['bls']) * len(rv['info']['pols']) == len(rv['nsamples'])
        for bl, data in rv['flags'].items():
            assert data.shape == (rv['info']['times'].size, rv['info']['freqs'].size)
            assert data.dtype == bool
        for bl, data in rv['nsamples'].items():
            assert data.shape == (rv['info']['times'].size, rv['info']['freqs'].size)
            assert data.dtype == np.float32

    def test_read_allbls_poltranspose(self):
        for replace in ['.uvh5', '.new_shape.uvh5']:
            rv = io.read_hera_hdf5([self.uvh5_pol.replace('.uvh5', replace)], dtype=np.complex128, verbose=True, check=True)
            assert 'info' in rv
            assert 'data' in rv
            assert len(rv['info']['bls']) * len(rv['info']['pols']) == len(rv['data'])
            for bl, data in rv['data'].items():
                assert data.shape == (rv['info']['times'].size, rv['info']['freqs'].size)

    def test_read_one_bl(self):
        rv = io.read_hera_hdf5([self.uvh5_1], verbose=True, check=True,
                               read_data=False, read_flags=False, read_nsamples=False)
        bl = list(rv['info']['bls'])[0]
        pol = rv['info']['pols'][0]
        bl = bl + (pol,)
        rv = io.read_hera_hdf5([self.uvh5_1], bls=[bl])
        assert len(rv['data']) == 1
        assert bl in rv['data']

    def test_read_one_bl_poltranpose(self):
        rv = io.read_hera_hdf5(self.uvh5_pol, verbose=True, check=True,
                               read_data=False, read_flags=False, read_nsamples=False)
        bl = list(rv['info']['bls'])[0]
        pol = rv['info']['pols'][0]
        bl = bl + (pol,)
        rv = io.read_hera_hdf5([self.uvh5_1], bls=[bl])
        assert len(rv['data']) == 1
        assert bl in rv['data']

    def test_read_bl_then_time_poltranpose(self):
        for replace in ['.uvh5', '.new_shape.uvh5']:
            rv = io.read_hera_hdf5([self.uvh5_blt.replace('.uvh5', replace)], verbose=True, bls=[(24, 26)], check=True,
                                   read_data=True, read_flags=True, read_nsamples=True)
            assert len(rv['data']) == 4
            assert (24, 26, 'ee') in rv['data']
            assert rv['data'][(24, 26, 'ee')].shape == (2, 1536)
            assert len(rv['info']['times']) == 2


@pytest.mark.filterwarnings("ignore:Fixing auto-correlations to be be real-only")
class Test_HERADataFastReader:
    def setup_method(self):
        self.uvh5_1 = os.path.join(DATA_PATH, "test_input", "zen.2458042.60288.HH.uvRXLS.uvh5_downselected")
        self.uvh5_2 = os.path.join(DATA_PATH, "test_input", "zen.2458042.61034.HH.uvRXLS.uvh5_downselected")
        self.uvh5_h4c = os.path.join(DATA_PATH, "zen.2459122.30030.sum.single_time.uvh5")

    def test_init(self):
        hd = io.HERADataFastReader(self.uvh5_1)
        assert hd.filepaths == [self.uvh5_1]
        assert hd.antpos is not None

        hd = io.HERADataFastReader(self.uvh5_1, read_metadata=False)
        assert hd.filepaths == [self.uvh5_1]
        assert hd.antpos is None

    def test_read_data(self):
        rv = io.read_hera_hdf5([self.uvh5_1])
        hd = io.HERADataFastReader(self.uvh5_1)
        d, f, n = hd.read(read_flags=False, read_nsamples=False, check=True)
        assert f is None
        assert n is None
        for bl in d:
            if split_bl(bl)[0] != split_bl(bl)[1]:
                np.testing.assert_array_equal(d[bl], rv['data'][bl])
                np.testing.assert_array_equal(d[bl], np.conj(d[reverse_bl(bl)]))
            else:
                np.testing.assert_array_equal(d[bl], np.abs(rv['data'][bl]))

    def compare_datacontainers(self, dc1, dc2, allow_close: bool = False):
        for bl in dc1:
            if (split_bl(bl)[0] == split_bl(bl)[1]) and allow_close:
                # somehow there are numerical issues at play for H1C data
                np.testing.assert_allclose(dc1[bl], dc2[bl], rtol=1e-6)
            else:
                np.testing.assert_array_equal(dc1[bl], dc2[bl])
        np.testing.assert_array_equal(dc1.freqs, dc2.freqs)
        np.testing.assert_array_equal(dc1.times, dc2.times)
        np.testing.assert_allclose(dc1.lsts, dc2.lsts)
        np.testing.assert_array_equal(dc1.ants, dc2.ants)
        np.testing.assert_array_equal(dc1.data_ants, dc2.data_ants)
        np.testing.assert_array_equal(sorted(dc1.pols()), sorted(dc2.pols()))
        np.testing.assert_array_equal(sorted(dc1.antpairs()), sorted(dc2.antpairs()))
        np.testing.assert_array_equal(sorted(dc1.bls()), sorted(dc2.bls()))
        for ant in dc1.antpos:
            np.testing.assert_array_almost_equal(dc1.antpos[ant] - dc2.antpos[ant], 0)
        for ant in dc1.data_antpos:
            np.testing.assert_array_almost_equal(dc1.antpos[ant] - dc2.antpos[ant], 0)
        for ap in dc1.times_by_bl:
            np.testing.assert_array_equal(dc1.times_by_bl[ap], dc2.times_by_bl[ap])
        for ap in dc1.lsts_by_bl:
            np.testing.assert_allclose(dc1.lsts_by_bl[ap], dc2.lsts_by_bl[ap])

    @pytest.mark.parametrize(
        'infile', (['uvh5_1'], ['uvh5_1', 'uvh5_2'], 'uvh5_h4c')
    )
    @pytest.mark.parametrize(
        'bls', (None, )
    )
    @pytest.mark.parametrize(
        'pols', (None, ['ee'])
    )
    def test_comp_to_HERAData_dc(self, infile, bls, pols):
        # This just turns the strings from the parametrize into actual objects
        if isinstance(infile, list):
            indata = [getattr(self, f) for f in infile]
        else:
            indata = getattr(self, infile)

        hd = io.HERADataFastReader(indata, read_metadata=False)
        hd2 = io.HERAData(indata)
        if bls == "first10":
            bls = hd2.get_antpairs()[:10]
        elif bls == "conjugated":
            bls = hd2.get_antpairs()[:15]
            bls = [(b, a) for a, b in bls]

        d, f, n = hd.read(check=True, bls=bls, pols=pols)

        with warnings.catch_warnings():
            # Catch this warning, which we expect to be raised when using uvdata to read
            warnings.filterwarnings("ignore", message="Combined frequencies are separated by more than their channel width")
            d2, f2, n2 = hd2.read(bls=bls, polarizations=pols)

        # compare all data and metadata
        for dc1, dc2 in zip([d, f, n], [d2, f2, n2]):
            self.compare_datacontainers(dc1, dc2, allow_close=infile != 'uvh5_h4c')

    @pytest.mark.parametrize(
        'infile', (['uvh5_1'], 'uvh5_h4c')
    )
    def test_comp_to_HERAData_hd(self, infile):
        # This just turns the strings from the parametrize into actual objects
        if isinstance(infile, list):
            infile = [getattr(self, f) for f in infile]
        else:
            infile = getattr(self, infile)

        # compare metadata stored in hd object
        hd1 = io.HERADataFastReader(infile)
        hd1.read(check=True)
        hd2 = io.HERAData(infile)

        np.testing.assert_array_equal(hd1.freqs, hd2.freqs)
        np.testing.assert_array_equal(hd1.times, hd2.times)
        np.testing.assert_allclose(hd1.lsts, hd2.lsts)
        np.testing.assert_array_equal(hd1.ants, hd2.ants)
        np.testing.assert_array_equal(hd1.data_ants, hd2.data_ants)
        np.testing.assert_array_equal(hd1.pols, hd2.pols)
        assert set(hd1.antpairs) == set(hd2.antpairs)
        assert set(hd1.bls) == set(hd2.bls)

        for ant in hd1.antpos:
            np.testing.assert_array_almost_equal(hd1.antpos[ant] - hd2.antpos[ant], 0)
        for ant in hd1.data_antpos:
            np.testing.assert_array_almost_equal(hd1.antpos[ant] - hd2.antpos[ant], 0)
        for ap in hd1.times_by_bl:
            np.testing.assert_array_equal(hd1.times_by_bl[ap], hd2.times_by_bl[ap])
        for ap in hd1.lsts_by_bl:
            np.testing.assert_allclose(hd1.lsts_by_bl[ap], hd2.lsts_by_bl[ap])

    @pytest.mark.filterwarnings("ignore:Combined frequencies are separated by more than their channel width")
    def test_roundtrip_hd_x_orientation(self, tmp_path):
        # Read original with HERAData
        hd = io.HERAData(self.uvh5_1)
        # ensure metadata is loaded
        hd.read()

        # Write out via HERAData
        out_file = tmp_path / "roundtrip.uvh5"
        hd.write_uvh5(str(out_file), clobber=True)

        # Initialize fast reader on the written file
        fr = io.HERADataFastReader(str(out_file))
        # Load only metadata to get x_orientation
        fr.read(read_flags=False, read_nsamples=False, check=True)

        # Compare x_orientation matches original
        orig_x_orient = hd.telescope.get_x_orientation_from_feeds()
        fr_x_orient = fr.x_orientation
        assert fr_x_orient == orig_x_orient, (
            f"FastReader x_orientation '{fr_x_orient}' != original '{orig_x_orient}'"
        )

    @pytest.mark.parametrize('pol_name,pol_num,autos_real', [('pI', 1, True), ('pQ', 2, True), ('pU', 3, False), ('pV', 4, False)])
    def test_read_pseudo_stokes(self, tmp_path, pol_name, pol_num, autos_real):
        """Test that HERADataFastReader can read files with pseudo-Stokes polarizations."""
        import h5py
        from .mock_uvdata import create_uvd_ones

        # Create a mock observation with a single standard pol, write to disk,
        # then change the polarization to a pseudo-Stokes pol using h5py
        uvd = create_uvd_ones(pols=['xx'], ants=[0, 1], antpairs=[(0, 0), (0, 1), (1, 1)], ntimes=2, freqs=np.linspace(1e8, 2e8, 10))
        uvd.data_array += 1.0j  # make data complex (1+1j) so fix_autos has something to do
        ps_file = str(tmp_path / f"{pol_name}_test.uvh5")
        uvd.write_uvh5(ps_file, clobber=True, run_check=False)

        # Rewrite the polarization array using h5py
        with h5py.File(ps_file, 'r+') as f:
            f['Header']['polarization_array'][:] = np.array([pol_num])

        # This should not raise a KeyError
        hd = io.HERADataFastReader(ps_file)
        d, f, n = hd.read()

        for bl in d:
            if bl[0] == bl[1]:
                if autos_real:
                    assert np.all(np.isreal(d[bl])), f"Auto {bl} with {pol_name} should be real after fix_autos"
                else:
                    assert not np.all(np.isreal(d[bl])), f"Auto {bl} with {pol_name} should not be forced real"

    def test_errors(self):
        hd = io.HERADataFastReader([self.uvh5_1, self.uvh5_2])
        with pytest.raises(NotImplementedError):
            hd.write_uvh5()
        with pytest.raises(NotImplementedError):
            hd.iterate_over_bls('stuff', fake_kwarg=False)


class Test_ReadHeraCalfits(object):
    def setup_method(self):
        self.fname_xx = os.path.join(DATA_PATH, "test_input/zen.2457698.40355.xx.HH.uvc.omni.calfits")
        self.fname_yy = os.path.join(DATA_PATH, "test_input/zen.2457698.40355.yy.HH.uvc.omni.calfits")
        self.fname_2pol = os.path.join(DATA_PATH, "test_input/zen.2457698.40355.HH.omni.calfits")
        self.fname = os.path.join(DATA_PATH, "test_input/zen.2457698.40355.HH.uvcA.omni.calfits")
        self.fname_t0 = os.path.join(DATA_PATH, 'test_input/zen.2458101.44615.xx.HH.uv.abs.calfits_54x_only')
        self.fname_t1 = os.path.join(DATA_PATH, 'test_input/zen.2458101.45361.xx.HH.uv.abs.calfits_54x_only')
        self.fname_t2 = os.path.join(DATA_PATH, 'test_input/zen.2458101.46106.xx.HH.uv.abs.calfits_54x_only')

    def test_read_info(self):
        rv = io.read_hera_calfits(self.fname_xx, read_gains=False, read_flags=False,
                                  read_quality=False, read_tot_quality=False, check=True,
                                  verbose=True)
        assert 'info' in rv
        assert len(rv) == 1
        for key in ('ants', 'pols', 'freqs', 'times'):
            assert key in rv['info']

    def test_vs_heracal(self):
        hc = io.HERACal(self.fname_t0)
        g, f, q, tq = hc.read()
        rv = io.read_hera_calfits(self.fname_t0,
                                  read_gains=True, read_flags=True,
                                  read_quality=True, read_tot_quality=True, check=True,
                                  verbose=True)
        assert np.allclose(hc.times, rv['info']['times'])
        assert np.allclose(hc.freqs, rv['info']['freqs'])
        assert hc.telescope.get_x_orientation_from_feeds() == rv['info']['x_orientation']
        assert hc.gain_convention == rv['info']['gain_convention']
        for key, gain in g.items():
            assert np.allclose(gain, rv['gains'][key])
        for key, flag in f.items():
            assert np.allclose(flag, rv['flags'][key])
        for key, qual in q.items():
            assert np.allclose(qual, rv['quality'][key])
        for key, total_qual in tq.items():
            assert np.allclose(total_qual, rv['total_quality'][key])

    def test_read(self):
        # test one file with both polarizations and a non-None total quality array
        rv = io.read_hera_calfits(self.fname, read_gains=True, read_flags=True,
                                  read_quality=True, read_tot_quality=True,
                                  dtype=np.complex128, check=True, verbose=True)
        for key in ('info', 'gains', 'flags', 'quality', 'total_quality'):
            assert key in rv
        shape = (rv['info']['times'].size, rv['info']['freqs'].size)
        assert rv['info']['freqs'].size == 1024
        assert rv['info']['times'].size == 1
        for key, gain in rv['gains'].items():
            assert len(key) == 2
            assert gain.dtype == np.complex128
            assert gain.shape == shape
        for key, flag in rv['flags'].items():
            assert len(key) == 2
            assert flag.dtype == bool
            assert flag.shape == shape
        for key, qual in rv['quality'].items():
            assert len(key) == 2
            assert qual.dtype == np.float32
            assert qual.shape == shape
        for key, qual in rv['total_quality'].items():
            assert isinstance(key, str)
            assert qual.dtype == np.float32
            assert qual.shape == shape
        assert rv['info']['pols'] == set(['Jnn', 'Jee'])

        # test list loading
        rv = io.read_hera_calfits([self.fname_xx, self.fname_yy], read_gains=True, read_flags=True,
                                  read_quality=True, read_tot_quality=False,
                                  check=True, verbose=True)
        for key in ('gains', 'flags', 'quality'):
            assert len(rv[key].keys()) == 36

    def test_read_select(self):
        # test read multiple files and select ants
        ants = [(54, 'Jee')]
        rv = io.read_hera_calfits([self.fname_t0, self.fname_t1, self.fname_t2], ants=ants)
        assert len(rv['gains']) == 1
        assert ants[0] in rv['gains']

        # test select on antenna numbers
        rv1 = io.read_hera_calfits([self.fname_xx, self.fname_yy], ants=(9, 10))
        rv2 = io.read_hera_calfits(self.fname_2pol, ants=(9, 10))
        for k in rv2['gains'].keys():
            assert k[0] in [9, 10]
            np.testing.assert_array_equal(rv1['gains'][k], rv2['gains'][k])

        # test select on pols
        rv1 = io.read_hera_calfits(self.fname_xx)
        rv2 = io.read_hera_calfits(self.fname_2pol, pols=['Jee'])
        for k in rv2['gains'].keys():
            assert k[1] == 'Jee'
            assert k in rv1['gains']
            np.testing.assert_array_equal(rv1['gains'][k], rv2['gains'][k])

    def test_heracal_roundtrip_with_read_hera_calfits(self, tmp_path):
        # Load with HERACal
        hc = io.HERACal(self.fname_2pol)
        gains, flags, quals, total_qual = hc.read()
        print(hc.telescope.get_x_orientation_from_feeds())

        # Write out a new calfits file
        out = tmp_path / "roundtrip.calfits"
        hc.write_calfits(str(out), clobber=True)

        # Now load it via read_hera_calfits
        rv = io.read_hera_calfits(str(out), read_gains=True, read_flags=True, read_quality=True,
                                  read_tot_quality=False, check=True, verbose=True)

        # Check x_orientation round-trips correctly
        assert rv["info"]["x_orientation"] == hc.telescope.get_x_orientation_from_feeds()

        # And clean up (tmp_path gets auto-deleted)


@pytest.mark.filterwarnings("ignore:The default for the `center` keyword has changed")
class Test_Visibility_IO_Legacy:
    def test_load_vis(self):
        # inheretied testing from the old abscal_funcs.UVData2AbsCalDict

        # load into pyuvdata object
        self.data_file = os.path.join(DATA_PATH, "zen.2458043.12552.xx.HH.uvORA")
        self.uvd = UVData()
        self.uvd.read_miriad(self.data_file)
        self.freq_array = np.unique(self.uvd.freq_array)
        self.antpos, self.ants = self.uvd.get_enu_data_ants()
        self.antpos = odict(list(zip(self.ants, self.antpos)))
        self.time_array = np.unique(self.uvd.time_array)

        fname = os.path.join(DATA_PATH, "zen.2458043.12552.xx.HH.uvORA")
        data, flags = io.load_vis(fname, pop_autos=False)
        assert data[(24, 25, 'ee')].shape == (60, 64)
        assert flags[(24, 25, 'ee')].shape == (60, 64)
        assert (24, 24, parse_polstr('EE', x_orientation=self.uvd.telescope.get_x_orientation_from_feeds())) in data
        data, flags = io.load_vis([fname])
        assert data[(24, 25, 'ee')].shape == (60, 64)

        # test pop autos
        data, flags = io.load_vis(fname, pop_autos=True)
        assert (24, 24, parse_polstr('EE', x_orientation=self.uvd.telescope.get_x_orientation_from_feeds())) not in data

        # test uvd object
        uvd = UVData()
        uvd.read_miriad(fname)
        data, flags = io.load_vis(uvd)
        assert data[(24, 25, 'ee')].shape == (60, 64)
        data, flags = io.load_vis([uvd])
        assert data[(24, 25, 'ee')].shape == (60, 64)

        # test multiple
        fname2 = os.path.join(DATA_PATH, "zen.2458043.13298.xx.HH.uvORA")
        data, flags = io.load_vis([fname, fname2])
        assert data[(24, 25, 'ee')].shape == (120, 64)
        assert flags[(24, 25, 'ee')].shape == (120, 64)

        # test w/ meta
        d, f, ap, a, f, t, _, p = io.load_vis([fname, fname2], return_meta=True)
        assert len(ap[24]) == 3
        assert len(f) == len(self.freq_array)

        with pytest.raises(NotImplementedError):
            d, f = io.load_vis(fname, filetype='not_a_real_filetype')
        with pytest.raises(NotImplementedError):
            d, f = io.load_vis(['str1', 'str2'], filetype='not_a_real_filetype')

        # test w/ meta pick_data_ants
        fname = os.path.join(DATA_PATH, "zen.2458043.12552.xx.HH.uvORA")
        d, f, ap, a, f, t, _, p = io.load_vis(fname, return_meta=True, pick_data_ants=False)
        assert len(ap[24]) == 3
        assert len(a) == 47
        assert len(f) == len(self.freq_array)

        with pytest.raises(TypeError):
            d, f = io.load_vis(1.0)

    def test_load_vis_nested(self):
        # duplicated testing from firstcal.UVData_to_dict
        filename1 = os.path.join(DATA_PATH, 'zen.2458043.12552.xx.HH.uvORA')
        filename2 = os.path.join(DATA_PATH, 'zen.2458043.13298.xx.HH.uvORA')
        uvd1 = UVData()
        uvd1.read_miriad(filename1)

        uvd2 = UVData()
        uvd2.read_miriad(filename2)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="No selected baselines are projected")
            uvd1.unproject_phase()
            uvd2.unproject_phase()

        uvd = uvd1 + uvd2
        d, f = io.load_vis([uvd1, uvd2], nested_dict=True)
        for i, j in d:
            for pol in d[i, j]:
                uvpol = list(uvd1.polarization_array).index(polstr2num(pol, x_orientation=uvd1.telescope.get_x_orientation_from_feeds()))
                uvmask = np.all(
                    np.array(list(zip(uvd.ant_1_array, uvd.ant_2_array))) == [i, j], axis=1)
                np.testing.assert_equal(d[i, j][pol], np.resize(
                    uvd.data_array[uvmask][:, :, uvpol], d[i, j][pol].shape))
                np.testing.assert_equal(f[i, j][pol], np.resize(
                    uvd.flag_array[uvmask][:, :, uvpol], f[i, j][pol].shape))

        d, f = io.load_vis([filename1, filename2], nested_dict=True)
        for i, j in d:
            for pol in d[i, j]:
                uvpol = list(uvd.polarization_array).index(polstr2num(pol, x_orientation=uvd.telescope.get_x_orientation_from_feeds()))
                uvmask = np.all(
                    np.array(list(zip(uvd.ant_1_array, uvd.ant_2_array))) == [i, j], axis=1)
                np.testing.assert_equal(d[i, j][pol], np.resize(
                    uvd.data_array[uvmask][:, :, uvpol], d[i, j][pol].shape))
                np.testing.assert_equal(f[i, j][pol], np.resize(
                    uvd.flag_array[uvmask][:, :, uvpol], f[i, j][pol].shape))

        uvd = UVData()
        uvd.read_miriad(filename1)
        assert len(io.load_vis([uvd], nested_dict=True)[0]) == uvd.Nbls
        # reorder baseline array
        uvd.baseline_array = uvd.baseline_array[np.argsort(uvd.baseline_array)]
        assert len(io.load_vis(filename1, nested_dict=True)[0]) == uvd.Nbls

    @pytest.mark.filterwarnings("ignore:The expected shape of the ENU array")
    @pytest.mark.filterwarnings("ignore:antenna_diameters is not set")
    @pytest.mark.filterwarnings("ignore:Unicode equal comparison failed")
    @pytest.mark.filterwarnings("ignore:writing default values for restfreq")
    def test_write_vis(self):
        # get data
        uvd = UVData()
        uvd.read_uvh5(os.path.join(DATA_PATH, "zen.2458044.41632.xx.HH.XRAA.uvh5"))
        data, flgs, ap, a, f, t, lst, p = io.load_vis(uvd, return_meta=True)
        nsample = copy.deepcopy(data)
        for k in nsample.keys():
            nsample[k] = np.ones_like(nsample[k], float)

        # test basic execution
        uvd = io.write_vis("ex.uvh5", data, lst, f, ap, start_jd=2458044, return_uvd=True, overwrite=True, verbose=True, x_orientation='east', filetype='uvh5')

        hd = HERAData("ex.uvh5")
        hd.read()
        assert os.path.exists('ex.uvh5')
        assert uvd.data_array.shape == (1680, 64, 1)
        assert hd.data_array.shape == (1680, 64, 1)
        assert np.allclose(data[(24, 25, 'ee')][30, 32], uvd.get_data(24, 25, 'ee')[30, 32])
        assert np.allclose(data[(24, 25, 'ee')][30, 32], hd.get_data(24, 25, 'ee')[30, 32])
        assert hd.telescope.get_x_orientation_from_feeds().lower() == 'east'
        for ant in ap:
            np.testing.assert_array_almost_equal(hd.antpos[ant], ap[ant])
        os.remove("ex.uvh5")

        # test with nsample and flags
        uvd = io.write_vis("ex.uv", data, lst, f, ap, start_jd=2458044, flags=flgs, nsamples=nsample, x_orientation='east', return_uvd=True, overwrite=True, verbose=True)

        assert uvd.nsample_array.shape == (1680, 64, 1)
        assert uvd.flag_array.shape == (1680, 64, 1)
        assert np.allclose(nsample[(24, 25, 'ee')][30, 32], uvd.get_nsamples(24, 25, 'ee')[30, 32])
        assert np.allclose(flgs[(24, 25, 'ee')][30, 32], uvd.get_flags(24, 25, 'ee')[30, 32])
        assert uvd.telescope.get_x_orientation_from_feeds().lower() == 'east'

        # test exceptions
        pytest.raises(AttributeError, io.write_vis, "ex.uv", data, lst, f, ap)
        pytest.raises(AttributeError, io.write_vis, "ex.uv", data, lst, f, ap, start_jd=2458044, filetype='foo')
        if os.path.exists('ex.uv'):
            shutil.rmtree('ex.uv')

    @pytest.mark.filterwarnings("ignore:writing default values for restfreq")
    def test_update_vis(self, tmpdir):
        # load in cal
        fname = os.path.join(DATA_PATH, "zen.2458043.12552.xx.HH.uvORA")
        outname = os.path.join(tmpdir, "zen.2458043.12552.xx.HH.modified.uvORA")
        uvd = UVData()
        uvd.read_miriad(fname)
        data, flags, antpos, ants, freqs, times, lsts, pols = io.load_vis(fname, return_meta=True)

        # make some modifications
        new_data = {key: (2.) * val for key, val in data.items()}
        new_flags = {key: np.logical_not(val) for key, val in flags.items()}
        telkw = {'telescope.name': 'PAPER'}
        io.update_vis(fname, outname, data=new_data, flags=new_flags,
                      add_to_history='hello world', clobber=True, **telkw)
        # test modifications
        data, flags, antpos, ants, freqs, times, lsts, pols = io.load_vis(outname, return_meta=True)
        for k in data.keys():
            assert np.all(new_data[k] == data[k])
            assert np.all(new_flags[k] == flags[k])
        uvd2 = UVData()
        uvd2.read_miriad(outname)
        assert pyuvdata.utils.history._check_histories(uvd2.history, uvd.history + 'hello world')
        assert uvd2.telescope.name == 'PAPER'
        shutil.rmtree(outname)

        # test writing uvfits instead
        io.update_vis(fname, outname, data=new_data, flags=new_flags, filetype_out='uvfits',
                      add_to_history='hello world', clobber=True, **telkw)
        uvd_fits = UVData()
        uvd_fits.read_uvfits(outname)
        os.remove(outname)

        # Coverage for errors
        with pytest.raises(TypeError):
            io.update_vis(uvd, outname, data=new_data, flags=new_flags, filetype_out='not_a_real_filetype',
                          add_to_history='hello world', clobber=True, **telkw)
        with pytest.raises(NotImplementedError):
            io.update_vis(fname, outname, data=new_data, flags=new_flags, filetype_in='not_a_real_filetype',
                          add_to_history='hello world', clobber=True, **telkw)

        # #now try the same thing but with a UVData object instead of path
        io.update_vis(uvd, outname, data=new_data, flags=new_flags,
                      add_to_history='hello world', clobber=True, **telkw)
        data, flags, antpos, ants, freqs, times, lsts, pols = io.load_vis(outname, return_meta=True)
        for k in data.keys():
            assert np.all(new_data[k] == data[k])
            assert np.all(new_flags[k] == flags[k])
        uvd2 = UVData()
        uvd2.read_miriad(outname)
        assert pyuvdata.utils.history._check_histories(uvd2.history, uvd.history + 'hello world')
        assert uvd2.telescope.name == 'PAPER'
        shutil.rmtree(outname)


class Test_Calibration_IO_Legacy:
    def test_load_cal(self):
        with pytest.raises(TypeError):
            io.load_cal(1.0)

        fname = os.path.join(DATA_PATH, "test_input/zen.2457698.40355.xx.HH.uvc.omni.calfits")
        gains, flags = io.load_cal(fname)
        assert len(gains.keys()) == 18
        assert len(flags.keys()) == 18

        cal = UVCal()
        cal.read_calfits(fname)
        gains, flags = io.load_cal(cal)
        assert len(gains.keys()) == 18
        assert len(flags.keys()) == 18

        with pytest.raises(TypeError):
            io.load_cal([fname, cal])

        fname_xx = os.path.join(DATA_PATH, "test_input/zen.2457698.40355.xx.HH.uvc.omni.calfits")
        fname_yy = os.path.join(DATA_PATH, "test_input/zen.2457698.40355.yy.HH.uvc.omni.calfits")
        gains, flags, quals, total_qual, ants, freqs, times, pols = io.load_cal([fname_xx, fname_yy], return_meta=True)
        assert len(gains.keys()) == 36
        assert len(flags.keys()) == 36
        assert len(quals.keys()) == 36
        assert freqs.shape == (1024,)
        assert times.shape == (3,)
        assert sorted(pols) == [parse_jpolstr('jxx', x_orientation=cal.telescope.get_x_orientation_from_feeds()), parse_jpolstr('jyy', x_orientation=cal.telescope.get_x_orientation_from_feeds())]

        cal_xx, cal_yy = UVCal(), UVCal()
        cal_xx.read_calfits(fname_xx)
        cal_yy.read_calfits(fname_yy)
        gains, flags, quals, total_qual, ants, freqs, times, pols = io.load_cal([cal_xx, cal_yy], return_meta=True)
        assert len(gains.keys()) == 36
        assert len(flags.keys()) == 36
        assert len(quals.keys()) == 36
        assert freqs.shape == (1024,)
        assert times.shape == (3,)
        assert sorted(pols) == [parse_jpolstr('jxx', x_orientation=cal_xx.telescope.get_x_orientation_from_feeds()), parse_jpolstr('jyy', x_orientation=cal_yy.telescope.get_x_orientation_from_feeds())]

    def test_write_cal(self):
        # create fake data
        ants = np.arange(10)
        pols = np.array(['Jnn'])
        freqs = np.linspace(100e6, 200e6, 64, endpoint=False)
        Nfreqs = len(freqs)
        times = np.linspace(2458043.1, 2458043.6, 100)
        Ntimes = len(times)
        gains = {}
        quality = {}
        flags = {}
        total_qual = {}
        for i, p in enumerate(pols):
            total_qual[p] = np.ones((Ntimes, Nfreqs), float)
            for j, a in enumerate(ants):
                gains[(a, p)] = np.ones((Ntimes, Nfreqs), complex)
                quality[(a, p)] = np.ones((Ntimes, Nfreqs), float) * 2
                flags[(a, p)] = np.zeros((Ntimes, Nfreqs), bool)

        # set some terms to zero
        gains[(5, 'Jnn')][20:30] *= 0

        # test basic execution
        uvc = io.write_cal("ex.calfits", gains, freqs, times, flags=flags, quality=quality,
                           total_qual=total_qual, overwrite=True, return_uvc=True, write_file=True)
        assert os.path.exists("ex.calfits")
        assert uvc.gain_array.shape == (10, 64, 100, 1)
        assert np.allclose(uvc.gain_array[5].min(), 1.0)
        assert np.allclose(uvc.gain_array[0, 0, 0, 0], (1 + 0j))
        assert np.allclose(np.sum(uvc.gain_array), (64000 + 0j))
        assert not np.any(uvc.flag_array[0, 0, 0, 0])
        assert np.sum(uvc.flag_array) == 640
        assert np.allclose(uvc.quality_array[0, 0, 0, 0], 2)
        assert np.allclose(np.sum(uvc.quality_array), 128000.0)
        assert len(uvc.telescope.antenna_numbers) == 350
        assert uvc.Nants_data == 10
        assert uvc.total_quality_array is not None
        if os.path.exists('ex.calfits'):
            os.remove('ex.calfits')
        # test execution with different parameters
        uvc = io.write_cal("ex.calfits", gains, freqs, times, overwrite=True)
        if os.path.exists('ex.calfits'):
            os.remove('ex.calfits')
        # test single integration write
        gains2 = odict([(k, gains[k][:1]) for k in gains.keys()])
        uvc = io.write_cal("ex.calfits", gains2, freqs, times[:1], return_uvc=True, outdir='./', integration_time=1.0)
        # only one time, integration time defaults to 1s
        assert np.allclose(uvc.integration_time, 1.0)
        assert uvc.Ntimes == 1
        assert os.path.exists('ex.calfits')
        os.remove('ex.calfits')

        # test multiple pol
        for k in list(gains.keys()):
            gains[(k[0], 'Jyy')] = gains[k].conj()
        uvc = io.write_cal("ex.calfits", gains, freqs, times, return_uvc=True, outdir='./')
        assert uvc.gain_array.shape == (10, 64, 100, 2)
        np.testing.assert_array_almost_equal(uvc.gain_array[0, :, :, 0], uvc.gain_array[0, :, :, 1].conj())
        os.remove('ex.calfits')

        # test zero check
        gains[(0, 'Jnn')][:] = 0.0
        uvc1 = io.write_cal("ex.calfits", gains, freqs, times, return_uvc=True, write_file=False, outdir='./', zero_check=True)
        uvc2 = io.write_cal("ex.calfits", gains, freqs, times, return_uvc=True, write_file=False, outdir='./', zero_check=False)
        assert np.allclose(uvc1.gain_array[0, :, :, 0], 1.0)
        assert np.allclose(uvc2.gain_array[0, :, :, 0], 0.0)

        # test antenna number and names ordering
        # note, antnums2antnames only used if antenna_positions are also supplied.
        antnums2antnames = {a: "THISANT{}".format(a + 1) for a in ants}
        antpos_enu = uvc1.telescope.get_enu_antpos()
        antpos_enu_dict = {ant: antpos_enu[a_ind] for a_ind, ant in enumerate(uvc1.telescope.antenna_numbers) if ant in ants}
        uvc = io.write_cal("ex.calfits", gains, freqs, times, antnums2antnames=antnums2antnames,
                           antpos=antpos_enu_dict, return_uvc=True, write_file=False)
        assert sorted(uvc.telescope.antenna_names) == sorted(antnums2antnames.values())
        np.testing.assert_allclose(uvc.telescope.antenna_positions, uvc1.telescope.antenna_positions[:10])

    def test_update_cal(self):
        # load in cal
        fname = os.path.join(DATA_PATH, "test_input/zen.2457698.40355.xx.HH.uvc.omni.calfits")
        outname = os.path.join(DATA_PATH, "test_output/zen.2457698.40355.xx.HH.uvc.modified.calfits.")
        cal = UVCal()
        cal.read_calfits(fname)
        gains, flags, quals, total_qual, ants, freqs, times, pols = io.load_cal(fname, return_meta=True)
        telkw = {"telescope.name": "MWA"}

        # make some modifications
        new_gains = {key: (2. + 1.j) * val for key, val in gains.items()}
        new_flags = {key: np.logical_not(val) for key, val in flags.items()}
        new_quals = {key: 2. * val for key, val in quals.items()}
        io.update_cal(fname, outname, gains=new_gains, flags=new_flags, quals=new_quals,
                      add_to_history='hello world', clobber=True, **telkw)

        # test modifications
        gains, flags, quals, total_qual, ants, freqs, times, pols = io.load_cal(outname, return_meta=True)
        for k in gains.keys():
            assert np.all(new_gains[k] == gains[k])
            assert np.all(new_flags[k] == flags[k])
            assert np.all(new_quals[k] == quals[k])
        cal2 = UVCal()
        cal2.read_calfits(outname)
        assert pyuvdata.utils.history._check_histories(cal2.history, cal.history + 'hello world')
        assert cal2.telescope.name == 'MWA'
        os.remove(outname)

        # now try the same thing but with a UVCal object instead of path
        io.update_cal(cal, outname, gains=new_gains, flags=new_flags, quals=new_quals,
                      add_to_history='hello world', clobber=True, **telkw)
        gains, flags, quals, total_qual, ants, freqs, times, pols = io.load_cal(outname, return_meta=True)
        for k in gains.keys():
            assert np.all(new_gains[k] == gains[k])
            assert np.all(new_flags[k] == flags[k])
            assert np.all(new_quals[k] == quals[k])
        cal2 = UVCal()
        cal2.read_calfits(outname)
        assert pyuvdata.utils.history._check_histories(cal2.history, cal.history + 'hello world')
        assert cal2.telescope.name == 'MWA'
        os.remove(outname)


class Test_Flags_IO(object):
    def test_load_flags_npz(self):
        npzfile = os.path.join(DATA_PATH, "test_input/zen.2458101.45361.xx.HH.uvOCR_53x_54x_only.flags.applied.npz")
        flags = io.load_flags(npzfile, filetype='npz')
        assert (53, 54, parse_polstr('XX')) in flags
        for f in flags.values():
            assert f.shape == (60, 1024)
            np.testing.assert_array_equal(f[:, 0:50], True)
            np.testing.assert_array_equal(f[:, -50:], True)
            assert not np.all(f)

        flags, meta = io.load_flags(npzfile, filetype='npz', return_meta=True)
        assert len(meta['freqs']) == 1024
        assert len(meta['times']) == 60
        assert 'history' in meta

    def test_load_flags_h5_baseline(self):
        h5file = os.path.join(QM_DATA_PATH, 'zen.2457698.40355.xx.HH.uvcAA.testuvflag.flags.h5')
        flags, meta = io.load_flags(h5file, return_meta=True)
        assert len(meta['freqs']) == 256
        assert len(meta['times']) == 3
        assert 'history' in meta
        assert (20, 105, 'xx') in flags
        for k in flags.keys():
            assert len(k) == 3
            assert flags[k].shape == (3, 256)

    def test_load_flags_h5_antenna(self):
        h5file = os.path.join(QM_DATA_PATH, 'antenna_flags.h5')
        flags, meta = io.load_flags(h5file, return_meta=True)
        assert len(meta['freqs']) == 256
        assert len(meta['times']) == 3
        assert 'history' in meta
        assert (20, 'Jxx') in flags
        for k in flags.keys():
            assert len(k) == 2
            assert flags[k].shape == (3, 256)

    def test_load_flags_h5_waterfall(self):
        h5file = os.path.join(QM_DATA_PATH, 'zen.2457698.40355.xx.HH.uvcAA.omni.calfits.g.flags.h5')
        flags, meta = io.load_flags(h5file, return_meta=True)
        assert len(meta['freqs']) == 256
        assert len(meta['times']) == 3
        assert 'history' in meta
        assert 'Jxx' in flags
        for k in flags.keys():
            assert isinstance(k, str)
            assert flags[k].shape == (3, 256)

    def test_load_flags_errors(self):
        with pytest.raises(ValueError):
            flags = io.load_flags('some/path', filetype='not_a_type')

        h5file = os.path.join(QM_DATA_PATH, 'zen.2457698.40355.xx.HH.uvcAA.testuvflag.h5')
        with pytest.raises(AssertionError):
            flags = io.load_flags(h5file)


class Test_Meta_IO(object):
    def test_read_write_redcal_meta(self):
        # load file, write it back out, reread it, tests that it all agrees
        meta_path = os.path.join(DATA_PATH, "test_input/zen.2458098.43124.downsample.redcal_meta.hdf5")
        fc_meta, omni_meta, freqs, times, lsts, antpos, history = io.read_redcal_meta(meta_path)

        out_path = os.path.join(DATA_PATH, "test_output/redcal_meta_io_test.hdf5")
        io.save_redcal_meta(out_path, fc_meta, omni_meta, freqs, times, lsts, antpos, history)
        fc_meta2, omni_meta2, freqs2, times2, lsts2, antpos2, history2 = io.read_redcal_meta(out_path)

        for key1 in fc_meta:
            for key2 in fc_meta[key1]:
                np.testing.assert_array_equal(fc_meta[key1][key2], fc_meta2[key1][key2])

        for key1 in omni_meta:
            for key2 in omni_meta[key1]:
                np.testing.assert_array_equal(omni_meta[key1][key2], omni_meta2[key1][key2])

        np.testing.assert_array_equal(freqs, freqs2)
        np.testing.assert_array_equal(times, times2)
        np.testing.assert_array_equal(lsts, lsts2)
        for ant in antpos:
            assert np.all(antpos[ant] == antpos2[ant])
        assert history == history2

        os.remove(out_path)


def test_get_file_times():
    filepaths = sorted(glob.glob(DATA_PATH + "/zen.2458042.*.xx.HH.uvXA"))
    # test execution
    dlsts, dtimes, larrs, tarrs = io.get_file_times(filepaths, filetype='miriad')
    assert np.isclose(larrs[0][0], 4.7293432458811866)
    assert np.isclose(larrs[0][-1], 4.7755393587036084)
    assert np.isclose(dlsts[0], 0.00078298496309189868)
    assert len(dlsts) == 2
    assert len(dtimes) == 2
    assert len(larrs) == 2
    assert len(tarrs) == 2
    assert len(larrs[0]) == 60
    assert len(tarrs[0]) == 60

    # test if fed as a str
    dlsts, dtimes, larrs, tarrs = io.get_file_times(filepaths[0], filetype='miriad')
    assert isinstance(dlsts, (float, np.floating))
    assert isinstance(dtimes, (float, np.floating))
    assert larrs.ndim == 1
    assert tarrs.ndim == 1

    # test uvh5
    fp = os.path.join(DATA_PATH, 'zen.2458098.43124.downsample.uvh5')
    dlsts, dtimes, larrs, tarrs = io.get_file_times(fp, filetype='uvh5')
    assert np.isclose(larrs[0], 1.3356485363481176)
    assert np.isclose(larrs[-1], 1.3669679333582787)
    assert np.isclose(dlsts, 0.015659698505080533)

    # test uvh5 no lsts in header
    fp = os.path.join(DATA_PATH, 'test_input/zen.2458863.28532.HH.no_lsts_in_header.uvh5')
    dlsts, dtimes, larrs, tarrs = io.get_file_times(fp, filetype='uvh5')
    assert np.isclose(larrs[0], 1.00925787)
    assert np.isclose(larrs[1], 1.00996256)

    # exceptions
    pytest.raises(ValueError, io.get_file_times, fp, filetype='foo')


def test_get_file_times_bda():
    fps = [os.path.join(DATA_PATH, 'zen.2459122.30030.sum.bda.downsampled.uvh5'),
           os.path.join(DATA_PATH, 'zen.2459122.30119.sum.bda.downsampled.uvh5')]

    # test single file load
    dlsts, dtimes, larrs, tarrs = io.get_file_times(fps[0], filetype='uvh5')
    hd = io.HERAData(fps[0])
    assert dlsts == np.median(np.diff(hd.lsts))
    assert dtimes == np.median(np.diff(hd.times))
    np.testing.assert_array_equal(larrs, hd.lsts)
    np.testing.assert_array_equal(tarrs, hd.times)

    # test multi-file load
    dlsts, dtimes, larrs, tarrs = io.get_file_times(fps, filetype='uvh5')
    hd = io.HERAData(fps)
    for fp, dlst, dtime, larr, tarr in zip(fps, dlsts, dtimes, larrs, tarrs):
        assert dlst == np.median(np.diff(hd.lsts[fp]))
        assert dtime == np.median(np.diff(hd.times[fp]))
        np.testing.assert_array_equal(larr, hd.lsts[fp])
        np.testing.assert_array_equal(tarr, hd.times[fp])


def test_get_file_times_single_integration():
    fp = os.path.join(DATA_PATH, 'zen.2459122.30030.sum.single_time.uvh5')
    with pytest.warns(UserWarning, match="has only one time"):
        dlsts, dtimes, larrs, tarrs = io.get_file_times(fp, filetype='uvh5')
    assert len(larrs) == 1
    assert len(tarrs) == 1

    fp = os.path.join(DATA_PATH, 'zen.2459122.30030.sum.bda.downsampled.uvh5')
    dlsts2, dtimes2, larrs2, tarrs2 = io.get_file_times(fp, filetype='uvh5')
    np.testing.assert_array_almost_equal(dlsts, dlsts2)
    np.testing.assert_array_almost_equal(dtimes, dtimes2)
    np.testing.assert_array_equal(larrs[0], larrs2[0])
    np.testing.assert_array_equal(tarrs[0], tarrs2[0])


def test_partial_time_io():
    files = [os.path.join(DATA_PATH, 'zen.2459122.30030.sum.bda.downsampled.uvh5'),
             os.path.join(DATA_PATH, 'zen.2459122.30119.sum.bda.downsampled.uvh5')]

    # single file test
    hd = io.HERAData(files[0])

    # pick out specific times/lsts
    d, f, n = io.partial_time_io(hd, times=hd.times[0:2])
    assert np.min([len(tbb) for tbb in d.times_by_bl.values()]) == 2
    assert np.max([len(tbb) for tbb in d.times_by_bl.values()]) == 2
    d, f, n = io.partial_time_io(hd, lsts=hd.lsts[0:2])
    assert np.min([len(tbb) for tbb in d.times_by_bl.values()]) == 2
    assert np.max([len(tbb) for tbb in d.times_by_bl.values()]) == 2

    # pick out range of times/lsts (this should also get baselines with BDA)
    d, f, n = io.partial_time_io(hd, time_range=hd.times[0:2])
    assert np.min([len(tbb) for tbb in d.times_by_bl.values()]) == 1
    assert np.max([len(tbb) for tbb in d.times_by_bl.values()]) == 2
    d, f, n = io.partial_time_io(hd, lst_range=hd.lsts[0:2])
    assert np.min([len(tbb) for tbb in d.times_by_bl.values()]) == 1
    assert np.max([len(tbb) for tbb in d.times_by_bl.values()]) == 2

    # multi-file test, only taking times out of the first two files
    hd = io.HERAData(files)

    # pick out specific times/lsts
    d, f, n = io.partial_time_io(hd, times=hd.times[hd.filepaths[0]][0:2])
    assert np.min([len(tbb) for tbb in d.times_by_bl.values()]) == 2
    assert np.max([len(tbb) for tbb in d.times_by_bl.values()]) == 2
    d, f, n = io.partial_time_io(hd, lsts=hd.lsts[hd.filepaths[0]][0:2])
    assert np.min([len(tbb) for tbb in d.times_by_bl.values()]) == 2
    assert np.max([len(tbb) for tbb in d.times_by_bl.values()]) == 2

    # pick out range of times/lsts (this should also get baselines with BDA)
    d, f, n = io.partial_time_io(hd, time_range=hd.times[hd.filepaths[0]][0:2])
    assert np.min([len(tbb) for tbb in d.times_by_bl.values()]) == 1
    assert np.max([len(tbb) for tbb in d.times_by_bl.values()]) == 2
    d, f, n = io.partial_time_io(hd, lst_range=hd.lsts[hd.filepaths[0]][0:2])
    assert np.min([len(tbb) for tbb in d.times_by_bl.values()]) == 1
    assert np.max([len(tbb) for tbb in d.times_by_bl.values()]) == 2

    # test upsampling
    hd = io.HERAData(files, upsample=True)
    d, f, n = io.partial_time_io(hd, time_range=hd.times[hd.filepaths[0]][0:2])
    assert np.min([len(tbb) for tbb in d.times_by_bl.values()]) == 2
    assert np.max([len(tbb) for tbb in d.times_by_bl.values()]) == 2
    d, f, n = io.partial_time_io(hd, lst_range=hd.lsts[hd.filepaths[0]][0:2])
    assert np.min([len(tbb) for tbb in d.times_by_bl.values()]) == 2
    assert np.max([len(tbb) for tbb in d.times_by_bl.values()]) == 2

    # test errors
    hd = io.HERAData(files)
    with pytest.raises(ValueError):
        io.partial_time_io(hd, lst_range=[0, 1])
    with pytest.raises(ValueError):
        io.partial_time_io(hd, lst_range=hd.lsts[hd.filepaths[0]][0:2], times=hd.times[hd.filepaths[0]][0:2])


def test_baselines_from_filelist_position(tmpdir):
    tmp_path = tmpdir.strpath
    filelist = [os.path.join(DATA_PATH, "test_input/zen.2458101.46106.xx.HH.OCR_53x_54x_only.first.uvh5"),
                os.path.join(DATA_PATH, "test_input/zen.2458101.46106.xx.HH.OCR_53x_54x_only.second.uvh5")]
    # below, we test whether for each file we get a chunk of baselines whose length is either greater then 0
    # or less then then 3 (the number of total baselines in this dataset)
    baselines = []
    for file in filelist:
        baseline_chunk = io.baselines_from_filelist_position(file, filelist)
        assert len(baseline_chunk) > 0 and len(baseline_chunk) < 3
        baselines += baseline_chunk
    # Next, we check whether the total number of chunked baselines equals the original number of baselines
    assert len(baselines) == 3
    # sort baselines by the sum of antenna number
    ant_sum = [bl[0] + bl[1] for bl in baselines]
    sum_indices = np.argsort(ant_sum)
    baselines_sorted = [baselines[m] for m in sum_indices]
    # check that the sorted baselines are all of the original baselines.
    assert baselines_sorted == [(53, 53), (53, 54), (54, 54)]
    # test case when there are less baselines then files
    filelist_1bl = [os.path.join(tmp_path, "zen.2458101.46106.xx.HH.OCR_53x_54x_only.first.uvh5"),
                    os.path.join(tmp_path, "zen.2458101.46106.xx.HH.OCR_53x_54x_only.second.uvh5")]
    # to do this, we first generate single baseline files.
    for fi, fo in zip(filelist, filelist_1bl):
        hd = io.HERAData(fi)
        hd.read(bls=[(53, 54)])
        hd.write_uvh5(fo, clobber=True)
    # then we get baseline chunks
    baseline_chunk = io.baselines_from_filelist_position(filelist_1bl[0], filelist_1bl)
    assert baseline_chunk == [(53, 54)]
    baseline_chunk = io.baselines_from_filelist_position(filelist_1bl[1], filelist_1bl)
    assert baseline_chunk == []


def test_throw_away_flagged_ants_parser():
    sys.argv = [sys.argv[0], 'input', 'output', '--yaml_file', 'test']
    ap = io.throw_away_flagged_ants_parser()
    args = ap.parse_args()
    assert args.infilename == 'input'
    assert args.outfilename == 'output'
    assert not args.clobber
    assert not args.throw_away_fully_flagged_data_baselines
    assert args.yaml_file == 'test'


def test_throw_away_flagged_ants(tmpdir):
    strpath = tmpdir.strpath
    inputfile = os.path.join(DATA_PATH, "zen.2458043.40141.xx.HH.XRAA.uvh5")
    outputfile = os.path.join(strpath, 'trimmed_output.uvh5')
    yaml_file = os.path.join(DATA_PATH, '2458043.yaml')
    hd = io.HERAData(inputfile)
    hd.read()
    for ant in [24, 25, 37, 38, 52]:
        assert ant in set(hd.ant_1_array).union(set(hd.ant_2_array))
    io.throw_away_flagged_ants(inputfile, outputfile, yaml_file)
    hdo = io.HERAData(outputfile)
    for ant in set(hd.ant_1_array).union(set(hd.ant_2_array)):
        if ant in [24, 25, 37, 38]:
            assert ant not in set(hdo.ant_1_array).union(set(hdo.ant_2_array))
        else:
            assert ant in set(hdo.ant_1_array).union(set(hdo.ant_2_array))

    # now fully flag antenna 11 by setting flags to True.
    hdt = copy.deepcopy(hd)
    dt, ft, nt = hdt.build_datacontainers()
    for k in ft:
        ft[k] = np.zeros_like(ft[k], dtype=bool)
        if k[0] in [52] or k[1] in [52]:
            ft[k] = np.ones_like(ft[k], dtype=bool)
    hdt.update(flags=ft)
    manual_file = os.path.join(strpath, 'manually_flagged.uvh5')
    manual_file_trimmed = os.path.join(strpath, 'manually_flagged_trimmed.uvh5')
    hdt.write_uvh5(manual_file)
    io.throw_away_flagged_ants(manual_file, manual_file_trimmed, yaml_file=yaml_file,
                               throw_away_fully_flagged_data_baselines=True)
    hdo = io.HERAData(manual_file_trimmed)
    for ant in set(hd.ant_1_array).union(set(hd.ant_2_array)):
        if ant in [52, 37, 38, 24, 25]:
            assert ant not in set(hdo.ant_1_array).union(set(hdo.ant_2_array))
        else:
            assert ant in set(hdo.ant_1_array).union(set(hdo.ant_2_array))


class Test_UVDataFromFastUVH5:
    """Test the uvdata_from_fastuvh5 function."""

    def setup_class(self):
        self.tmp = TemporaryDirectory()

        self.uvd_default = create_mock_hera_obs()
        self.uvd_blfirst = create_mock_hera_obs(time_axis_faster_than_bls=False)

        self.uvd_default.initialize_uvh5_file(f"{self.tmp.name}/default.uvh5")
        self.meta_default = FastUVH5Meta(f"{self.tmp.name}/default.uvh5")

        self.uvd_blfirst.initialize_uvh5_file(f"{self.tmp.name}/blfirst.uvh5")
        self.meta_blfirst = FastUVH5Meta(f"{self.tmp.name}/blfirst.uvh5")

        random_order = np.random.permutation(np.arange(self.uvd_default.Nblts))
        self.uvd_random = self.uvd_default.copy()
        self.uvd_random.reorder_blts(order=random_order)
        self.uvd_random.initialize_uvh5_file(f"{self.tmp.name}/random.uvh5")
        self.meta_random = FastUVH5Meta(f"{self.tmp.name}/random.uvh5")

    def teardown_class(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ResourceWarning)
            del self.tmp

    def test_default(self):
        uvd = io.uvdata_from_fastuvh5(self.meta_default)

        assert uvd.metadata_only
        np.testing.assert_equal(self.uvd_default.ant_1_array, uvd.ant_1_array)
        np.testing.assert_equal(self.uvd_default.ant_2_array, uvd.ant_2_array)
        np.testing.assert_equal(self.uvd_default.time_array, uvd.time_array)
        np.testing.assert_equal(self.uvd_default.lst_array, uvd.lst_array)

    def test_blfirst(self):
        uvd = io.uvdata_from_fastuvh5(self.meta_blfirst)

        assert uvd.metadata_only
        assert not uvd.time_axis_faster_than_bls
        np.testing.assert_equal(self.uvd_blfirst.ant_1_array, uvd.ant_1_array)
        np.testing.assert_equal(self.uvd_blfirst.ant_2_array, uvd.ant_2_array)
        np.testing.assert_equal(self.uvd_blfirst.time_array, uvd.time_array)
        np.testing.assert_equal(self.uvd_blfirst.lst_array, uvd.lst_array)

    def test_lsts_without_start_jd(self):
        with pytest.raises(AttributeError, match='if times is not given, start_jd must be given'):
            io.uvdata_from_fastuvh5(self.meta_default, times=None, start_jd=None, lsts=np.array([0.1, 0.2]))

    def test_not_rect(self):
        with pytest.raises(NotImplementedError, match='Cannot convert non-rectangular blts to UVData'):
            io.uvdata_from_fastuvh5(self.meta_random)

    def test_lsts_with_start_jd(self):
        uvd = io.uvdata_from_fastuvh5(self.meta_default, lsts=np.array([0.1, 0.2]), start_jd=2459887)

        assert uvd.Ntimes == 2
        assert np.all(uvd.time_array >= 2459887)
        np.testing.assert_allclose(np.unique(uvd.lst_array), np.array([0.1, 0.2]))

    def test_times_without_lsts(self):
        uvd = io.uvdata_from_fastuvh5(self.meta_default, times=np.array([2459887.0, 2459887.1]))

        assert uvd.Ntimes == 2
        np.testing.assert_allclose(np.unique(uvd.time_array), np.array([2459887.0, 2459887.1]))

    def test_pass_time_and_lst(self):
        with pytest.raises(AssertionError):
            io.uvdata_from_fastuvh5(self.meta_default, times=np.array([2459887.0, 2459887.1]), lsts=np.array([0.1, 0.2, 0.3]))

    def test_pass_metadata(self):
        uvd = io.uvdata_from_fastuvh5(self.meta_default, history='I made this!')

        assert 'I made this!' in uvd.history


def test_pol2str():
    assert io._pol2str(np.array([-7])[0], x_orientation=None) == "xy"
    assert io._pol2str(np.array([-7])[0], x_orientation=None, jpol=True) == "Jxy"
    assert io._pol2str(np.array(["-7,-8"])[0], x_orientation=None, jpol=False) == "xy,yx"


def test_read_m_mode_spectra_file(tmp_path):
    import h5py

    # Create a temporary HDF5 file with mock m-mode spectra
    test_file = tmp_path / "test_m_mode_spectra.h5"

    # Set up test data
    n_modes = 21
    n_freqs = 10
    n_baselines = 3
    m_modes = np.arange(-10, 11)
    freqs_MHz = np.linspace(100, 200, n_freqs)
    baseline_groups = {
        '0': [(0, 1), (2, 3)],
        '1': [(4, 5)],
        '2': [(6, 7)]
    }
    spectra = np.random.randn(n_modes, n_freqs, n_baselines) ** 2

    # Create the HDF5 file
    with h5py.File(test_file, 'w') as h5f:
        metadata = h5f.create_group('metadata')
        metadata.create_dataset('erh_mode_integer_index', data=m_modes)
        metadata.create_dataset('frequencies_MHz', data=freqs_MHz)

        # Create baseline_groups as a nested structure
        bl_grp = metadata.create_group('baseline_groups')
        for index, antpairs in baseline_groups.items():
            bl_grp.create_dataset(index, data=np.array(antpairs))

        h5f.create_dataset('erh_mode_power_spectrum', data=spectra)

    # Test reading antenna pair (0, 1) which is in group 0, index 0
    antpair = (0, 1)
    spectra_out, freqs_out, m_modes_out = io.read_m_mode_spectra_file(str(test_file), antpair)

    assert spectra_out.shape == (n_modes, n_freqs)
    assert freqs_out.shape == (n_freqs,)
    assert m_modes_out.shape == (n_modes,)
    np.testing.assert_array_equal(m_modes_out, m_modes)
    np.testing.assert_allclose(freqs_out, freqs_MHz * 1e6)
    np.testing.assert_array_equal(spectra_out, spectra[:, :, 0])

    # Test reading antenna pair (4, 5) which is in group 1, index 0
    antpair = (4, 5)
    spectra_out, freqs_out, m_modes_out = io.read_m_mode_spectra_file(str(test_file), antpair)
    np.testing.assert_array_equal(spectra_out, spectra[:, :, 1])

    # Test reading conjugated antenna pair
    antpair = (1, 0)  # Conjugate of (0, 1)
    spectra_out, freqs_out, m_modes_out = io.read_m_mode_spectra_file(str(test_file), antpair)
    # Should reverse m-modes for conjugated baseline
    np.testing.assert_array_equal(spectra_out, spectra[::-1, :, 0])

    # Test reading non-existent antenna pair
    antpair = (99, 100)
    with pytest.raises(ValueError, match="Requested antenna pair not found"):
        io.read_m_mode_spectra_file(str(test_file), antpair)


# -ln(1 - p) for the SNAPDecoherence tests, with losses in 2 of the 8 test blocks
PTIL_A = np.array([0., 0., 0.3, 0., 0., 0., 0.5, 0.])


def make_SNAP_decoherence(ptil_by_SNAP=None, times=None, freqs_offset=0.0):
    '''A SNAPDecoherence with the given -ln(1 - p) in each block, for SNAPs with three antennas each (0-2, then 10-12, ...).'''
    if ptil_by_SNAP is None:
        ptil_by_SNAP = {'A': PTIL_A, 'B': np.zeros(8)}
    decoherence = {SNAP: 1 - np.exp(-ptil[None]) for SNAP, ptil in ptil_by_SNAP.items()}
    block_freqs = (60e6 + np.arange(256) * 0.5e6 + freqs_offset).reshape(8, 32)
    return io.SNAPDecoherence(decoherence, decoherence, {SNAP: np.where(ptil > 0, 0.01, np.nan)[None] for SNAP, ptil in ptil_by_SNAP.items()},
                              {SNAP: np.array([3]) for SNAP in ptil_by_SNAP}, (np.array([2459935.38]) if times is None else times), block_freqs,
                              {10 * s + i: SNAP for s, SNAP in enumerate(sorted(ptil_by_SNAP)) for i in range(3)}, np.ones(8, dtype=bool), [0, 2, 3, 7],
                              [[block_freqs[0, 0], block_freqs[2, -1]], [block_freqs[3, 0], block_freqs[7, -1]]],
                              estimator_kwargs=dict(significance=5.0), history='test history')


class TestSNAPDecoherence:
    def test_roundtrip(self, tmp_path):
        sd = make_SNAP_decoherence()
        fn = str(tmp_path / 'zen.2459935.38.sum.snap_decoherence.h5')
        sd.write(fn)
        sd2 = io.SNAPDecoherence.read(fn)
        assert sd2.SNAPs == sd.SNAPs
        np.testing.assert_array_equal(sd2.times, sd.times)
        np.testing.assert_array_equal(sd2.block_freqs, sd.block_freqs)
        assert sd2.ant_to_SNAP_dict == sd.ant_to_SNAP_dict
        for attr in ['decoherence', '_decoherence_refit',
                     '_log_suppression_sigma', '_n_spectra_per_SNAP']:
            for SNAP in sd.SNAPs:
                np.testing.assert_array_equal(getattr(sd2, attr)[SNAP],
                                              getattr(sd, attr)[SNAP])
        np.testing.assert_array_equal(sd2._covered_blocks,
                                      sd._covered_blocks)
        assert sd2._edge_blocks == sd._edge_blocks
        np.testing.assert_array_equal(sd2._band_edges, sd._band_edges)
        assert sd2._estimator_kwargs == sd._estimator_kwargs
        assert 'test history' in sd2.history
        assert sd.filepaths == [None]
        assert sd2.filepaths == [fn]
        # counts stay integers, in memory and on disk
        assert sd2._n_spectra_per_SNAP['A'].dtype.kind == 'i'

    def test_write_clobber(self, tmp_path):
        sd = make_SNAP_decoherence()
        fn = str(tmp_path / 'test.snap_decoherence.h5')
        sd.write(fn)
        with pytest.raises(OSError, match='clobber'):
            sd.write(fn)
        sd.write(fn, clobber=True)

    def test_properties(self):
        sd = make_SNAP_decoherence()
        np.testing.assert_array_equal(sd.freqs,
                                      60e6 + np.arange(256) * 0.5e6)
        # detections recovered where injected (2 and 6), in p not -ln(1-p)
        assert sd.decoherence['A'][0, 2] == pytest.approx(1 - np.exp(-0.3),
                                                          abs=0.02)
        assert sd.decoherence['A'][0, 6] == pytest.approx(1 - np.exp(-0.5),
                                                          abs=0.02)
        for SNAP in sd.SNAPs:
            np.testing.assert_allclose(sd._log_suppression[SNAP],
                                       -np.log(1 - sd.decoherence[SNAP]))
            np.testing.assert_allclose(
                sd._log_suppression_refit[SNAP],
                -np.log(1 - sd._decoherence_refit[SNAP]))
            # refit is nan exactly where decoherence is (unfit blocks)
            np.testing.assert_array_equal(
                np.isnan(sd._decoherence_refit[SNAP]),
                np.isnan(sd.decoherence[SNAP]))
        # finite sigma marks detections: exactly the injected blocks on A
        assert np.flatnonzero(np.isfinite(
            sd._log_suppression_sigma['A'][0])).tolist() == [2, 6]

    def test_correct_gains(self):
        sd = make_SNAP_decoherence()
        nchans_per_block = sd.block_freqs.shape[1]
        rng = np.random.default_rng(0)
        ant_on_A = next(a for a, SNAP in sd.ant_to_SNAP_dict.items() if SNAP == 'A')
        ant_on_B = next(a for a, SNAP in sd.ant_to_SNAP_dict.items() if SNAP == 'B')
        smooth = np.exp(0.01 * rng.standard_normal((1, len(sd.freqs)))
                        + 0.1j * rng.standard_normal((1, len(sd.freqs))))
        suppression = np.repeat(np.nan_to_num(sd._log_suppression['A']), nchans_per_block, axis=1)
        sd.ant_to_SNAP_dict[999] = 'C'  # mapped, but SNAP C has no stored results
        gains = {(ant_on_A, 'Jee'): smooth * np.exp(-suppression),
                 (ant_on_B, 'Jee'): smooth.copy(),
                 (999, 'Jee'): np.ones((1, len(sd.freqs)), dtype=complex)}
        corrected = sd.correct_gains(gains)
        # the staircase is removed from the SNAP-A antenna, recovering the smooth gain
        np.testing.assert_allclose(corrected[(ant_on_A, 'Jee')], smooth)
        assert np.any(np.abs(gains[(ant_on_A, 'Jee')]) != np.abs(corrected[(ant_on_A, 'Jee')]))
        # SNAP B has no detections, so its gain is unchanged
        np.testing.assert_array_equal(corrected[(ant_on_B, 'Jee')], smooth)
        # inverse=True re-imposes the staircase, round-tripping back to the input gains
        restored = sd.correct_gains(corrected, inverse=True)
        for ant in gains:
            np.testing.assert_allclose(restored[ant], gains[ant])
        # a SNAP without stored results is returned unchanged, as a copy
        np.testing.assert_array_equal(corrected[(999, 'Jee')], 1.0)
        corrected[(999, 'Jee')][:] = 0
        np.testing.assert_array_equal(gains[(999, 'Jee')], 1.0)

    def test_correct_gains_errors(self):
        sd = make_SNAP_decoherence()
        with pytest.raises(ValueError, match='missing antennas'):
            sd.correct_gains({(999, 'Jee'): np.ones((1, len(sd.freqs)), dtype=complex)})
        # an unmapped antenna is tolerated (and returned unchanged) only if flags cover it entirely
        gains = {(999, 'Jee'): np.ones((1, len(sd.freqs)), dtype=complex)}
        flags = {(999, 'Jee'): np.ones((1, len(sd.freqs)), dtype=bool)}
        np.testing.assert_array_equal(sd.correct_gains(gains, flags=flags)[(999, 'Jee')], 1.0)
        flags[(999, 'Jee')][0, 0] = False
        with pytest.raises(ValueError, match='unflagged data'):
            sd.correct_gains(gains, flags=flags)
        with pytest.raises(ValueError, match='shape'):
            sd.correct_gains({(1, 'Jee'): np.ones((1, 10), dtype=complex)})

    def test_multifile_read(self, tmp_path):
        sd1 = make_SNAP_decoherence(times=np.array([2459935.38]))
        # second file: SNAP B absent entirely (e.g. all its antennas dead)
        sd2 = make_SNAP_decoherence(ptil_by_SNAP={'A': PTIL_A},
                                    times=np.array([2459935.39]))
        fn1 = str(tmp_path / 'f1.h5')
        fn2 = str(tmp_path / 'f2.h5')
        sd1.write(fn1)
        sd2.write(fn2)
        sd = io.SNAPDecoherence.read([fn2, fn1])   # order scrambled
        np.testing.assert_array_equal(sd.times, [2459935.38, 2459935.39])
        assert sd.SNAPs == ['A', 'B']
        np.testing.assert_array_equal(sd.decoherence['A'][0],
                                      sd1.decoherence['A'][0])
        np.testing.assert_array_equal(sd.decoherence['A'][1],
                                      sd2.decoherence['A'][0])
        # SNAP B unfit in file 2 -> nan fill, 0 contributing spectra
        np.testing.assert_array_equal(sd.decoherence['B'][0],
                                      sd1.decoherence['B'][0])
        assert np.all(np.isnan(sd.decoherence['B'][1]))
        assert sd._n_spectra_per_SNAP['B'][1] == 0
        assert sd.ant_to_SNAP_dict == sd1.ant_to_SNAP_dict
        np.testing.assert_array_equal(sd.block_freqs, sd1.block_freqs)
        np.testing.assert_array_equal(sd._band_edges, sd1._band_edges)
        np.testing.assert_array_equal(sd._covered_blocks,
                                      sd1._covered_blocks)
        assert sd._edge_blocks == sorted(set(sd1._edge_blocks)
                                         | set(sd2._edge_blocks))
        assert sd._estimator_kwargs == sd1._estimator_kwargs
        assert sd.filepaths == [fn1, fn2]   # per-part, in time order
        # the addition operator runs the same merge
        sd_add = sd2 + sd1
        np.testing.assert_array_equal(sd_add.times, sd.times)
        for SNAP in sd.SNAPs:
            np.testing.assert_array_equal(sd_add.decoherence[SNAP], sd.decoherence[SNAP])
        assert sd_add.filepaths == [None, None]   # in-memory parts
        with pytest.raises(TypeError):
            sd1 + 5

    def test_multifile_errors(self, tmp_path):
        sd1 = make_SNAP_decoherence(times=np.array([2459935.38]))
        fn1 = str(tmp_path / 'f1.h5')
        sd1.write(fn1)
        with pytest.raises(ValueError, match='duplicates'):
            io.SNAPDecoherence.read([fn1, fn1])

        shifted = make_SNAP_decoherence(times=np.array([2459935.39]),
                                        freqs_offset=0.25e6)
        fn = str(tmp_path / 'shifted.h5')
        shifted.write(fn)
        with pytest.raises(ValueError, match='block_freqs'):
            io.SNAPDecoherence.read([fn1, fn])

        remapped = make_SNAP_decoherence(times=np.array([2459935.39]))
        remapped.ant_to_SNAP_dict[0] = 'B'
        fn = str(tmp_path / 'remapped.h5')
        remapped.write(fn)
        with pytest.raises(ValueError, match='maps to'):
            io.SNAPDecoherence.read([fn1, fn])

        retuned = make_SNAP_decoherence(times=np.array([2459935.39]))
        retuned._estimator_kwargs['significance'] = 4.0
        fn = str(tmp_path / 'retuned.h5')
        retuned.write(fn)
        with pytest.raises(ValueError, match='estimator_kwargs'):
            io.SNAPDecoherence.read([fn1, fn])

        rebanded = make_SNAP_decoherence(times=np.array([2459935.39]))
        rebanded._band_edges = rebanded._band_edges[:1]
        fn = str(tmp_path / 'rebanded.h5')
        rebanded.write(fn)
        with pytest.raises(ValueError, match='band_edges'):
            io.SNAPDecoherence.read([fn1, fn])

    def test_init_validation(self):
        sd = make_SNAP_decoherence()

        def rebuild(**over):
            args = dict(decoherence=sd.decoherence,
                        decoherence_refit=sd._decoherence_refit,
                        log_suppression_sigma=sd._log_suppression_sigma,
                        n_spectra_per_SNAP=sd._n_spectra_per_SNAP,
                        times=sd.times, block_freqs=sd.block_freqs,
                        ant_to_SNAP_dict=sd.ant_to_SNAP_dict,
                        covered_blocks=sd._covered_blocks,
                        edge_blocks=sd._edge_blocks,
                        band_edges=sd._band_edges)
            args.update(over)
            return io.SNAPDecoherence(**args)

        rebuild()   # the unmodified pieces are valid
        with pytest.raises(ValueError, match='keys'):
            rebuild(decoherence_refit={'A': sd._decoherence_refit['A']})
        with pytest.raises(ValueError, match='decoherence'):
            rebuild(decoherence={SNAP: p[:, :4]
                                 for SNAP, p in sd.decoherence.items()})
        with pytest.raises(ValueError, match='n_spectra_per_SNAP'):
            rebuild(n_spectra_per_SNAP={SNAP: np.zeros(2)
                                        for SNAP in sd.SNAPs})
        with pytest.raises(ValueError, match='covered_blocks'):
            rebuild(covered_blocks=np.ones(3, dtype=bool))
        with pytest.raises(ValueError, match='edge_blocks'):
            rebuild(edge_blocks=[99])
        with pytest.raises(ValueError, match='band_edges'):
            rebuild(band_edges=np.zeros(3))

    def test_correct_in_place(self):
        sd = make_SNAP_decoherence()
        # per-channel coherence factors 1 - p for each SNAP
        cf = {SNAP: np.repeat(1 - sd.decoherence[SNAP], 32, axis=1)
              for SNAP in sd.SNAPs}
        true_vis = np.full((1, 256), 2.0 + 1.0j)
        # ants 0-2 are on SNAP A, 10-12 on SNAP B (make_SNAP_decoherence)
        dc = DataContainer({
            (0, 10, 'ee'): true_vis * cf['A'] * cf['B'],   # inter-SNAP
            (0, 1, 'ee'): true_vis.copy(),                 # intra-SNAP
            (0, 0, 'ee'): true_vis.copy()})                # auto
        dc.freqs = sd.freqs
        dc.times = sd.times
        sd.correct_in_place(dc)
        np.testing.assert_allclose(dc[(0, 10, 'ee')], true_vis)
        np.testing.assert_array_equal(dc[(0, 1, 'ee')], true_vis)
        np.testing.assert_array_equal(dc[(0, 0, 'ee')], true_vis)
        # trimmed and shifted channelizations both raise
        dc.freqs = sd.freqs[32:]
        with pytest.raises(ValueError, match='channels'):
            sd.correct_in_place(dc)
        dc.freqs = sd.freqs + 0.25e6
        with pytest.raises(ValueError, match='channels'):
            sd.correct_in_place(dc)
        dc.freqs = sd.freqs
        dc.times = sd.times + 1e-3
        with pytest.raises(ValueError, match='times'):
            sd.correct_in_place(dc)
