# -*- coding: utf-8 -*-
# Copyright 2026 the HERA Project
# Licensed under the MIT License

import numpy as np
import pytest
from hera_filters import dspec

from .. import decoherence, io

NTIMES, NBLOCKS, NCHANS = 150, 16, 96
FREQS = 46.92e6 + 122070.3125 * np.arange(NBLOCKS * NCHANS)
TIMES = 2459935.2 + np.arange(NTIMES) * 9.66 / 3600 / 24
FM = (FREQS > 87.5e6) & (FREQS < 108e6)
TOP = FREQS > 222.6e6
MEASURABLE = [0, 1, 2, 5, 6, 7, 8, 9, 10, 11, 12, 13]  # boundaries between blocks that have unflagged channels
BLOCKS = [0, 1, 2, 3] + list(range(5, 15))
# losses of each block for a SNAP of amplitude 1, with at least one block of each band that loses nothing
PATTERN1 = np.array([0, 0, .6, .6, 0, 0, 1, 1, 0, .3, .3, 1, .3, .3, 1, 0])
PATTERN2 = np.array([0, .6, .6, 0, 0, .3, 1, .9, 0, .3, 1, 1, .3, 0, .9, 0])
KWARGS = dict(shortest_period=100)  # 10 integrations


def simulate_gains(loss_by_SNAP, n_unaffected=8, n_ants_per_SNAP=2, noise=0.01, seed=0):
    '''Smooth bandpasses with noise, suppressed by each SNAP's (Ntimes, Nblocks) or (Nblocks,) losses, -ln(1 - p).'''
    rng = np.random.default_rng(seed)
    SNAPs = list(loss_by_SNAP) + [f'heraNode{7 + i // 4}Snap{i % 4}' for i in range(n_unaffected)]
    x = np.linspace(-1, 1, len(FREQS))
    gains, flags, ant_to_SNAP = {}, {}, {}
    for s, SNAP in enumerate(SNAPs):
        loss = np.broadcast_to(loss_by_SNAP.get(SNAP, np.zeros(NBLOCKS)), (NTIMES, NBLOCKS))
        for antnum in range(s * n_ants_per_SNAP, (s + 1) * n_ants_per_SNAP):
            ant_to_SNAP[antnum] = SNAP
            for pol in ['Jee', 'Jnn']:
                bandpass = 1 + .1 * rng.normal() * x + .1 * rng.normal() * x**2 + .05 * np.sin(5 * x + rng.uniform(0, 2 * np.pi))
                noisy = 1 + noise * (rng.normal(size=(NTIMES, len(FREQS))) + 1j * rng.normal(size=(NTIMES, len(FREQS))))
                gains[antnum, pol] = bandpass * noisy * np.exp(-np.repeat(loss, NCHANS, axis=1))
                flags[antnum, pol] = np.broadcast_to(FM | TOP, (NTIMES, len(FREQS))).copy()
    return gains, flags, ant_to_SNAP


def relative(losses):
    '''What can be measured: losses relative to the least lossy block of each band, at any time.'''
    out = np.full_like(losses, np.nan)
    for band in (slice(0, 4), slice(5, 15)):
        out[:, band] = losses[:, band] - np.min(losses[:, band])
    return out


def check(night, SNAP, losses, atol):
    '''The estimate matches a SNAP's true losses wherever it isn't flagged, and is nan where it is.'''
    estimate = night.log_suppression(SNAP)
    flagged = night.flagged[night.SNAPs.index(SNAP)]
    assert np.all(np.isnan(estimate[flagged])) and np.all(np.isnan(estimate[:, [4, 15]]))
    np.testing.assert_allclose(estimate[~flagged][:, BLOCKS], relative(np.broadcast_to(losses, (NTIMES, NBLOCKS)))[~flagged][:, BLOCKS], atol=atol)


def test_step_positions():
    boundaries, controls = decoherence.step_positions(NBLOCKS * NCHANS)
    assert np.array_equal(boundaries, np.arange(96, 1536, 96))
    assert np.array_equal(controls[0], [32, 40, 48, 56, 64])
    assert np.array_equal(controls[3], controls[0] + 3 * 96)
    assert np.min(np.abs(controls.ravel()[:, None] - boundaries)) >= 32
    with pytest.raises(ValueError, match='not a whole number'):
        decoherence.step_positions(1500)
    with pytest.raises(ValueError, match='do not fit'):
        decoherence.step_positions(1536, min_control_dist=47)


def measure(gains, flags, **kwargs):
    boundaries, controls = decoherence.step_positions(NBLOCKS * NCHANS)
    return decoherence.measure_steps(gains, flags, FREQS, np.concatenate([boundaries, controls.ravel()]), boundaries, **kwargs)


def test_measure_steps():
    rng = np.random.default_rng(1)
    x = np.linspace(-1, 1, len(FREQS))
    bandpass = .1 * x - .2 * x**2 + .01 * np.cos(2 * np.pi * 300e-9 * FREQS + 1)  # with a ripple at a delay that the fit includes
    phases = np.exp(2j * np.pi * rng.uniform(size=(6, len(FREQS))))
    gains = {(0, 'Jee'): np.exp(bandpass - .1 * np.repeat(PATTERN1, NCHANS)) * phases, (0, 'Jnn'): np.exp(-.3 * np.repeat(PATTERN1, NCHANS)) * phases,
             (1, 'Jee'): phases}
    flags = {ant: np.broadcast_to(FM | TOP, (6, len(FREQS))).copy() for ant in gains}
    for ant in [(0, 'Jee'), (0, 'Jnn')]:
        flags[ant][1, 9 * NCHANS - 2:9 * NCHANS + 2] = True
        flags[ant][2, 9 * NCHANS - 20:9 * NCHANS + 20] = True
        flags[ant][3] = True
        gains[ant][4, [700, 701]] = 0, np.nan  # unusable without being flagged
    flags[0, 'Jnn'][5] = True
    antnums, steps, weights, n_spectra = measure(gains, flags)
    assert antnums == [0, 1]
    assert steps.shape == weights.shape == (2, 6, 15 + 80)
    np.testing.assert_array_equal(n_spectra[0], [2, 2, 2, 0, 2, 1])
    expected = -np.diff(PATTERN1)[MEASURABLE]
    np.testing.assert_allclose(steps[0, [0, 1, 4]][:, MEASURABLE], .2 * np.tile(expected, (3, 1)), atol=1e-6)  # the mean of two spectra
    np.testing.assert_allclose(steps[0, 5, MEASURABLE], .1 * expected, atol=1e-6)
    assert np.all(weights[0, 3] == 0) and np.all(steps[0, 3] == 0)
    np.testing.assert_allclose(weights[0, 0, MEASURABLE], 2 * weights[0, 5, MEASURABLE])
    # flags next to a boundary reduce the weight of its step, and hide it when there are enough of them
    assert .1 < weights[0, 1, 8] / weights[0, 0, 8] < .5
    assert weights[0, 2, 8] / weights[0, 0, 8] < 2e-3
    assert np.all(weights[:, :, [3, 4, 14]] < 1e-3 * weights[0, 0, 8])
    # decoherence doesn't enter the control positions, whatever its size
    good = weights[0, 0, 15:] > .1 * weights[0, 0, 8]
    assert np.sum(good) > 60
    np.testing.assert_allclose(steps[0, 0, 15:][good], 0, atol=1e-6)


def test_steps_are_joint_least_squares():
    '''The steps at the boundaries are those of one simultaneous fit of the smooth modes and every step in the band, with weights that are its errors.'''
    rng = np.random.default_rng(2)
    boundaries, controls = decoherence.step_positions(NBLOCKS * NCHANS)
    gains = {(0, 'Jee'): np.exp(rng.normal(size=(1, len(FREQS))) * .01 + .1j)}
    flags = {(0, 'Jee'): (FM | TOP | (rng.uniform(size=len(FREQS)) < .2))[None]}
    _, steps, weights, _ = measure(gains, flags)
    chans = np.flatnonzero(~flags[0, 'Jee'][0] & (FREQS > 100e6))
    modes = dspec.dpss_operator(FREQS[chans[0]:chans[-1] + 1], [0], [500e-9], eigenval_cutoff=[1e-12])[0].real[chans - chans[0]]
    logamp = np.log(np.abs(gains[0, 'Jee'][0, chans]))
    design = np.hstack([modes, chans[:, None] >= boundaries[5:14]])
    np.testing.assert_allclose(steps[0, 0, 5:14], np.linalg.lstsq(design, logamp, rcond=1e-10)[0][-9:], atol=1e-7)
    np.testing.assert_allclose(weights[0, 0, 5:14], 1 / np.diag(np.linalg.pinv(design.T @ design, rcond=1e-10))[-9:], rtol=1e-4)
    # a control position's step is fit along with those at the boundaries and at the same place in the other blocks
    blocks = np.arange(6, 15)
    design = np.hstack([modes, chans[:, None] >= controls[blocks, 2], chans[:, None] >= boundaries[5:14]])
    if controls[5, 2] > chans[0]:
        design = np.hstack([design, chans[:, None] >= controls[5, 2]])
    expected = np.linalg.lstsq(design, logamp, rcond=1e-10)[0][modes.shape[1]:modes.shape[1] + len(blocks)]
    np.testing.assert_allclose(steps[0, 0, 15:].reshape(controls.shape)[blocks, 2], expected, atol=1e-5)


def test_fitting_steps_is_fitting_gains():
    '''Fitting an amplitude times a pattern to the steps is the same as fitting it to the gains along with their bandpass.'''
    rng = np.random.default_rng(4)
    logamp = rng.normal(size=len(FREQS)) * .01 - .03 * np.repeat(PATTERN1, NCHANS)
    chans = np.flatnonzero(~FM & ~TOP & (FREQS > 100e6))
    modes = dspec.dpss_operator(FREQS[chans], [0], [500e-9], eigenval_cutoff=[1e-12])[0].real
    from_gains = np.linalg.lstsq(np.hstack([modes, -np.repeat(PATTERN1, NCHANS)[chans, None]]), logamp[chans], rcond=1e-10)[0][-1]
    _, steps, weights, _ = measure({(0, 'Jee'): np.exp(logamp)[None] + 0j}, {(0, 'Jee'): (FM | TOP)[None]})
    pattern, high = -np.diff(PATTERN1)[5:14], slice(5, 14)
    from_steps = np.sum(weights[0, 0, high] * pattern * steps[0, 0, high]) / np.sum(weights[0, 0, high] * pattern**2)
    err = .01 / np.sqrt(np.sum(weights[0, 0, high] * pattern**2))
    assert np.abs(from_steps - from_gains) < .3 * err  # not exactly the same because the errors of different steps are only nearly independent
    assert np.abs(from_gains - .03) < .005


def test_with_control_sets():
    vals = np.arange(3 + 4 * 2)  # 4 blocks with 2 control positions each
    arranged = decoherence.with_control_sets(vals, 4)
    np.testing.assert_array_equal(arranged, [[0, 1, 2], [3, 5, 7], [4, 6, 8], [5, 7, 9], [6, 8, 10]])


def test_nested_windows():
    windows = decoherence.nested_windows(5)
    assert [len(window) for window in windows] == [5, 3, 2, 2, 1, 1, 1]
    assert [len(window) for window in decoherence.nested_windows(1)] == [1]


def test_merge_clusters():
    rng = np.random.default_rng(0)
    truth = np.repeat([0, 1, 2, 1, 0], 8)  # the third is the sum of the other two, and the first two come back
    patterns = np.zeros((3, 12))
    patterns[0, :6], patterns[1, 3:9] = 1, 1
    patterns[2] = patterns[0] + patterns[1]
    steps = .2 * rng.normal(size=(40, 11, 12))
    steps[:, 0] += patterns[truth]
    weights = rng.uniform(.5, 1, size=steps.shape)
    weights[5, :, 3] = 0
    clusters = decoherence.merge_clusters(steps, weights, 4., neighbors_only=True)
    assert [list(c) for c in clusters] == [list(range(k * 8, k * 8 + 8)) for k in range(5)]
    clusters = decoherence.merge_clusters(steps, weights, 4., neighbors_only=False, clusters=clusters)
    assert sorted(list(c) for c in clusters) == sorted(list(np.flatnonzero(truth == k)) for k in range(3))
    steps[:, 0] -= patterns[truth]
    assert len(decoherence.merge_clusters(steps, weights, 4., neighbors_only=True)) == 1


def test_assign_patterns():
    rng = np.random.default_rng(0)
    patterns = np.eye(12)[:3]
    truth = np.repeat([0, -1, 1, 0, -1, 1], [20, 1, 30, 2, 17, 30])  # -1 is no decoherence
    steps = .1 * rng.normal(size=(100, 11, 12))
    steps[:, 0] += np.where(truth[:, None] >= 0, patterns[truth], 0)
    index, refit = decoherence.assign_patterns(steps, np.ones(steps.shape), patterns + .1, 5)
    np.testing.assert_array_equal(index, truth)
    assert refit.shape == (2, 12)  # no integration has the third pattern
    np.testing.assert_allclose(refit, patterns[:2], atol=.1)
    index, refit = decoherence.assign_patterns(steps, np.ones(steps.shape), patterns + .1, 30)  # the first has 22 integrations
    assert np.array_equal(index == 0, truth == 1) and len(refit) == 1
    index, refit = decoherence.assign_patterns(steps, np.ones(steps.shape), patterns + .1, 100)
    assert np.all(index == -1) and refit.shape == (0, 12)


def test_separate_strengths():
    rng = np.random.default_rng(0)
    patterns = np.eye(12)[:2]
    found = np.repeat([0, 1, 2, -1, 1], [20, 30, 25, 5, 20])  # the second is a weaker version of the first
    truth, strength = np.array([0, 0, 1, -1])[found], np.array([1.2, .7, 1, 0])[found]
    steps = .02 * rng.normal(size=(100, 11, 12))
    steps[:, 0] += strength[:, None] * np.where(truth[:, None] >= 0, patterns[truth], 0)
    cuts = decoherence._Cuts(5., 70)
    periods = np.array_split(np.arange(100), 10)
    levels = np.array([1.2, .7, 1])[:, None] * patterns[[0, 0, 1]]
    index, refit, strengths = decoherence.separate_strengths(steps, np.ones(steps.shape), found, levels, periods, cuts, cuts)
    np.testing.assert_array_equal(index, truth)
    assert np.mean(strengths[index == 0]) == pytest.approx(1, abs=.02)  # the average strength is in the pattern
    np.testing.assert_allclose(strengths[:, None] * refit[index], strength[:, None] * patterns[truth], atol=.03)


def test_losses_from_steps():
    wgts, bands = np.array([96, 96, 0, 50, 96, 96]), np.array([0, 0, 0, 1, 1, 1])
    errs = np.array([.001, np.inf, np.inf, .001, .001])
    losses = decoherence.losses_from_steps(np.array([-.1, 0, 0, .2, -.05]), errs, .005, wgts, bands)
    np.testing.assert_allclose(losses, [0, .1, np.nan, .2, 0, .05])
    errs[3] = .01  # an unknown step cuts off the shorter side of the band
    losses = decoherence.losses_from_steps(np.array([-.1, 0, 0, .2, -.05]), errs, .005, wgts, bands)
    np.testing.assert_allclose(losses, [0, .1, np.nan, np.nan, 0, .05])


def test_no_decoherence(capsys):
    for seed in range(3):
        gains, flags, ant_to_SNAP = simulate_gains({}, n_unaffected=12, seed=seed)
        night = decoherence.estimate_night_decoherence(gains, flags, ant_to_SNAP, FREQS, TIMES, verbose=True, **KWARGS)
        assert '0 SNAPs have steps' in capsys.readouterr().out
        assert not night.has_decoherence and np.all(night.group == -1) and not np.any(night.flagged)
        for SNAP in night.SNAPs:
            check(night, SNAP, np.zeros(NBLOCKS), 0)


def test_one_pattern(capsys):
    amplitudes = {'heraNode5Snap0': .1, 'heraNode5Snap1': .06, 'SNPC000100[N06]': .08, 'SNPC000036[N06]': .01}  # the last can't establish a pattern
    gains, flags, ant_to_SNAP = simulate_gains({SNAP: amp * PATTERN1 for SNAP, amp in amplitudes.items()})
    flags[0, 'Jee'][:] = True  # a flagged antenna doesn't enter
    flags[100, 'Jee'], gains[100, 'Jee'] = np.ones_like(flags[0, 'Jee']), gains[0, 'Jee']  # nor need it have a SNAP
    night = decoherence.estimate_night_decoherence(gains, flags, ant_to_SNAP, FREQS, TIMES, verbose=True, **KWARGS)
    assert '4 SNAPs have decoherence in total' in capsys.readouterr().out
    assert len(night.pattern_losses) == 1 and np.all(night.pattern_index == 0) and not np.any(night.flagged)
    assert night.n_spectra[night.SNAPs.index('heraNode5Snap0'), 0] == 3
    for s, SNAP in enumerate(night.SNAPs):
        check(night, SNAP, amplitudes.get(SNAP, 0) * PATTERN1, .003)
        if SNAP in amplitudes:
            assert np.all(np.abs(night.amplitudes[s] - amplitudes[SNAP]) < 5 * night.amplitude_errs[s])
    again = decoherence.estimate_night_decoherence(gains, flags, ant_to_SNAP, FREQS, TIMES, **KWARGS)
    np.testing.assert_array_equal(again.amplitudes, night.amplitudes)  # nothing in the estimate is random


def test_a_single_SNAP():
    gains, flags, ant_to_SNAP = simulate_gains({'heraNode5Snap0': .05 * PATTERN1})
    night = decoherence.estimate_night_decoherence(gains, flags, ant_to_SNAP, FREQS, TIMES, **KWARGS)
    assert np.sum(night.group >= 0) == 1 and not np.any(night.flagged)
    check(night, 'heraNode5Snap0', .05 * PATTERN1, .004)


def test_flagging_large_losses(capsys):
    '''A SNAP is flagged only while it loses more than max_loss in some block, and its pattern still helps the others.'''
    strength = np.where(np.arange(NTIMES) < 80, 1, .5)[:, None]
    losses = {'heraNode5Snap0': .15 * strength * PATTERN1, 'heraNode5Snap1': .05 * PATTERN1}
    gains, flags, ant_to_SNAP = simulate_gains(losses)
    night = decoherence.estimate_night_decoherence(gains, flags, ant_to_SNAP, FREQS, TIMES, verbose=True, **KWARGS)
    assert '(1 SNAPs)' in capsys.readouterr().out
    flagged = night.flagged[night.SNAPs.index('heraNode5Snap0')]
    np.testing.assert_array_equal(flagged, np.arange(NTIMES) < 80)
    assert not np.any(night.flagged[night.SNAPs.index('heraNode5Snap1')])
    for SNAP, loss in losses.items():
        check(night, SNAP, loss, .006)
    night = decoherence.estimate_night_decoherence(gains, flags, ant_to_SNAP, FREQS, TIMES, max_loss=.2, **KWARGS)
    assert not np.any(night.flagged)  # the strength changes, but not the pattern


def test_steps_from_one_antenna(capsys):
    '''Steps that only one antenna of a SNAP has may be structure in its bandpass, so they aren't corrected and the SNAP is flagged while it has
    them. The same goes for a SNAP's only antenna, where there's no way to know, unless it follows a pattern that other SNAPs have.'''
    loss = .05 * np.repeat(PATTERN1, NCHANS)
    gains, flags, ant_to_SNAP = simulate_gains({}, n_unaffected=12)
    for pol in ['Jee', 'Jnn']:
        gains[0, pol] *= np.exp(-loss)
    night = decoherence.estimate_night_decoherence(gains, flags, ant_to_SNAP, FREQS, TIMES, **KWARGS)
    assert [SNAP for SNAP, group in zip(night.SNAPs, night.group) if group >= 0] == [ant_to_SNAP[0]]
    assert np.all(night.flagged[night.SNAPs.index(ant_to_SNAP[0])]) and np.sum(night.flagged) == NTIMES
    for pol in ['Jee', 'Jnn']:  # the SNAP's other antenna can't say otherwise, and the loss stops
        flags[1, pol][:] = True
        gains[0, pol][100:] *= np.exp(loss)
    night = decoherence.estimate_night_decoherence(gains, flags, ant_to_SNAP, FREQS, TIMES, verbose=True, **KWARGS)
    assert f'antennas left out: {ant_to_SNAP[0]}.' in capsys.readouterr().out
    assert [SNAP for SNAP, group in zip(night.SNAPs, night.group) if group >= 0] == [ant_to_SNAP[0]]
    np.testing.assert_array_equal(night.flagged[night.SNAPs.index(ant_to_SNAP[0])], np.arange(NTIMES) <= 100)  # and the integration after the change
    for pol in ['Jee', 'Jnn']:
        gains[0, pol][100:] *= np.exp(-loss)
    for antnum in [2, 3]:
        for pol in ['Jee', 'Jnn']:
            gains[antnum, pol] *= np.exp(-loss)
    night = decoherence.estimate_night_decoherence(gains, flags, ant_to_SNAP, FREQS, TIMES, **KWARGS)
    assert [SNAP for SNAP, group in zip(night.SNAPs, night.group) if group >= 0] == [ant_to_SNAP[0], ant_to_SNAP[2]]
    assert not np.any(night.flagged)


def test_patterns_from_one_antenna():
    '''Each pattern that only one SNAP has must be seen with any one of its antennas left out, or the SNAP is flagged while it has it. That
    goes for steps that two of its antennas have at different times, and for one antenna's steps at times when the others have none.'''
    own_steps = [.05 * np.repeat(pattern, NCHANS) for pattern in (PATTERN1, PATTERN2)]
    tinds = np.arange(NTIMES)
    gains, flags, ant_to_SNAP = simulate_gains({}, n_unaffected=12, n_ants_per_SNAP=3)
    for pol in ['Jee', 'Jnn']:
        gains[0, pol][:60] *= np.exp(-own_steps[0])
        gains[1, pol][90:] *= np.exp(-own_steps[1])
    night = decoherence.estimate_night_decoherence(gains, flags, ant_to_SNAP, FREQS, TIMES, **KWARGS)
    flagged = night.flagged[night.SNAPs.index(ant_to_SNAP[0])]
    np.testing.assert_array_equal(flagged, (tinds <= 60) | (tinds >= 89))  # and the integrations next to each change
    assert np.sum(night.group >= 0) == 1 and np.sum(night.flagged) == np.sum(flagged)
    # every antenna of a SNAP loses 5% for a while, and one of them has steps of its own all night
    event = (tinds >= 90) & (tinds < 130)
    gains, flags, ant_to_SNAP = simulate_gains({'heraNode5Snap0': .05 * event[:, None] * PATTERN2}, n_unaffected=12, n_ants_per_SNAP=3)
    for pol in ['Jee', 'Jnn']:
        gains[0, pol] *= np.exp(-own_steps[0])
    night = decoherence.estimate_night_decoherence(gains, flags, ant_to_SNAP, FREQS, TIMES, **KWARGS)
    assert len(night.pattern_losses) == 2 and np.sum(night.group >= 0) == 1
    np.testing.assert_array_equal(night.flagged[night.SNAPs.index('heraNode5Snap0')], ~event | (tinds == 90) | (tinds == 129))


def test_many_patterns():
    '''A night of X-engines that start and stop losing data one at a time, coming back to no decoherence, with a pattern that is the sum of others.'''
    single = np.zeros((3, NBLOCKS))
    single[0, [2, 6]], single[1, [3, 9]], single[2, [0, 12]] = 1, 1, .5
    states = np.array([single[0], single[1], single[0] + single[1], np.zeros(NBLOCKS), single[2], single[0]])
    truth = states[np.repeat(np.arange(6), 25)]
    amplitudes = {'heraNode5Snap0': .1, 'heraNode5Snap1': .06, 'SNPC000100[N06]': .08}
    gains, flags, ant_to_SNAP = simulate_gains({SNAP: amp * truth for SNAP, amp in amplitudes.items()})
    night = decoherence.estimate_night_decoherence(gains, flags, ant_to_SNAP, FREQS, TIMES, **KWARGS)
    assert len(night.pattern_losses) == 4 and np.sum(night.group >= 0) == 3
    np.testing.assert_array_equal(np.flatnonzero(np.diff(night.pattern_index[0])) + 1, [25, 50, 75, 100, 125])
    assert night.pattern_index[0, 0] == night.pattern_index[0, -1] and np.all(night.pattern_index[0, 75:100] == -1)
    assert np.sum(night.flagged) == 3 * 10
    for SNAP, amp in amplitudes.items():
        check(night, SNAP, amp * truth, .008)


def test_losses_that_average_out():
    '''Half of the night each block loses as much as it doesn't in the other half, so that no block is lossier than another on average.'''
    first = np.zeros(NBLOCKS)
    first[::2] = 1
    truth = np.where(np.arange(NTIMES)[:, None] < NTIMES // 2, first, 1 - first)
    gains, flags, ant_to_SNAP = simulate_gains({f'heraNode5Snap{i}': amp * truth for i, amp in enumerate([.06, .04, .03])})
    night = decoherence.estimate_night_decoherence(gains, flags, ant_to_SNAP, FREQS, TIMES, **KWARGS)
    assert np.sum(night.group >= 0) == 3
    for i, amp in enumerate([.06, .04, .03]):
        check(night, f'heraNode5Snap{i}', amp * truth, .006)


def test_two_groups_and_changing_amplitudes():
    '''Two sets of SNAPs with patterns of their own, one of which changes, and a SNAP whose amplitude changes while its pattern doesn't.'''
    early = (np.arange(NTIMES) < 60)[:, None]
    losses = {'heraNode5Snap0': .1 * PATTERN1, 'heraNode5Snap1': np.where(early, .08, .04) * PATTERN1,
              'heraNode6Snap0': .09 * np.where(early, PATTERN2, PATTERN1[::-1]), 'heraNode6Snap1': .05 * np.where(early, PATTERN2, PATTERN1[::-1])}
    losses = {SNAP: np.broadcast_to(loss, (NTIMES, NBLOCKS)).copy() for SNAP, loss in losses.items()}
    for loss in losses.values():  # keep one block of each band without losses at all times
        loss[:, [0, 5]] = 0
    gains, flags, ant_to_SNAP = simulate_gains(losses)
    night = decoherence.estimate_night_decoherence(gains, flags, ant_to_SNAP, FREQS, TIMES, **KWARGS)
    groups = {SNAP: night.group[night.SNAPs.index(SNAP)] for SNAP in losses}
    assert groups['heraNode5Snap0'] == groups['heraNode5Snap1'] != groups['heraNode6Snap0'] == groups['heraNode6Snap1']
    assert np.sum(night.group >= 0) == 4
    not_near_change = np.abs(np.arange(NTIMES) - 60) > 5
    for SNAP, loss in losses.items():
        estimate, flagged = night.log_suppression(SNAP), night.flagged[night.SNAPs.index(SNAP)]
        use = ~flagged & not_near_change  # an amplitude changes at the edge of a period, not at an integration
        np.testing.assert_allclose(estimate[use][:, BLOCKS], loss[use][:, BLOCKS], atol=.008)


def test_changing_strength():
    '''The loss of every SNAP halves, and later its pattern changes. Only the second is another pattern, and SNAPs are only flagged there.'''
    t = np.arange(NTIMES)[:, None]
    truth = np.where(t < 63, PATTERN1, np.where(t < 110, .5 * PATTERN1, PATTERN2))
    amplitudes = {'heraNode5Snap0': .1, 'heraNode5Snap1': .06, 'SNPC000100[N06]': .08, 'SNPC000036[N06]': .008}
    gains, flags, ant_to_SNAP = simulate_gains({SNAP: amp * truth for SNAP, amp in amplitudes.items()})
    night = decoherence.estimate_night_decoherence(gains, flags, ant_to_SNAP, FREQS, TIMES, **KWARGS)
    assert len(night.pattern_losses) == 2
    np.testing.assert_array_equal(np.flatnonzero(np.diff(night.pattern_index[0])) + 1, [110])
    for SNAP, amp in amplitudes.items():
        check(night, SNAP, amp * truth, .008)
        flagged = np.flatnonzero(night.flagged[night.SNAPs.index(SNAP)])
        np.testing.assert_array_equal(flagged, [109, 110])


def test_levels():
    '''A change in the loss that all of a band's blocks share shows in the band's level, which counts only if it stands out from the level's drifts.'''
    truth = np.where(np.arange(NTIMES)[:, None] < 70, PATTERN1, PATTERN2 + .4 * (np.arange(NBLOCKS) >= 5))
    amplitudes = {'heraNode5Snap0': .1, 'heraNode5Snap1': .08, 'SNPC000100[N06]': .06}
    for drift, expected in [(0, .4), (.04, 0)]:
        gains, flags, ant_to_SNAP = simulate_gains({SNAP: amp * truth for SNAP, amp in amplitudes.items()})
        rng = np.random.default_rng(0)
        for antnum in ant_to_SNAP:
            wander = np.cumsum(rng.normal(size=NTIMES)) * drift
            for pol in ['Jee', 'Jnn']:
                gains[antnum, pol] *= np.exp(wander)[:, None]
        night = decoherence.estimate_night_decoherence(gains, flags, ant_to_SNAP, FREQS, TIMES, max_loss=.2, **KWARGS)
        np.testing.assert_array_equal(np.flatnonzero(np.diff(night.pattern_index[0])) + 1, [70])
        for SNAP, amp in amplitudes.items():
            losses = night.log_suppression(SNAP)
            np.testing.assert_allclose(losses[80, [0, 3]], 0, atol=.004)
            np.testing.assert_allclose(losses[80, [8, 13]], amp * expected, atol=.006)
            np.testing.assert_allclose(losses[10, [5, 8]], 0, atol=.004)


def test_pooled_level_jumps():
    '''The jumps in a band's level between the same two patterns are tested together, so a difference that no single change shows
    significantly is found, and one that isn't there is not.'''
    rng = np.random.default_rng(1)
    index = (np.arange(400) // 40) % 2  # nine changes between two patterns
    amplitudes = np.array([1., 1, 1, 0, 0, 0, 0, 0])
    levels = .01 * rng.normal(size=(8, 400, 2))
    levels[:3, :, 0] -= .012 * index  # pattern 1 loses 1.2% more in the first band
    out = decoherence._pattern_levels(levels, amplitudes, index, 2, 8, 5.0)
    np.testing.assert_allclose(out[1, 0] - out[0, 0], .012, atol=.004)
    np.testing.assert_array_equal(out[:, 1], 0)
    # the first change alone isn't enough
    np.testing.assert_array_equal(decoherence._pattern_levels(levels[:, :80], amplitudes, index[:80], 2, 8, 5.0), 0)


def test_integration_wrongly_without_decoherence(monkeypatch):
    '''An integration found to have no decoherence, in gains that still have its steps, can't make the least lossy block gain signal.'''
    truth = np.where(np.arange(NTIMES)[:, None] < 70, PATTERN1, PATTERN2)
    amplitudes = {'heraNode5Snap0': .1, 'heraNode5Snap1': .08, 'SNPC000100[N06]': .06}
    gains, flags, ant_to_SNAP = simulate_gains({SNAP: amp * truth for SNAP, amp in amplitudes.items()})
    find_decoherence = decoherence.find_decoherence

    def without_one_integration(*args, **kwargs):
        found = find_decoherence(*args, **kwargs)
        found['pattern_index'][0, 30] = -1
        found['amplitudes'][:, 30] = 0
        return found

    monkeypatch.setattr(decoherence, 'find_decoherence', without_one_integration)
    night = decoherence.estimate_night_decoherence(gains, flags, ant_to_SNAP, FREQS, TIMES, max_loss=.2, **KWARGS)
    assert night.pattern_index[0, 30] == -1
    for SNAP, amp in amplitudes.items():
        check(night, SNAP, amp * truth, atol=.004)


def test_hidden_boundary():
    '''Blocks that flags cut off from the rest of their band are flagged for SNAPs with decoherence alone.'''
    gains, flags, ant_to_SNAP = simulate_gains({'heraNode5Snap0': .1 * PATTERN1, 'heraNode5Snap1': .06 * PATTERN1})
    for ant in flags:
        flags[ant][:, 13 * NCHANS - 20:13 * NCHANS + 20] = True
    night = decoherence.estimate_night_decoherence(gains, flags, ant_to_SNAP, FREQS, TIMES, **KWARGS)
    losses = night.log_suppression('heraNode5Snap0')
    assert np.all(np.isnan(losses[:, 13:15]))
    np.testing.assert_allclose(losses[:, 5:13], .1 * np.tile(PATTERN1[5:13], (NTIMES, 1)), atol=.004)
    assert np.all(night.log_suppression('heraNode7Snap0')[:, 5:15] == 0)


def test_to_SNAPDecoherence(tmp_path):
    truth = np.where(np.arange(NTIMES)[:, None] < 100, PATTERN1, PATTERN2)
    gains, flags, ant_to_SNAP = simulate_gains({'heraNode5Snap0': .1 * truth, 'heraNode5Snap1': .06 * truth}, noise=1e-4)
    night = decoherence.estimate_night_decoherence(gains, flags, ant_to_SNAP, FREQS, TIMES, **KWARGS)
    tinds = np.arange(95, 105)
    night.to_SNAPDecoherence(tinds, history='test').write(str(tmp_path / 'test.snap_decoherence.h5'))
    sd = io.SNAPDecoherence.read(str(tmp_path / 'test.snap_decoherence.h5'))
    assert sd.SNAPs == night.SNAPs and sd.ant_to_SNAP_dict == ant_to_SNAP
    np.testing.assert_allclose(sd.times, TIMES[tinds], rtol=0, atol=1e-8)
    np.testing.assert_allclose(sd._band_edges, [[FREQS[0], FREQS[4 * NCHANS - 1]], [FREQS[5 * NCHANS], FREQS[15 * NCHANS - 1]]])
    assert sd._edge_blocks == [0, 3, 5, 14]
    assert sd._estimator_kwargs['new_pattern_significance'] == 5

    # dividing out the losses leaves gains that are continuous across every boundary and across the change of pattern, and putting them back recovers the original
    cleaned = sd.correct_gains({ant: gains[ant][tinds] for ant in gains})
    for ant in cleaned:
        ratio = np.abs(cleaned[ant][[2, 7]]) / np.abs(cleaned[ant][2])[2 * NCHANS]
        for block in list(range(1, 4)) + list(range(6, 15)):
            edge = np.log(np.mean(ratio[:, block * NCHANS:block * NCHANS + 4], axis=1) / np.mean(ratio[:, block * NCHANS - 4:block * NCHANS], axis=1))
            assert np.all(np.abs(edge) < .004)
        np.testing.assert_allclose(ratio[1][~FM & ~TOP], ratio[0][~FM & ~TOP], rtol=.004)
    restored = sd.correct_gains(cleaned, inverse=True)
    np.testing.assert_allclose(restored[0, 'Jee'], gains[0, 'Jee'][tinds])

    # errors are finite only for losses, and flagged integrations are unmeasured
    assert np.all(np.isnan(sd.decoherence['heraNode5Snap0'][[4, 5]]))
    assert np.all(np.isnan(sd._log_suppression_sigma['heraNode7Snap0']))
    assert np.all(np.isfinite(sd._log_suppression_sigma['heraNode5Snap0'][0, 5:15]))


def test_errors():
    gains, flags, ant_to_SNAP = simulate_gains({}, n_unaffected=3)
    del ant_to_SNAP[0]
    with pytest.raises(ValueError, match='missing antennas'):
        decoherence.estimate_night_decoherence(gains, flags, ant_to_SNAP, FREQS, TIMES)
    with pytest.raises(ValueError, match='All gains are flagged'):
        decoherence.estimate_night_decoherence(gains, {ant: np.ones_like(flags[ant]) for ant in flags}, ant_to_SNAP, FREQS, TIMES)
