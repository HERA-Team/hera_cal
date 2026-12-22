# -*- coding: utf-8 -*-
# Copyright 2026 the HERA Project
# Licensed under the MIT License

'''Night-level estimation of per-SNAP decoherence from a whole night of calibration gains.

When a SNAP's data are missing or stale at an X-engine for a fraction p of an integration, every cross-correlation between
that SNAP and another one loses that fraction of its signal in the X-engine's block of channels. Gains solved on inter-SNAP
baselines (see skycal) absorb the loss, so ln|g| of every antenna on the SNAP has a step at the boundary between two blocks that
lost different amounts.

HERA has 32 X-engines, two for each block of channels (even and odd time samples), which can start or stop losing data independently.
So a night can have any number of patterns of loss over the blocks, they can be sums of each other, and different SNAPs can have
different ones. The model is that at each integration a SNAP either has no decoherence or follows one pattern,

    step(SNAP, integration, boundary) = amplitude(SNAP, stretch of time) * pattern(boundary),

where the amplitude is the same for all of a SNAP's antennas and constant over each stretch of time. Stretches are built from
short periods (shortest_period), merged until neighboring ones differ significantly, and they end wherever the pattern changes.
The amplitude isn't fit at every integration, where its error is typically as large as it is. estimate_night_decoherence fits the
model in two passes:
    1. measure_steps: for each antenna-polarization and integration, fit a smooth bandpass plus a free step at every block
       boundary. Average the steps over each SNAP, keeping their errors.
    2. find_SNAPs_with_steps, group_SNAPs, and merge_clusters: find the SNAPs whose steps stand out, sort them into groups that share
       the same steps over time, and cluster the integrations of each group into patterns. If only one SNAP has a pattern, it has to be
       seen with any one of that SNAP's antennas left out, since decoherence affects all of them. If it isn't, or if the SNAP has only one
       working antenna and there's no way to tell, the SNAP is flagged while it has that pattern. It is corrected as usual if it follows
       one that other SNAPs have.
    3. assign_patterns and separate_strengths: fit every integration with each of its group's patterns and with none. A pattern is the ratios
       between the steps at different boundaries, so when all of them get stronger or weaker together it is still the same pattern.
    4. fit_SNAP_amplitudes: fit every SNAP with every group's patterns, including SNAPs not found in step 2.
Steps 3 and 4 work from the steps measured in step 1, without going back to the gains. Both fits are linear with a free bandpass, so
the steps and their errors hold what the gains say about an amplitude: the weighted average, over boundaries, of the measured step
divided by the pattern's.

Every decision compares a statistic of the steps at the block boundaries with the same statistic at control positions inside the
blocks, where decoherence can't make a step but noise and structure in the bandpass can. To make that automatic, steps are kept in
arrays whose second-to-last axis is the block boundaries first, and then sets of control positions shaped like them.
'''

import numpy as np
import warnings
from scipy import stats
from hera_filters import dspec

from . import io


def step_positions(nfreqs, nchans_per_block=96, min_control_dist=32, n_controls_per_block=5):
    '''Channels at which steps are measured. A step at channel c is between channels c - 1 and c.

    Arguments:
        nfreqs: number of frequency channels, a whole number of X-engine blocks
        nchans_per_block: channels per X-engine block
        min_control_dist: fewest channels between a control position and a block boundary
        n_controls_per_block: number of control positions in each block, spread evenly over the rest of it

    Returns:
        boundaries: (Nblocks - 1,) int array of the first channel of each block but the first
        controls: (Nblocks, n_controls_per_block) int array of the control positions in each block
    '''
    if nfreqs % nchans_per_block != 0:
        raise ValueError(f'{nfreqs} channels is not a whole number of {nchans_per_block}-channel X-engine blocks.')
    if nchans_per_block < 2 * min_control_dist + n_controls_per_block - 1:
        raise ValueError(f'{n_controls_per_block} control positions at least {min_control_dist} channels from a boundary '
                         f'do not fit in a {nchans_per_block}-channel block.')
    nblocks = nfreqs // nchans_per_block
    offsets = np.round(np.linspace(min_control_dist, nchans_per_block - min_control_dist, n_controls_per_block)).astype(int)
    return nchans_per_block * np.arange(1, nblocks), nchans_per_block * np.arange(nblocks)[:, None] + offsets[None, :]


def _step_fit(dpss_modes, steps, usable, groups):
    '''The linear least-squares fit, over the usable channels, of smooth modes plus steps, with the smooth modes' coefficients
    solved for and eliminated.

    Arguments:
        dpss_modes: (Nchans, Nmodes) array
        steps: (Nchans, Nsteps) array with a step from 0 to 1 in each column
        usable: (Nchans,) boolean array
        groups: list of (measured, others) pairs of index arrays into steps. Each pair is a separate fit of all its steps
            at once, from which the measured ones are kept.

    Returns:
        fit_matrix: (Nsteps, Nusable) array that turns a spectrum into the sizes of its steps
        errs: (Nsteps,) errors of those sizes for independent noise of 1 in every channel
    '''
    # an orthonormal basis for the smooth modes on the usable channels, and what is left of each step function once they are fit out
    modes, sing_vals, _ = np.linalg.svd(dpss_modes[usable], full_matrices=False)
    modes = modes[:, sing_vals > 1e-6 * sing_vals[0]]  # the rest are modes confined to flagged channels
    unsmooth_steps = steps[usable] - modes @ (modes.T @ steps[usable])
    normal_mat = unsmooth_steps.T @ unsmooth_steps
    fit_matrix, errs = np.zeros((steps.shape[1], np.sum(usable))), np.full(steps.shape[1], np.inf)
    # each group's steps are fit together, by least squares on what is left of them
    for measured, others in groups:
        inds = np.concatenate([measured, others])
        eigvals, eigvecs = np.linalg.eigh(normal_mat[np.ix_(inds, inds)])
        # Steps that flags hide look smooth in the usable channels, so the fit can't determine them. The floor limits the error of any
        # combination of steps to 100 times the noise in a channel, which is far bigger than any step but small enough that rounding
        # errors in the hidden steps don't leak into the others.
        covariance = (eigvecs / np.maximum(eigvals, 1e-4)) @ eigvecs.T
        fit_matrix[measured] = (covariance @ unsmooth_steps[:, inds].T)[:len(measured)]
        errs[measured] = np.sqrt(np.diag(covariance)[:len(measured)])
    return fit_matrix, errs


def measure_steps(gains, flags, freqs, positions, boundaries, band_split_freq=100e6, smoothing_delay=500e-9, eigenval_cutoff=1e-12):
    '''The step in ln|gain| at each position, for every antenna and integration, with its weight. Each antenna-polarization's spectrum is
    fit by linear least squares, separately in each band, with DPSS modes over the whole band plus a step at every one of its block
    boundaries. Steps at control positions come from repeating that fit with one more step in each block. The boundaries' steps are
    in those fits too, so decoherence can't enter the controls.

    Arguments:
        gains: dict mapping (ant, antpol) to (Ntimes, Nfreqs) complex gains
        flags: dict with the same keys of boolean flags. Flagged, non-finite, and zero gains are left out of the fits.
        freqs: (Nfreqs,) channel frequencies in Hz
        positions: (Npositions,) channels at which to measure steps: the boundaries, then the control positions block by block
        boundaries: (Nboundaries,) the block boundaries, from step_positions
        band_split_freq: frequency in Hz dividing the two bands that are fit separately
        smoothing_delay: largest delay of the DPSS modes, in seconds
        eigenval_cutoff: eigenvalue cutoff of the DPSS modes

    Returns:
        antnums: sorted list of antenna numbers
        steps: (Nants, Ntimes, Npositions) array, the mean over each antenna's polarizations, 0 where there are none
        weights: (Nants, Ntimes, Npositions) array of inverse variances, for noise of 1 in every channel of every spectrum. A step that
            flags hide has almost no weight.
        n_spectra: (Nants, Ntimes) number of polarizations
    '''
    # every antenna-polarization is fit on its own, and its steps are added to its antenna's
    ants = list(gains)
    antnums = sorted({ant[0] for ant in ants})
    antnum_inds = np.array([antnums.index(ant[0]) for ant in ants])
    ntimes = len(gains[ants[0]])
    sums, weights = np.zeros((2, len(antnums), ntimes, len(positions)))
    n_spectra = np.zeros((len(antnums), ntimes), dtype=int)
    ever_usable = np.any([np.any(~flags[ant], axis=0) for ant in ants], axis=0)
    # the place of each position within its block: -1 for a boundary, then 0, 1, ... for the block's control positions
    place = np.concatenate([np.full(len(boundaries), -1), np.tile(np.arange((len(positions) - len(boundaries)) // (len(boundaries) + 1)), len(boundaries) + 1)])

    # what each band's fits share: its channels, from the first to the last that is ever usable; the DPSS modes over them; a step
    # function for each of its positions; and which steps are fit together
    bands = []
    for in_band in (freqs < band_split_freq, freqs >= band_split_freq):
        chans = np.flatnonzero(in_band & ever_usable)
        if len(chans) > 0:
            band = slice(chans[0], chans[-1] + 1)
            dpss_modes = dspec.dpss_operator(freqs[band], [0], [smoothing_delay], eigenval_cutoff=[eigenval_cutoff])[0].real
            inds = np.flatnonzero((positions > chans[0]) & (positions <= chans[-1]))
            step_functions = (np.arange(chans[0], chans[-1] + 1)[:, None] >= positions[inds]).astype(float)
            # one fit of the boundaries alone, and then one for each place within a block that has a control position
            groups = [(np.flatnonzero(place[inds] == p), (np.flatnonzero(place[inds] == -1) if p >= 0 else np.array([], dtype=int))) for p in np.unique(place[inds])]
            if len(groups) > 0:
                bands.append((band, dpss_modes, step_functions, groups, inds))

    # the fits, one integration at a time. They are linear, so one fit matrix for a set of usable channels serves every
    # antenna-polarization that has exactly those. A spectrum with no more usable channels than smooth modes isn't fit
    for t in range(ntimes):
        with np.errstate(divide='ignore', invalid='ignore'):
            logamps = np.array([np.where(flags[ant][t], np.nan, np.log(np.abs(gains[ant][t]))) for ant in ants])
        usable = np.isfinite(logamps)
        np.add.at(n_spectra[:, t], antnum_inds, np.any(usable, axis=1))
        for band, dpss_modes, step_functions, groups, inds in bands:
            ants_by_mask = {}  # antennas with the same usable channels share a fit matrix
            for a in np.flatnonzero(np.sum(usable[:, band], axis=1) > dpss_modes.shape[1]):
                ants_by_mask.setdefault(usable[a, band].tobytes(), []).append(a)
            for mask, ant_inds in ants_by_mask.items():
                mask = np.frombuffer(mask, dtype=bool)
                fit_matrix, errs = _step_fit(dpss_modes, step_functions, mask, groups)
                # add each spectrum's steps to its antenna's, weighted by their inverse variances, which depend only on the usable channels
                here = np.ix_(range(len(antnums)), [t], inds)
                fit_sums, counts = np.zeros((len(antnums), len(inds))), np.bincount(antnum_inds[ant_inds], minlength=len(antnums))
                np.add.at(fit_sums, antnum_inds[ant_inds], logamps[ant_inds, band][:, mask] @ fit_matrix.T)
                sums[here] += (fit_sums / errs**2)[:, None]
                weights[here] += (counts[:, None] / errs**2)[:, None]
    return antnums, np.divide(sums, weights, out=np.zeros_like(sums), where=weights > 0), weights, n_spectra


def with_control_sets(vals, nblocks):
    '''Rearrange vals (..., Npositions), in the order of measure_steps, into (..., 1 + Nsets, Nboundaries). Index 0 is the block
    boundaries. The others are sets of control positions: the same place within the block below every boundary, or the block above.'''
    controls = vals[..., nblocks - 1:].reshape(vals.shape[:-1] + (nblocks, -1))
    sets = np.concatenate([controls[..., :-1, :], controls[..., 1:, :]], axis=-1)
    return np.concatenate([vals[..., None, :nblocks - 1], np.moveaxis(sets, -1, -2)], axis=-2)


def _mean(steps, weights, axis):
    '''Weighted mean along an axis, 0 where there is no weight, and its total weight.'''
    total = np.sum(weights, axis=axis)
    return np.divide(np.sum(steps * weights, axis=axis), total, out=np.zeros_like(total), where=total > 0), total


def _averages(steps, weights, windows):
    '''Weighted means over each of a list of sets of times: (N, Ntimes, ...) -> (N, Nwindows, ...), and their total weights.'''
    return [np.moveaxis(arr, 0, 1) for arr in map(np.array, zip(*[_mean(steps[:, inds], weights[:, inds], axis=1) for inds in windows]))]


def _noise_level(steps, weights):
    '''Mean of weight * step^2 over the sets of control positions (..., 1 + Nsets, Nboundaries), inf if there are none. It is 1
    per unit of weight for noise alone, and larger to the extent that structure in the bandpass looks like steps.'''
    n_measured = np.sum(weights[..., 1:, :] > 0, axis=(-2, -1))
    return np.divide(np.sum(weights[..., 1:, :] * steps[..., 1:, :]**2, axis=(-2, -1)), n_measured, out=np.full(np.shape(n_measured), np.inf), where=n_measured > 0)


def _excess(steps, weights, of_mean=False):
    '''Mean of weight * step^2 over the boundaries, relative to the noise level at the control positions. If of_mean, it is instead
    the square of the weighted mean over the boundaries in units of its variance. (..., 1 + Nsets, Nboundaries) -> (...)'''
    if of_mean:
        mean, total = _mean(steps[..., 0, :], weights[..., 0, :], axis=-1)
        power = total * mean**2
    else:
        power = np.sum(weights[..., 0, :] * steps[..., 0, :]**2, axis=-1) / np.maximum(np.sum(weights[..., 0, :] > 0, axis=-1), 1)
    return power / np.maximum(_noise_level(steps, weights), np.finfo(float).tiny)


class _Cuts:
    '''Thresholds for a Gaussian-equivalent significance, given that noise levels come from a finite number of control positions.'''

    def __init__(self, significance, n_controls):
        self.tail_prob, self.n_controls = stats.norm.sf(significance), n_controls

    def excess(self, n_boundaries, n_looks=1):
        '''for a mean square over n_boundaries relative to the noise level, looked at n_looks times'''
        return stats.f.isf(self.tail_prob / n_looks, n_boundaries, self.n_controls)

    def amplitude(self, n_looks=1):
        '''for an amplitude in units of its error'''
        return stats.t.isf(self.tail_prob / n_looks, self.n_controls)


def nested_windows(n):
    '''The whole range(n), then its halves, quarters, and so on, as a list of index arrays. The smallest pieces have one or two elements
    (all of them one if n is a power of two).'''
    windows, n_pieces = [], 1
    while n_pieces <= n:
        windows += np.array_split(np.arange(n), n_pieces)
        n_pieces *= 2
    return windows


def own_significance(steps, weights, cuts):
    '''How much larger the mean square step is at the block boundaries than at the control positions, in the one of a set of nested
    windows of time where that stands out the most, as a multiple of the threshold for significance.

    Arguments:
        steps, weights: (N, Ntimes, 1 + Nsets, Nboundaries) arrays, with the noise level the same at every boundary
        cuts: _Cuts

    Returns:
        significance: (N,) array
    '''
    windows = nested_windows(steps.shape[1])
    return np.max(_excess(*_averages(steps, weights, windows)), axis=1) / cuts.excess(steps.shape[-1], len(windows))


def seen_without_any_antenna(ant_steps, ant_weights, cuts, times=None):
    '''Whether the steps of a SNAP still stand out on their own with any one of its antennas left out. Decoherence affects all of a SNAP's
    antennas, but structure in the bandpass that looks like steps can belong to one.

    Arguments:
        ant_steps, ant_weights: (Nants, Ntimes, 1 + Nsets, Nboundaries) arrays for the antennas on one SNAP
        cuts: _Cuts
        times: indices along the time axis. If given, the steps have to stand out in the average over those times, as the steps of a
            pattern must. Default None looks in a set of nested windows over all times, as find_SNAPs_with_steps does.
    '''
    if len(ant_steps) < 2:
        return False
    rest = [np.array(arr) for arr in zip(*[_mean(np.delete(ant_steps, a, axis=0), np.delete(ant_weights, a, axis=0), axis=0) for a in range(len(ant_steps))])]
    if times is None:
        return bool(np.all(own_significance(*rest, cuts) > 1))
    return bool(np.all(_excess(*_mean(*[arr[:, times] for arr in rest], axis=1)) >= cuts.excess(ant_steps.shape[-1])))


def find_SNAPs_with_steps(steps, weights, cuts):
    '''Find SNAPs whose steps at the block boundaries stand out in any of a set of nested windows of time. Looking in windows finds
    decoherence that lasts for part of the night, or whose steps cancel over the night. A SNAP stands out on its own if its mean
    square step is significantly larger than at its control positions. It stands out with the others if it has a significant
    amplitude on their pattern (the leading principal component of the other SNAPs' steps), which is sensitive to weaker decoherence.

    Arguments:
        steps, weights: (NSNAPs, Ntimes, 1 + Nsets, Nboundaries) arrays, with the noise level the same at every boundary
        cuts: _Cuts

    Returns:
        found: (NSNAPs,) boolean array
        significance: (NSNAPs,) the largest of each SNAP's statistics, as a multiple of its threshold
    '''
    windows = nested_windows(steps.shape[1])
    # on its own: the excess of a SNAP's steps at the boundaries over those at its control positions, in the window where it is largest
    ratio = own_significance(steps, weights, cuts)
    # with the others: in each window, a SNAP's amplitude on the leading principal component of the other SNAPs' steps, with
    # every step in units of its error
    for window in windows:
        means, wgts = _mean(steps[:, window], weights[:, window], axis=1)
        levels = _noise_level(means, wgts)
        normalized = means[:, 0] * np.sqrt(wgts[:, 0] / levels[:, None])
        for s in np.flatnonzero(np.isfinite(levels)):
            others = np.delete(normalized, s, axis=0)
            pattern = np.linalg.eigh(others.T @ others)[1][:, -1]
            pattern *= np.sign(np.sum(others @ pattern))  # most of the weight has a positive amplitude
            ratio[s] = max(ratio[s], normalized[s] @ pattern / cuts.amplitude(len(windows)))
    return ratio > 1, ratio


def _combine(steps, weights, amplitudes):
    '''Combine SNAPs (axis 0) into the steps, and weights, of a SNAP of amplitude 1.'''
    amps = amplitudes.reshape((-1,) + (1,) * (steps.ndim - 1))
    total = np.sum(amps**2 * weights, axis=0)
    return np.divide(np.sum(amps * weights * steps, axis=0), total, out=np.zeros_like(total), where=total > 0), total


def group_SNAPs(steps, weights, found, cuts, max_iter=10):
    '''Sort SNAPs into groups whose steps over time are multiples of one time series. The SNAP with the most significant steps starts a
    group, and every SNAP joins that is a multiple of the group's combined steps in every one of a set of nested windows, with an
    amplitude of its own in each. This repeats for the SNAPs left over.

    Arguments:
        steps, weights: (NSNAPs, Ntimes, 1 + Nsets, Nboundaries) arrays, with the noise level the same for every SNAP and boundary
        found: (NSNAPs,) boolean, the SNAPs to sort
        cuts: _Cuts
        max_iter: limit on the number of times that a group's combined steps and membership are updated

    Returns:
        groups: list of (inds, amplitudes), with the indices of the SNAPs in each group and their relative amplitudes
    '''
    # every SNAP's steps averaged over each of a set of nested windows of time
    windows = nested_windows(steps.shape[1])
    means, wgts = _averages(steps, weights, windows)
    cut = cuts.excess(steps.shape[-1] - 1, len(windows))

    def amplitude(s, series):  # of SNAP s on a (Ntimes, Nboundaries) series
        return np.sum(weights[s, :, 0] * series * steps[s, :, 0]) / max(np.sum(weights[s, :, 0] * series**2), np.finfo(float).tiny)

    def is_multiple(s, series):
        # the SNAP's amplitude on the series in each window, and whether what is left of its steps there is consistent with noise
        in_windows = np.array([_mean(series[window], weights[s, window, 0], axis=0)[0] for window in windows])
        power = np.sum(wgts[s, :, 0] * in_windows**2, axis=1)
        amps = np.divide(np.sum(wgts[s, :, 0] * in_windows * means[s, :, 0], axis=1), power, out=np.zeros_like(power), where=power > 0)
        leftover = means[s].copy()
        leftover[:, 0] -= np.clip(amps, 0, None)[:, None] * in_windows
        return np.all(_excess(leftover, wgts[s]) <= cut)

    # the SNAP with the largest steps of those left starts a group. Then the group's combined series and its members are updated
    # in turn until the members stop changing
    remaining, groups = np.flatnonzero(found), []
    while len(remaining) > 0:
        first = remaining[np.argmax(np.sum(weights[remaining, :, 0] * steps[remaining, :, 0]**2, axis=(1, 2)))]
        inds, amps = np.array([first]), np.ones(1)
        for _ in range(max_iter):
            series = _combine(steps[inds], weights[inds], amps)[0][:, 0]
            new_amps = np.array([amplitude(s, series) for s in remaining])
            joins = np.array([s == first or (amp > 0 and is_multiple(s, series)) for s, amp in zip(remaining, new_amps)])
            converged = np.array_equal(remaining[joins], inds)
            inds, amps = remaining[joins], new_amps[joins]
            if converged:
                break
        groups.append((inds, amps))
        remaining = np.setdiff1d(remaining, inds)
    return groups


def merge_clusters(steps, weights, cut, neighbors_only, clusters=None, of_mean=False):
    '''Agglomerative clustering in time. Starting from clusters of times, merge the two whose mean steps differ the least, and repeat
    until every pair differs significantly: by more at the block boundaries than at the control positions, over the same two sets of
    times.

    Arguments:
        steps, weights: (Ntimes, 1 + Nsets, Nboundaries) arrays
        cut: how many times larger the mean square difference has to be than at the control positions
        neighbors_only: if True, only consider clusters that are next to each other
        clusters: list of index arrays to start from. Default None is one for each time.
        of_mean: if True, compare the weighted means over the boundaries instead of each one

    Returns:
        clusters: list of sorted index arrays
    '''
    clusters = ([np.array([t]) for t in range(len(steps))] if clusters is None else list(clusters))
    if len(clusters) < 2:
        return clusters
    means, wgts = [np.array(arr) for arr in zip(*[_mean(steps[inds], weights[inds], axis=0) for inds in clusters])]

    def excess_difference(i, others):  # of cluster i from each of the others
        if not of_mean:
            pair_wgts = np.divide(wgts[i] * wgts[others], wgts[i] + wgts[others], out=np.zeros_like(wgts[others]), where=wgts[i] + wgts[others] > 0)
            return _excess(means[i] - means[others], pair_wgts)
        # what each boundary contributes to the difference between the weighted means, and its variance, since the two can have weight at different boundaries
        contributions, variances = 0, 0
        for sign, mean, wgt in [(1, means[i], wgts[i]), (-1, means[others], wgts[others])]:
            total = np.sum(wgt, axis=-1, keepdims=True)
            fractions = np.divide(wgt, total, out=np.zeros_like(wgt), where=total > 0)
            contributions = contributions + sign * fractions * mean
            variances = variances + np.divide(fractions**2, wgt, out=np.zeros_like(wgt), where=wgt > 0)
        return _excess(np.divide(contributions, variances, out=np.zeros_like(variances), where=variances > 0), variances, of_mean=True)

    # the difference between every pair of clusters that may merge
    alive = np.arange(len(clusters))
    differences = np.full((len(clusters), len(clusters)), np.inf)
    for i in range(1, len(clusters)):
        others = (np.array([i - 1]) if neighbors_only else np.arange(i))
        differences[i, others] = excess_difference(i, others)
    # merge the closest pair until it differs significantly, updating the merged cluster's differences from the others each time
    while len(alive) > 1:
        i, j = np.unravel_index(np.argmin(differences), differences.shape)  # i > j
        if differences[i, j] >= cut:
            break
        clusters[j] = np.sort(np.concatenate([clusters[j], clusters[i]]))
        means[j], wgts[j] = _mean(means[[i, j]], wgts[[i, j]], axis=0)
        differences[i], differences[:, i] = np.inf, np.inf
        alive = alive[alive != i]
        where = np.searchsorted(alive, j)
        others = (np.concatenate([alive[max(where - 1, 0):where], alive[where + 1:where + 2]]) if neighbors_only else alive[alive != j])
        differences[j], differences[:, j] = np.inf, np.inf
        if len(others) > 0:
            differences[np.maximum(others, j), np.minimum(others, j)] = excess_difference(j, others)
    return [clusters[i] for i in alive]


def assign_patterns(steps, weights, patterns, min_times, max_iter=10):
    '''Find the most likely pattern at each integration, or none, and refit the patterns. The probability that the pattern
    changes from one integration to the next is learned from the number of changes. A pattern that ends up with fewer than min_times
    integrations is dropped, because averages over a change between two patterns look like a third.

    Arguments:
        steps, weights: (Ntimes, 1 + Nsets, Nboundaries) arrays for one group of SNAPs
        patterns: (Npatterns, Nboundaries) steps of each pattern
        min_times: fewest integrations that a pattern can have
        max_iter: limit on the number of times that the assignment, the patterns, and the probability of a change are updated

    Returns:
        pattern_index: (Ntimes,) int array, -1 for no decoherence
        patterns: (Npatterns, Nboundaries) array, without the patterns that were dropped
    '''
    ntimes = len(steps)
    patterns = np.concatenate([np.zeros((1, steps.shape[-1])), patterns])  # the first is no decoherence
    # In turn, until nothing changes: assign each integration its most likely pattern given how rarely patterns change, refit each
    # pattern to its integrations, and update the probability of a change. Then drop the pattern with the fewest integrations if it
    # has too few, and start over. The weights are in units of each integration's noise level
    scaled_wgts = weights[:, 0] / _noise_level(steps, weights)[:, None]
    while True:
        states, change_prob = None, 1 / ntimes
        for _ in range(max_iter):
            log_likes = -0.5 * np.array([np.sum(scaled_wgts * (steps[:, 0] - pattern)**2, axis=1) for pattern in patterns]).T
            new_states = _most_likely_sequence(log_likes, change_prob)
            if states is not None and np.array_equal(states, new_states):
                break
            states = new_states
            for k in np.unique(states[states > 0]):
                patterns[k] = _mean(steps[states == k, 0], weights[states == k, 0], axis=0)[0]
            change_prob = min((np.sum(np.diff(states) != 0) + 1) / (ntimes + 1), 0.5)
        counts = np.bincount(states, minlength=len(patterns))[1:]
        if len(counts) == 0 or np.min(counts) >= min_times:
            return states - 1, patterns[1:]
        patterns = np.delete(patterns, 1 + np.argmin(counts), axis=0)


def _most_likely_sequence(log_likes, change_prob):
    '''The Viterbi algorithm: the (Ntimes,) most likely sequence of states, given (Ntimes, Nstates) ln likelihoods and the probability
    of changing to another state between integrations.'''
    ntimes, nstates = log_likes.shape
    log_trans = np.full((nstates, nstates), np.log(change_prob / max(nstates - 1, 1)))
    np.fill_diagonal(log_trans, np.log1p(-change_prob))
    best, came_from = log_likes[0].copy(), np.zeros((ntimes, nstates), dtype=int)
    for t in range(1, ntimes):
        candidates = best[:, None] + log_trans
        came_from[t] = np.argmax(candidates, axis=0)
        best = np.max(candidates, axis=0) + log_likes[t]
    sequence = np.zeros(ntimes, dtype=int)
    sequence[-1] = np.argmax(best)
    for t in range(ntimes - 1, 0, -1):
        sequence[t - 1] = came_from[t, sequence[t]]
    return sequence


def separate_strengths(steps, weights, pattern_index, patterns, periods, cuts, SNAP_cuts):
    '''Separate the patterns from how strong they are. The loss can get stronger or weaker while the ratios between blocks stay the same, which
    assign_patterns sees as a change of pattern. Here, patterns that are multiples of each other become one, and its strength is constant
    over stretches of time that are merged until their strengths differ significantly.

    Arguments:
        steps, weights: (Ntimes, 1 + Nsets, Nboundaries) arrays for one group of SNAPs
        pattern_index, patterns: from assign_patterns
        periods: list of index arrays. Stretches are merged from these, split wherever pattern_index changes.
        cuts, SNAP_cuts: see fit_SNAP_amplitudes

    Returns:
        pattern_index: (Ntimes,) int array, -1 for no decoherence
        patterns: (Npatterns, Nboundaries) array in the order that they first appear, at their average strength
        strength: (Ntimes,) array relative to that average, and 0 without decoherence
    '''
    if len(patterns) == 0:
        return pattern_index, patterns, np.zeros(len(steps))
    # each pattern's mean steps. Patterns that are multiples of one another are found the way groups of SNAPs are, with each pattern
    # in the place of a SNAP at a single time, and kept in the order that they first appear
    means, wgts = [np.array(arr) for arr in zip(*[_mean(steps[pattern_index == k], weights[pattern_index == k], axis=0) for k in range(len(patterns))])]
    multiples = group_SNAPs(means[:, None], wgts[:, None], np.ones(len(patterns), dtype=bool), cuts)
    multiples = sorted(multiples, key=lambda group: np.argmax(np.isin(pattern_index, group[0])))
    # each set of multiples becomes one pattern, at its average strength over the integrations that have it
    new_index, new_patterns = np.full(len(steps), -1), []
    for k, (inds, strengths) in enumerate(multiples):
        n_times = np.array([np.sum(pattern_index == i) for i in inds])
        new_index[np.isin(pattern_index, inds)] = k
        new_patterns.append(_combine(means[inds], wgts[inds], strengths * np.sum(n_times) / np.sum(n_times * strengths))[0][0])
    new_patterns = np.array(new_patterns)
    # the strength over time is the group's own amplitude on those patterns, constant over stretches
    strength = fit_SNAP_amplitudes(steps, weights, [np.where(new_index[:, None] >= 0, new_patterns[new_index], 0)],
                                   [_split_at_changes(periods, pattern_index)], cuts, SNAP_cuts)[1]
    return new_index, new_patterns, np.where(new_index >= 0, strength, 0)


def _split_at_changes(periods, pattern_index):
    '''Split a list of index arrays wherever pattern_index changes from one integration to the next.'''
    changes = np.flatnonzero(np.diff(pattern_index) != 0) + 1
    return [piece for inds in periods for piece in np.split(inds, np.searchsorted(inds, changes)) if len(piece) > 0]


def fit_SNAP_amplitudes(steps, weights, group_series, group_periods, cuts, SNAP_cuts):
    '''Fit one SNAP with each group's patterns, and keep the group that explains its steps best, if any. The amplitude is constant over
    stretches of time, which are merged until their amplitudes differ significantly, and is 0 (no decoherence) in a stretch where
    it isn't significant itself.

    Arguments:
        steps, weights: (Ntimes, 1 + Nsets, Nboundaries) arrays for the SNAP
        group_series: list of (Ntimes, Nboundaries) arrays with each group's pattern at each integration
        group_periods: for each group, a list of index arrays, the short periods of time that the stretches are merged from
        cuts: _Cuts for a difference between amplitudes
        SNAP_cuts: _Cuts for an amplitude to count

    Returns:
        group: index of the group, or None if the SNAP has no decoherence
        amplitudes: (Ntimes,) array
        errs: (Ntimes,) array of their errors, from the control positions
    '''
    best = (0, None, np.zeros(len(steps)), np.full(len(steps), np.nan))
    for group, (series, periods) in enumerate(zip(group_series, group_periods)):
        # each boundary's step over the pattern's is a measurement of the amplitude. These are the sums over each period that its
        # weighted average needs, at the boundaries and at each set of control positions, for the periods with any weight
        power = np.array([np.sum(weights[inds] * series[inds, None]**2, axis=0) for inds in periods])
        products = np.array([np.sum(weights[inds] * series[inds, None] * steps[inds], axis=0) for inds in periods])
        with_data = np.flatnonzero(np.any(power[:, 0] > 0, axis=1))
        if len(with_data) == 0:
            continue
        power, products = power[with_data], products[with_data]
        amps = np.divide(products, power, out=np.zeros_like(products), where=power > 0)
        amplitudes, errs, improvement = np.zeros(len(steps)), np.full(len(steps), np.nan), 0
        # merge neighboring periods into stretches until their amplitudes differ significantly. A stretch keeps its amplitude if that
        # is significant against its error, which comes from the same average at the control positions
        for stretch in merge_clusters(amps, power, cuts.excess(1), neighbors_only=True, of_mean=True):
            stretch_amps, wgts = _mean(amps[stretch], power[stretch], axis=0)
            amp, wgt = _mean(stretch_amps[0], wgts[0], axis=0)
            err = np.sqrt(_noise_level(stretch_amps, wgts) / wgt)
            if amp > SNAP_cuts.amplitude(len(group_series)) * err:
                span = slice(periods[with_data[stretch[0]]][0], periods[with_data[stretch[-1]]][-1] + 1)
                amplitudes[span], errs[span] = amp, err
                improvement += amp**2 * wgt
        # keep the group that explains the most of the SNAP's steps
        if improvement > best[0]:
            best = (improvement, group, amplitudes, errs)
    return best[1:]


def losses_from_steps(pattern_steps, step_errs, max_loss_err, block_wgts, block_bands):
    '''Turn steps at the block boundaries into the loss in each block, -ln(1 - p), relative to the least lossy block of
    its band. The losses of blocks on either side of a boundary whose step isn't known can't be compared, so within each
    band only the longest run of blocks connected by known steps keeps its losses.

    Arguments:
        pattern_steps: (Nblocks - 1,) steps in ln|g| at the boundaries between blocks
        step_errs: (Nblocks - 1,) their errors
        max_loss_err: a step is known if its error is less than this
        block_wgts: (Nblocks,) number of unflagged channels in each block. Blocks without any are skipped.
        block_bands: (Nblocks,) band that each block belongs to. Boundaries between bands aren't used.

    Returns:
        losses: (Nblocks,) array, nan for blocks without unflagged channels or cut off from the rest of their band
    '''
    losses = np.full(len(block_wgts), np.nan)
    for band in np.unique(block_bands):
        # runs of neighboring blocks with data whose steps in between are known
        runs = []
        for block in np.flatnonzero((block_bands == band) & (block_wgts > 0)):
            if len(runs) > 0 and runs[-1][-1] == block - 1 and step_errs[block - 1] < max_loss_err:
                runs[-1].append(block)
            else:
                runs.append([block])
        # the run with the most unflagged channels keeps its losses: its steps added up along it, relative to its least lossy block
        if len(runs) > 0:
            run = max(runs, key=lambda blocks: np.sum(block_wgts[blocks]))
            log_gain = np.cumsum([0] + [pattern_steps[block - 1] for block in run[1:]])
            losses[run] = np.max(log_gain) - log_gain
    return losses


class NightDecoherence:
    '''The result of estimate_night_decoherence. SNAP-indexed arrays are in the order of SNAPs.

    Attributes:
        SNAPs: sorted list of the SNAP IDs with any unflagged antenna
        ant_to_SNAP_dict: dict mapping antenna number to SNAP ID
        times: (Ntimes,) julian dates
        block_freqs: (Nblocks, nchans_per_block) frequencies in Hz
        block_wgts: (Nblocks,) number of channels of each block that are ever unflagged
        block_bands: (Nblocks,) 0 or 1, the band of each block
        boundary_steps, control_steps: (NSNAPs, Nboundaries) and (NSNAPs, Nsets, Nboundaries) steps in ln|g| averaged over the night,
            nan where not measured
        n_spectra: (NSNAPs, Ntimes) number of antenna-polarizations at each integration
        significance: (NSNAPs,) how much each SNAP's steps stand out, as a multiple of the threshold for establishing a pattern
        pattern_losses: (Npatterns, Nblocks) -ln(1 - p) of each pattern, for a SNAP of amplitude 1. nan where it can't be measured.
        pattern_steps: (Npatterns, Nboundaries) the steps of each pattern, for a SNAP of amplitude 1
        pattern_group: (Npatterns,) the group of SNAPs that each pattern belongs to
        group: (NSNAPs,) the group whose patterns each SNAP follows, -1 for SNAPs without decoherence
        pattern_index: (Ngroups, Ntimes) the pattern of each group at each integration, -1 for no decoherence
        amplitudes, amplitude_errs: (NSNAPs, Ntimes) each SNAP's amplitude, 0 where it has no decoherence, and its error, nan there.
            Amplitudes are -ln(1 - p) in the block that is lossiest on average over the night.
        flagged: (NSNAPs, Ntimes) bool, next to a change of pattern that changes a SNAP's loss by more than max_loss_err, or where it loses more than
            max_loss in any block, or where it has a pattern that no other SNAP has and that isn't seen with any one of its antennas left out
        group_steps, group_weights: (Ngroups, Ntimes, Nboundaries) the combined steps of each group's SNAPs, for a SNAP of amplitude 1
        settings: dict of the keyword settings of the estimate
    '''

    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)

    @property
    def has_decoherence(self):
        return len(self.pattern_losses) > 0

    def log_suppression(self, SNAP):
        '''(Ntimes, Nblocks) array of -ln(1 - p) for one SNAP: zero where it has no decoherence, and nan where it isn't known (blocks
        that are always flagged, blocks that flags cut off from the rest of their band while the SNAP has decoherence, and
        flagged integrations).'''
        s = self.SNAPs.index(SNAP)
        losses = np.zeros((len(self.times), len(self.block_wgts)))
        if self.group[s] >= 0:
            pattern_index = self.pattern_index[self.group[s]]
            lossy = (self.amplitudes[s] > 0) & (pattern_index >= 0)
            losses[lossy] = self.amplitudes[s, lossy, None] * self.pattern_losses[pattern_index[lossy]]
            losses[self.flagged[s]] = np.nan
        losses[:, self.block_wgts == 0] = np.nan
        return losses

    def to_SNAPDecoherence(self, tinds, times=None, history=''):
        '''The estimate at some of the night's integrations, as the object that apply_cal and the sidecar files use.

        Arguments:
            tinds: indices into self.times
            times: julian dates to store for those integrations. Default None uses self.times[tinds].
            history: string to store in the object's history

        Returns:
            io.SNAPDecoherence
        '''
        # losses, -ln(1 - p), and their errors, which are the same fraction of them as the amplitudes' errors are of the amplitudes
        losses = {SNAP: self.log_suppression(SNAP)[tinds] for SNAP in self.SNAPs}
        with np.errstate(divide='ignore', invalid='ignore'):
            relative_errs = np.where(self.amplitudes > 0, self.amplitude_errs / self.amplitudes, np.nan)[:, tinds, None]
        decoherence = {SNAP: 1 - np.exp(-losses[SNAP]) for SNAP in self.SNAPs}
        # the blocks with data, the first and last of each band, and each band's range of frequencies
        used = np.flatnonzero(self.block_wgts > 0)
        bands = [used[self.block_bands[used] == band] for band in np.unique(self.block_bands[used])]
        return io.SNAPDecoherence(decoherence, decoherence,
                                  {SNAP: losses[SNAP] * relative_errs[s] for s, SNAP in enumerate(self.SNAPs)},
                                  {SNAP: self.n_spectra[s][tinds] for s, SNAP in enumerate(self.SNAPs)},
                                  (self.times[tinds] if times is None else times), self.block_freqs, self.ant_to_SNAP_dict,
                                  self.block_wgts > 0, {int(block) for band in bands for block in (band[0], band[-1])},
                                  np.array([[self.block_freqs[band[0], 0], self.block_freqs[band[-1], -1]] for band in bands]).reshape(-1, 2),
                                  estimator_kwargs=self.settings, history=history)


def _band_levels(gains, flags, ant_to_SNAP_dict, SNAPs, log_suppressions, chans_by_band, nchans_per_block):
    '''Per SNAP, integration, and band, the mean of ln|g| over channels after removing log_suppressions and each channel's
    median over the night: (NSNAPs, Ntimes, Nbands), the median over the SNAP's antenna-polarizations.'''
    by_SNAP = {SNAP: [] for SNAP in SNAPs}
    for ant in gains:
        if ant_to_SNAP_dict.get(ant[0]) not in by_SNAP or np.all(flags[ant]):
            continue
        SNAP = ant_to_SNAP_dict[ant[0]]
        with np.errstate(divide='ignore', invalid='ignore'), warnings.catch_warnings():
            warnings.filterwarnings('ignore', message='(Mean of empty|All-NaN) slice', category=RuntimeWarning)
            logamp = np.where(flags[ant], np.nan, np.log(np.abs(gains[ant]))) + np.repeat(log_suppressions[SNAP], nchans_per_block, axis=1)
            logamp[~np.isfinite(logamp)] = np.nan
            logamp -= np.nanmedian(logamp, axis=0)
            by_SNAP[SNAP].append([np.nanmean(logamp[:, chans], axis=1) for chans in chans_by_band])
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='All-NaN slice', category=RuntimeWarning)
        return np.array([np.nanmedian(by_SNAP[SNAP], axis=0).T for SNAP in SNAPs])


def _pattern_levels(levels, amplitudes, pattern_index, npatterns, max_window, significance):
    '''How much more each of a group's patterns suppresses a whole band than another does, for a SNAP of amplitude 1. Steps
    between blocks say nothing about that, but each band's level jumps when the pattern changes. The levels also drift, so a jump only
    counts if it is significant compared to the same measurement at every time when the pattern doesn't change. The jumps between
    the same two patterns are averaged before that test. If their average isn't significant, the least lossy block of the band is taken
    to lose the same amount in both patterns.

    Arguments:
        levels: (NSNAPs, Ntimes, Nbands) from _band_levels
        amplitudes: (NSNAPs,) typical amplitude of each SNAP, zero for SNAPs that aren't in the group
        pattern_index: (Ntimes,) the group's patterns, -1 for no decoherence
        npatterns: the number of patterns, over all groups
        max_window: the most integrations to average on each side of a change. The window used is the one with the least noise.
        significance: how many times its error the average jump between two patterns must be. The error comes from the rms of the
            jumps when nothing changes.

    Returns:
        pattern_levels: (Npatterns, Nbands) array of extra losses. They are relative to no decoherence if the group ever has none.
    '''
    # each band's level for a SNAP of amplitude 1 in the group, relative to the SNAPs that aren't in it, as running sums over time
    # so that the mean over any window is two lookups
    in_group, ntimes = amplitudes > 0, len(pattern_index)
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='All-NaN slice', category=RuntimeWarning)
        relative = levels[in_group] - (np.nanmedian(levels[~in_group], axis=0) if np.any(~in_group) else 0)
    combined, total = _combine(np.nan_to_num(relative), np.isfinite(relative).astype(float), amplitudes[in_group])
    sums, counts = [np.concatenate([np.zeros((1, levels.shape[2])), np.cumsum(arr, axis=0)]) for arr in (combined * (total > 0), total > 0)]
    # the integrations where the pattern changes, and the edges of the stretches between them
    changes = np.flatnonzero(np.diff(pattern_index) != 0) + 1
    edges = np.concatenate([[0], changes, [ntimes]])

    def jumps(times, window):
        # mean of the window starting at each time minus the mean of the one ending there
        n_before, n_after = counts[times] - counts[times - window], counts[times + window] - counts[times]
        with np.errstate(divide='ignore', invalid='ignore'):
            return (sums[times + window] - sums[times]) / n_after - (sums[times] - sums[times - window]) / n_before

    # how large a jump is when nothing changes, for windows of 1, 2, 4, ... integrations on each side that fit inside one stretch
    windows, noise = 2**np.arange(int(np.log2(max(max_window, 1))) + 1), []
    for window in windows:
        times = np.arange(window, ntimes - window + 1)
        times = times[np.searchsorted(edges, times - window, side='right') == np.searchsorted(edges, times + window, side='left')]
        noise.append(np.sqrt(_nanmean(jumps(times, window)**2, axis=0)) if len(times) > 0 else np.full(levels.shape[2], np.nan))
    noise = np.array(noise)

    pattern_levels = np.zeros((npatterns, levels.shape[2]))
    for band in np.flatnonzero(np.any(noise > 0, axis=0)):
        # each change measures the difference in level between its two patterns: the jump there, with the quietest window that fits
        # on both sides. The weight of each integration in the jump says how measurements that share integrations are correlated
        has_level, measurements = (total[:, band] > 0).astype(float), {}
        for change, length in zip(changes, np.minimum(np.diff(edges)[:-1], np.diff(edges)[1:])):
            fits = np.flatnonzero((windows <= length) & (noise[:, band] > 0))
            if len(fits) == 0:
                continue
            best = fits[np.argmin(noise[fits, band])]
            before, after = slice(change - windows[best], change), slice(change, change + windows[best])
            jump = jumps(np.array([change]), windows[best])[0, band]
            if np.isfinite(jump):
                lower, higher = sorted(int(k) for k in pattern_index[[change - 1, change]])
                sign = (1 if pattern_index[change] == higher else -1)  # every measurement is of level[higher] - level[lower]
                coeffs = np.zeros(ntimes)
                coeffs[after], coeffs[before] = has_level[after] / np.sum(has_level[after]), -has_level[before] / np.sum(has_level[before])
                measurements.setdefault((lower, higher), []).append((-sign * jump, noise[best, band], sign * coeffs / np.linalg.norm(coeffs)))

        # one equation for each pair of patterns: the weighted mean of its measurements, or zero if that isn't significant
        design, rhs = [], []
        for (lower, higher), vals in measurements.items():
            diffs, errs, coeffs = [np.array(arr) for arr in zip(*vals)]
            wgts = 1 / errs**2
            diff = np.sum(wgts * diffs) / np.sum(wgts)
            err = np.sqrt((wgts * errs) @ (coeffs @ coeffs.T) @ (wgts * errs)) / np.sum(wgts)
            design.append(np.zeros(npatterns + 1))  # the last is no decoherence, which is the zero point
            design[-1][higher], design[-1][lower] = 1 / err, -1 / err
            rhs.append(diff / err if np.abs(diff) > significance * err else 0)
        if len(rhs) > 0:
            pattern_levels[:, band] = np.linalg.lstsq(np.array(design)[:, :-1], np.array(rhs), rcond=1e-6)[0]
    return pattern_levels


def _nanmean(vals, axis=None):
    '''np.nanmean without the warning where everything is nan.'''
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='Mean of empty slice', category=RuntimeWarning)
        return np.nanmean(vals, axis=axis)


def find_decoherence(steps, weights, periods, cuts, SNAP_cuts, ants_on_SNAPs=None):
    '''Everything between measuring steps and turning them into losses: find the SNAPs whose steps stand out, sort them into groups, find
    each group's patterns, assign them to integrations, and fit every SNAP.

    Arguments:
        steps, weights: (NSNAPs, Ntimes, 1 + Nsets, Nboundaries) arrays from with_control_sets, for the boundaries that can be measured
        periods: list of arrays of neighboring integrations, the short periods of time that clustering starts from
        cuts: _Cuts for establishing patterns, and for differences between patterns and between amplitudes
        SNAP_cuts: _Cuts for a SNAP to follow an established pattern
        ants_on_SNAPs: list, for each SNAP, of the (steps, weights) of its antennas averaged over periods, each (Nants, Nperiods, 1 + Nsets, Nboundaries).
            If given, a pattern that only one SNAP has must still be seen with any one of that SNAP's antennas left out, over the periods
            that mostly have it. One that isn't, or that only one antenna has data for, is kept for that SNAP alone and marked as unconfirmed.

    Returns:
        result: dictionary with keys 'significance', 'group', 'pattern_index', 'amplitudes', 'amplitude_errs' (see NightDecoherence),
            'patterns' and 'pattern_weights' (Npatterns, Nboundaries), the steps of each pattern and their weights, in units of inverse
            variance, 'pattern_group' (Npatterns,), 'group_steps', 'group_weights' (Ngroups, Ntimes, Nboundaries), and 'unconfirmed' (Npatterns,)
    '''
    nsnaps, ntimes = steps.shape[:2]

    # rescale so that the noise level is 1 for every boundary (from all SNAPs) and every SNAP (from all boundaries)
    night_steps, night_weights = _mean(steps, weights, axis=1)
    control_power = np.sum(night_weights[:, 1:] * night_steps[:, 1:]**2, axis=(0, 1)) / np.maximum(np.sum(night_weights[:, 1:] > 0, axis=(0, 1)), 1)
    boundary_noise = np.sqrt(np.where(control_power > 0, control_power, 1))
    steps = steps / boundary_noise
    period_steps, period_weights = _averages(steps, weights, periods)
    levels = np.array([np.mean(_noise_level(one, wgts)[np.any(wgts[:, 1:] > 0, axis=(1, 2))]) if np.any(wgts[:, 1:] > 0) else np.inf
                       for one, wgts in zip(period_steps, period_weights)])
    weights, period_weights = [arr / levels[:, None, None, None] for arr in (weights, period_weights)]

    # step 2: the SNAPs whose steps stand out, sorted into groups whose steps over time are multiples of one series
    found, significance = find_SNAPs_with_steps(period_steps, period_weights, cuts)
    group_series, group_strength, pattern_index, patterns, pattern_weights, pattern_group, group_steps, group_weights = [], [], [], [], [], [], [], []
    only_for = []  # the one SNAP that can follow each group's patterns, or None if any can
    unconfirmed = []  # whether each pattern is one that couldn't be confirmed
    for inds, amps in group_SNAPs(period_steps, period_weights, found, cuts):
        # the group's SNAPs combined into the steps of one SNAP of amplitude 1, averaged over the periods, and clustered into
        # candidate patterns: first neighboring periods, then any two clusters
        combined, wgts = _combine(steps[inds], weights[inds], amps)
        combined_periods, period_wgts = [np.array(arr) for arr in zip(*[_mean(combined[inds], wgts[inds], axis=0) for inds in periods])]
        cut = cuts.excess(steps.shape[-1])
        clusters = merge_clusters(combined_periods, period_wgts, cut, neighbors_only=True)
        clusters = merge_clusters(combined_periods, period_wgts, cut, neighbors_only=False, clusters=clusters)
        # clusters that don't differ significantly from no steps at all aren't patterns
        cluster_means = [_mean(combined_periods[c], period_wgts[c], axis=0) for c in clusters]
        candidates = [mean[0] for mean, total in cluster_means if _excess(mean, total) >= cut]
        if len(candidates) == 0:
            continue
        # step 3: the pattern at each integration, and how strong it is there
        index, group_patterns, strength = separate_strengths(combined, wgts, *assign_patterns(combined, wgts, np.array(candidates), np.min([len(p) for p in periods])),
                                                             periods, cuts, SNAP_cuts)
        if len(group_patterns) == 0:
            continue
        # a pattern that only one SNAP has must be seen with any one of that SNAP's antennas left out. First the SNAP's steps must be, in
        # some window of the night. Two antennas can pass that at different times, so each pattern must be too, over the periods that
        # mostly have it. One that isn't may be structure in one antenna's bandpass, and with a single working antenna there's no way
        # to tell. Then no other SNAP may follow the group's patterns, and its SNAP is flagged while it has that one
        confirmed = np.ones(len(group_patterns), dtype=bool)
        if len(inds) == 1 and ants_on_SNAPs is not None:
            ant_steps, ant_weights = ants_on_SNAPs[inds[0]][0] / boundary_noise, ants_on_SNAPs[inds[0]][1]
            confirmed &= seen_without_any_antenna(ant_steps, ant_weights, cuts)
            confirmed &= [seen_without_any_antenna(ant_steps, ant_weights, cuts, times=np.flatnonzero([np.mean(index[period] == k) > .5 for period in periods]))
                          for k in range(len(group_patterns))]
        only_for.append(None if np.all(confirmed) else inds[0])
        unconfirmed += list(~confirmed)
        group_strength.append(strength)
        group_series.append(np.where(index[:, None] >= 0, strength[:, None] * group_patterns[index], 0))
        # each pattern from the integrations that have it, back in the units of the steps
        for k in range(len(group_patterns)):
            mean, total = _combine(combined[index == k], wgts[index == k], strength[index == k])
            patterns.append(mean[0] * boundary_noise)
            pattern_weights.append(total[0] / _noise_level(mean, total) / boundary_noise**2)
            pattern_group.append(len(pattern_index))
        pattern_index.append(np.where(index >= 0, index + len(patterns) - len(group_patterns), -1))
        group_steps.append(combined[:, 0] * boundary_noise)
        group_weights.append(wgts[:, 0])

    # step 4: fit every SNAP, found above or not, with the patterns of each group that it may follow
    group, amplitudes, errs = np.full(nsnaps, -1), np.zeros((nsnaps, ntimes)), np.full((nsnaps, ntimes), np.nan)
    group_periods = [_split_at_changes(periods, index) for index in pattern_index]  # amplitudes can change when the pattern does
    for s in np.flatnonzero(np.isfinite(levels)):
        options = [g for g, only in enumerate(only_for) if only is None or only == s]
        best, amplitudes[s], errs[s] = fit_SNAP_amplitudes(steps[s], weights[s], [group_series[g] for g in options], [group_periods[g] for g in options], cuts, SNAP_cuts)
        if best is not None:
            group[s] = options[best]
            amplitudes[s], errs[s] = amplitudes[s] * group_strength[group[s]], errs[s] * group_strength[group[s]]
    return dict(significance=significance, group=group, pattern_index=np.array(pattern_index, dtype=int).reshape(-1, ntimes), amplitudes=amplitudes,
                amplitude_errs=errs, patterns=np.array(patterns).reshape(-1, steps.shape[-1]), pattern_weights=np.array(pattern_weights).reshape(-1, steps.shape[-1]),
                pattern_group=np.array(pattern_group, dtype=int), group_steps=np.array(group_steps).reshape(-1, ntimes, steps.shape[-1]),
                group_weights=np.array(group_weights).reshape(-1, ntimes, steps.shape[-1]), unconfirmed=np.array(unconfirmed, dtype=bool))


def estimate_night_decoherence(gains, flags, ant_to_SNAP_dict, freqs, times, nchans_per_block=96, band_split_freq=100e6,
                               smoothing_delay=500e-9, eigenval_cutoff=1e-12, new_pattern_significance=5.0, SNAP_significance=3.0,
                               shortest_period=300.0,
                               max_loss=0.1, max_loss_err=0.005, min_control_dist=32, n_controls_per_block=5, verbose=False):
    '''Estimate the decoherence of every SNAP over a whole night from the steps that it leaves in ln|g| at the boundaries
    between X-engine blocks (see the module's docstring for the model and the method).

    Arguments:
        gains: dict mapping (ant, antpol), e.g. (0, 'Jee'), to (Ntimes, Nfreqs) complex gains solved on inter-SNAP
            baselines without any correction for decoherence
        flags: dict with the same keys of boolean flags
        ant_to_SNAP_dict: dict mapping antenna number to SNAP ID. Must have every antenna that isn't entirely flagged.
        freqs: (Nfreqs,) channel frequencies in Hz, a whole number of X-engine blocks
        times: (Ntimes,) julian dates, evenly spaced. Integrations without data are included but flagged.
        nchans_per_block: channels per X-engine block
        band_split_freq: frequency in Hz dividing the two bands, which are fit separately and whose overall levels are
            independent
        smoothing_delay, eigenval_cutoff: largest delay, in seconds, and eigenvalue cutoff of the DPSS modes that are fit to
            each band along with the steps
        new_pattern_significance: Gaussian-equivalent significance, in sigma, of the steps of a SNAP that establishes a pattern, and of
            the difference between two patterns or two amplitudes of a SNAP
        SNAP_significance: the same for a SNAP's amplitude on a pattern that has been established. This can be lower, because it asks
            one question of each SNAP, and only on nights that are known to have decoherence.
        shortest_period: the length in seconds of the periods that clustering in time starts from. Decoherence that lasts less than
            this is corrected if it repeats a pattern from another time, but can't establish a pattern itself.
        max_loss: the largest loss to correct, as a fraction of the signal. A SNAP is flagged at integrations where it loses more than this in any
            block. It still helps to establish the patterns.
        max_loss_err: the largest error in a SNAP's loss to leave unflagged, as a fraction of the signal. It matters in two places. Where flags
            hide a block boundary for as long as a pattern lasts, the size of the step there isn't known, so blocks that can't be compared
            to the rest of their band this well are flagged. And where the pattern changes and a SNAP's loss changes with it by more than
            this, the integrations before and after are both flagged, because the change can happen during either.
        min_control_dist, n_controls_per_block: placement of the control positions in each block (see step_positions)
        verbose: if True, print a summary

    Returns:
        NightDecoherence
    '''
    settings = {name: val for name, val in locals().items() if name not in ('gains', 'flags', 'ant_to_SNAP_dict', 'freqs', 'times', 'verbose')}
    freqs, times = np.asarray(freqs, dtype=float), np.asarray(times, dtype=float)

    # where steps are measured: at the boundaries between X-engine blocks, and at control positions inside the blocks, which
    # show how large a step noise and structure in the bandpass make where decoherence makes none
    nblocks = len(freqs) // nchans_per_block
    boundaries, controls = step_positions(len(freqs), nchans_per_block, min_control_dist, n_controls_per_block)

    # antennas flagged all night are left out, and every other one needs a SNAP
    unflagged_ants = [ant for ant in gains if not np.all(flags[ant])]
    unmapped = sorted({ant[0] for ant in unflagged_ants if ant[0] not in ant_to_SNAP_dict})
    if len(unmapped) > 0:
        raise ValueError(f'ant_to_SNAP_dict is missing antennas with unflagged gains: {unmapped}')
    if len(unflagged_ants) == 0:
        raise ValueError('All gains are flagged.')

    # the blocks: their frequencies, how many of their channels are ever unflagged, and which band they are in
    ever_unflagged = ~np.all([np.all(flags[ant], axis=0) for ant in unflagged_ants], axis=0)
    block_freqs = freqs.reshape(nblocks, nchans_per_block)
    block_wgts = np.sum(ever_unflagged.reshape(nblocks, nchans_per_block), axis=1)
    block_bands = (np.mean(block_freqs, axis=1) >= band_split_freq).astype(int)

    # step 1: every antenna-polarization's step at every position and integration, then the average over each SNAP's antennas.
    # with_control_sets puts the boundaries at index 0 of the second-to-last axis and a set of control positions at each index after
    antnums, ant_steps, ant_weights, n_spectra = measure_steps({ant: gains[ant] for ant in unflagged_ants}, flags, freqs, np.concatenate([boundaries, controls.ravel()]),
                                                               boundaries, band_split_freq, smoothing_delay, eigenval_cutoff)
    SNAPs = sorted({ant_to_SNAP_dict[antnum] for antnum in antnums})
    on_SNAP = [np.flatnonzero([ant_to_SNAP_dict[antnum] == SNAP for antnum in antnums]) for SNAP in SNAPs]
    n_spectra = np.array([np.sum(n_spectra[inds], axis=0) for inds in on_SNAP])
    n_controls = np.sum(np.any(ant_weights[:, :, len(boundaries):] > 0, axis=(0, 1)))
    steps, weights = [with_control_sets(np.array(arr), nblocks) for arr in zip(*[_mean(ant_steps[inds], ant_weights[inds], axis=0) for inds in on_SNAP])]
    # the boundaries that can be used: measured themselves, and at one of their control positions or more
    used = np.any(weights[:, :, 0] > 0, axis=(0, 1)) & np.any(weights[:, :, 1:] > 0, axis=(0, 1, 2))

    # the integrations with data, in the short periods that clustering in time starts from
    with_data = np.flatnonzero(np.any(n_spectra > 0, axis=0))
    n_per_period = max(int(np.round(shortest_period / 24 / 3600 / np.median(np.diff(times)))), 1)
    periods = np.array_split(with_data, max(len(with_data) // n_per_period, 1))

    # steps 2 to 4: the groups of SNAPs, each group's patterns and which one it follows at each integration, and every SNAP's
    # amplitudes. Each antenna's steps, averaged over the periods, are for checking a pattern that only one SNAP has
    ant_steps, ant_weights = [with_control_sets(arr, nblocks)[..., used] for arr in _averages(ant_steps, ant_weights, periods)]
    found = find_decoherence(steps[..., used], weights[..., used], periods, _Cuts(new_pattern_significance, n_controls), _Cuts(SNAP_significance, n_controls),
                             [(ant_steps[inds], ant_weights[inds]) for inds in on_SNAP])

    # each SNAP's steps averaged over the night, kept for diagnostics
    night_steps, night_weights = _mean(steps, weights, axis=1)
    night_steps = np.where(night_weights > 0, night_steps, np.nan)

    # from here, steps become losses per block. First each pattern's steps and their errors at every boundary, used or not
    amplitudes, errs, pattern_index, group, pattern_group = [found[key] for key in ('amplitudes', 'amplitude_errs', 'pattern_index', 'group', 'pattern_group')]
    npatterns = len(pattern_group)
    pattern_steps, pattern_errs = np.zeros((npatterns, nblocks - 1)), np.full((npatterns, nblocks - 1), np.inf)
    pattern_steps[:, used] = found['patterns']
    pattern_errs[:, used] = np.divide(1, np.sqrt(found['pattern_weights']), out=np.full_like(found['pattern_weights'], np.inf), where=found['pattern_weights'] > 0)

    # steps only compare neighboring blocks, so a pattern's losses are relative to the least lossy block of each band. Whether a
    # step is known well enough to connect two blocks is judged at the group's largest amplitude
    losses = np.zeros((npatterns, nblocks))
    for g, index in enumerate(pattern_index):
        members = group == g
        largest = np.max(amplitudes[members], initial=0)
        mine = np.flatnonzero(pattern_group == g)
        losses[mine] = [losses_from_steps(pattern_steps[k], largest * pattern_errs[k], max_loss_err, block_wgts, block_bands) for k in mine]

    # a change of pattern can also move a whole band up or down, which no step shows. That comes from the jump in each band's
    # average gain at the change, once the losses known so far are taken out of the gains
    suppression = {SNAP: np.zeros((len(times), nblocks)) for SNAP in SNAPs}
    for s in np.flatnonzero(group >= 0):
        index = pattern_index[group[s]]
        suppression[SNAPs[s]][index >= 0] = amplitudes[s, index >= 0, None] * losses[index[index >= 0]]
    if np.any(np.diff(pattern_index, axis=1) != 0):
        chans_by_band = [np.flatnonzero(np.repeat(block_bands, nchans_per_block) == band) for band in (0, 1)]
        levels = _band_levels(gains, flags, ant_to_SNAP_dict, SNAPs, suppression, chans_by_band, nchans_per_block)
        for g, index in enumerate(pattern_index):
            typical = np.where(group == g, np.max(amplitudes, axis=1), 0)
            losses += _pattern_levels(levels, typical, index, npatterns, n_per_period, new_pattern_significance)[:, block_bands]

    # zero points and units, group by group. If a group has decoherence all night, nothing measures its level, and the least lossy
    # block of each band, over all of its patterns, is taken to lose nothing. A group that has none at some time keeps the levels
    # measured against that time, unless they put a block's loss below zero. Decoherence can't add signal, so those levels are wrong
    # (as when an integration is found to have none while its gains still have the steps), and the same convention replaces them.
    # Then amplitudes are put in units of loss: a SNAP's amplitude is its loss, -ln(1 - p), in the block that is lossiest on average
    # over the night
    for g, index in enumerate(pattern_index):
        mine = np.flatnonzero(pattern_group == g)
        for band in (0, 1):
            in_band = np.ix_(mine, np.flatnonzero(block_bands == band))
            if np.any(np.isfinite(losses[in_band])):
                least = np.nanmin(losses[in_band])
                if np.all(index >= 0) or least < 0:
                    losses[in_band] -= least
        n_in_pattern = np.array([np.sum(index == k) for k in mine])[:, None]
        with np.errstate(divide='ignore', invalid='ignore'):
            unit = np.nanmax(np.nansum(n_in_pattern * losses[mine], axis=0) / np.sum(n_in_pattern * np.isfinite(losses[mine]), axis=0))
        losses[mine], pattern_steps[mine] = losses[mine] / unit, pattern_steps[mine] / unit
        amplitudes[group == g], errs[group == g] = amplitudes[group == g] * unit, errs[group == g] * unit
        found['group_steps'][g] /= unit

    # each group's steps at every integration and boundary, used or not, kept for diagnostics
    group_steps, group_weights = np.zeros((2, len(pattern_index), len(times), nblocks - 1))
    group_steps[..., used], group_weights[..., used] = found['group_steps'], found['group_weights']

    # flags: a SNAP with a pattern that couldn't be confirmed, while it has it; the integrations on either side of a change of
    # pattern that changes the SNAP's loss by more than max_loss_err; and integrations that lose more than max_loss in any block
    flagged, too_lossy, unconfirmed = np.zeros((3,) + amplitudes.shape, dtype=bool)
    for s in np.flatnonzero(group >= 0):
        index = pattern_index[group[s]]
        unconfirmed[s] = (index >= 0) & found['unconfirmed'][index] & (amplitudes[s] > 0)
        SNAP_losses = np.where(index[:, None] >= 0, amplitudes[s, :, None] * losses[index], 0)
        # amplitudes that change while the pattern doesn't are steps that approximate a drift, so the integrations on either side aren't special
        loss_changes = np.max(np.nan_to_num(np.abs(np.diff(SNAP_losses, axis=0))), axis=1)
        last_before = np.flatnonzero((np.diff(index) != 0) & (loss_changes > max_loss_err))
        flagged[s, last_before] = flagged[s, last_before + 1] = True  # the change can be during either
        too_lossy[s] = np.max(np.nan_to_num(SNAP_losses), axis=1) > -np.log1p(-max_loss)

    result = NightDecoherence(SNAPs=SNAPs, ant_to_SNAP_dict=dict(ant_to_SNAP_dict), times=times, block_freqs=block_freqs, block_wgts=block_wgts,
                              block_bands=block_bands, boundary_steps=night_steps[:, 0], control_steps=night_steps[:, 1:], n_spectra=n_spectra,
                              significance=found['significance'], pattern_losses=losses, pattern_steps=pattern_steps, pattern_group=pattern_group,
                              group=group, pattern_index=pattern_index, amplitudes=amplitudes, amplitude_errs=errs, flagged=flagged | too_lossy | unconfirmed,
                              group_steps=group_steps, group_weights=group_weights, settings=settings)
    if verbose:
        print(f'{np.sum(found["significance"] > 1)} SNAPs have steps significant enough to establish a pattern. The most significant are at '
              + ', '.join(f'{val:.1f}' for val in np.sort(found['significance'])[:-5:-1]) + ' times the threshold.')
        for g, index in enumerate(pattern_index):
            print(f'Group {g + 1}: {np.sum(group == g)} SNAPs, {np.sum(pattern_group == g)} pattern(s), {np.sum(np.diff(index) != 0)} change(s), and no decoherence '
                  f'in {np.mean(index[with_data] == -1):.1%} of integrations.')
        if result.has_decoherence:
            n_integrations, n_changes, n_lossy = [np.sum(cells & (n_spectra > 0)) for cells in (group[:, None] >= 0, flagged, too_lossy)]
            print(f'{np.sum(group >= 0)} SNAPs have decoherence in total. Of their {n_integrations} integrations, {n_changes} are flagged next to changes, '
                  f'and {n_lossy} for losing more than {max_loss:.0%} in a block ({np.sum(np.any(too_lossy, axis=1))} SNAPs).')
        if np.any(unconfirmed):
            print(f'{np.sum(unconfirmed & (n_spectra > 0))} integrations are flagged because the SNAP has a pattern of its own that is not seen with any one of its '
                  'antennas left out: ' + ', '.join(SNAPs[s] for s in np.flatnonzero(np.any(unconfirmed, axis=1))) + '.')
    return result
