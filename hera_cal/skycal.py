# -*- coding: utf-8 -*-
# Copyright 2026 the HERA Project
# Licensed under the MIT License

"""Staged sky-model-based calibration.

This module calibrates raw visibilities against a sky model in stages designed
so that any per-antenna, non-smooth amplitude effect that only appears on cross
correlations (e.g. per-SNAP signal loss in the correlator, a.k.a. "decoherence")
lands in exactly one place — the final per-channel refinement gains:

    1. Firstcal-style delay calibration: per-antenna delays and phase offsets
       from the phases of the data/model ratio on cross baselines. Phases only,
       blind to amplitude suppression.
    2. Amplitude calibration from the autocorrelations: each antenna's |gain|
       from its own autocorrelation referenced to the median over antennas.
       Autocorrelations are exempt from cross-correlation-only signal loss, so
       this amplitude scale cannot absorb it.
    3. Per-channel complex gain refinement solved on cross baselines — by
       default restricted to baselines whose antennas are on different SNAPs,
       since intra-SNAP baselines are likewise exempt from decoherence.
       Whatever amplitude structure the crosses need beyond stages 1-2 lands
       in these refined gains.

The final gain is the product of the stage 1-2 gains (g0) and the stage 3
refined gains.

Because of that staging, hera_cal.decoherence can measure the signal that each
SNAP loses in each X-engine block from a whole night of these gains.

The primary use case for the "model" is LST-stacked, redundantly-averaged, and
delay/fringe-rate-filtered visibilities from prior nights (e.g. the corner-
turned single-baseline sky-model files built for abscal): smooth by
construction and keyed by redundant group, so a RedDataContainer can map every
physical baseline to its group's model. Any time-aligned model visibilities
work in principle, but the noise weighting and the smoothness assumptions
implicit in downstream analysis are designed around that product.

This module works on already-loaded data: file I/O, sky-model file
selection/LST-matching, flag sourcing, and the M&C antenna-to-SNAP lookup are
all the caller's responsibility (hera_mc is deliberately not imported).
"""
import numpy as np
import linsolve
from scipy import sparse

from . import utils
from .noise import predict_noise_variance_from_autos
from .datacontainer import DataContainer
from .abscal import merge_gains


########################################################################
# Shared utilities
########################################################################


def _pack_baseline_arrays(container, bls):
    '''Stack per-baseline waterfalls into a single array plus antenna indexing.

    Arguments:
        container: DataContainer (or dict) mapping baseline keys to
            (Ntimes, Nfreqs) waterfalls
        bls: list of baseline tuples like (0, 1, 'ee') to stack, in order

    Returns:
        stacked: (Nbls, Ntimes, Nfreqs) ndarray of the waterfalls, in the
            order given by bls
        ant_i_idx: int ndarray of first-antenna indices into antnums, per baseline
        ant_j_idx: int ndarray of second-antenna indices into antnums, per baseline
        antnums: sorted list of antenna numbers appearing in bls
    '''
    antnums = sorted({antnum for bl in bls for antnum in bl[:2]})
    idx = {antnum: i for i, antnum in enumerate(antnums)}
    stacked = np.asarray([container[bl] for bl in bls])
    ant_i_idx = np.array([idx[bl[0]] for bl in bls], dtype=int)
    ant_j_idx = np.array([idx[bl[1]] for bl in bls], dtype=int)
    return stacked, ant_i_idx, ant_j_idx, antnums


########################################################################
# Data / model ratio construction
########################################################################


def build_data_model_ratio(data, model, autos=None, data_flags=None,
                           model_flags=None, ant_flags=None, bls=None,
                           dt=None, df=None, noise_excess=1.0):
    '''Build the matched-filter data/model ratio and its inverse-variance
    weights: ratio = V * M^* / |M|^2 (equal to V / M in the low-noise limit)
    and wgts = |M|^2 / sigma^2 with sigma^2 = noise_excess * auto_i * auto_j / (dt * df)
    from noise.predict_noise_variance_from_autos. In these conventions the weighted
    average of ratio over any set of cells is the inverse-variance estimate of
    the (assumed common) gain factor relating data to model.

    Arguments:
        data: DataContainer of visibilities (cross-correlations; may also
            contain the autocorrelations used for noise weights)
        model: DataContainer or RedDataContainer of model visibilities,
            time-aligned to data. Primarily intended to be LST-stacked,
            redundantly-averaged, and filtered visibilities from prior nights
            (smooth by construction); a RedDataContainer resolves any baseline
            in a redundant group to its prototype, conjugating as needed.
        autos: DataContainer containing autocorrelations for noise weights.
            Default None uses data.
        data_flags: optional DataContainer of per-baseline flag waterfalls
        model_flags: optional DataContainer of model flag waterfalls
        ant_flags: optional dict mapping (ant, antpol) e.g. (0, 'Jee') to flag
            waterfalls, applied to both antennas of each baseline
        bls: optional list of baselines to include. Default None uses all
            cross baselines in data that have corresponding models.
        dt: integration time in seconds. Default None infers from autos.
        df: channel width in Hz. Default None infers from autos.
        noise_excess: factor by which the noise variance exceeds the radiometer
            equation, as in noise.predict_noise_variance_from_autos. Typically the
            first value returned by noise.correlator_noise_covariance(). It scales
            every weight alike, so it matters only where the weights are used in
            absolute terms, such as in chi^2.

    Returns:
        data_model_ratio: DataContainer of V * M^* / |M|^2 waterfalls, np.nan
            where flagged or where the model is missing/zero
        wgts: DataContainer of |M|^2 / sigma^2 waterfalls, 0 where flagged
    '''
    if autos is None:
        autos = data
    if bls is None:
        bls = [bl for bl in data if bl[0] != bl[1] and bl in model]
    # fail early and legibly if any noise-weight autocorrelation is missing
    # (otherwise this surfaces as an opaque KeyError inside noise.py)
    missing_autos = sorted({utils.join_bl(ant, ant) for bl in bls
                            for ant in utils.split_bl(bl)
                            if utils.join_bl(ant, ant) not in autos})
    if len(missing_autos) > 0:
        raise ValueError('Autocorrelations needed for noise weights are '
                         f'missing from autos: {missing_autos}.')

    ratio_here, wgts_here = {}, {}
    for bl in bls:
        mvis = np.asarray(model[bl])
        flgs = ~np.isfinite(mvis)
        if data_flags is not None:
            flgs = flgs | data_flags[bl]
        if model_flags is not None:
            flgs = flgs | np.asarray(model_flags[bl])
        if ant_flags is not None:
            ant1, ant2 = utils.split_bl(bl)
            if ant1 in ant_flags:
                flgs = flgs | ant_flags[ant1]
            if ant2 in ant_flags:
                flgs = flgs | ant_flags[ant2]
        mvis = np.nan_to_num(mvis)
        m2 = np.abs(mvis)**2
        sigma2 = predict_noise_variance_from_autos(bl, autos, dt=dt, df=df, noise_excess=noise_excess)
        good = (~flgs) & (m2 > 0) & np.isfinite(sigma2) & (sigma2 > 0)
        with np.errstate(invalid='ignore', divide='ignore'):
            ratio_here[bl] = np.where(good, data[bl] * np.conj(mvis)
                                      / np.where(m2 > 0, m2, 1), np.nan)
            wgts_here[bl] = np.where(good, m2 / np.where(good, sigma2, 1), 0)
    return DataContainer(ratio_here), DataContainer(wgts_here)


########################################################################
# Model-based firstcal: per-antenna delays and phase offsets
########################################################################


def _solve_per_antenna_weighted_least_squares(vals, wgts, ant_i_idx,
                                              ant_j_idx, nants, mode='pinv'):
    '''Weighted least-squares solve of per-baseline differences for per-antenna
    values, i.e. vals[bl] ~ x[i] - x[j], with the mean over solved antennas
    fixed to 0 (an overall offset is unobservable in differences).

    Arguments:
        vals: ndarray of per-baseline measurements (e.g. delays tau_i - tau_j)
        wgts: ndarray of per-baseline weights (non-positive weights are ignored)
        ant_i_idx / ant_j_idx: int ndarrays indexing each baseline's antennas
        nants: total number of antennas indexed
        mode: linsolve.LinearSolver solve mode (default 'pinv', which gives
            the minimum-norm solution of the singular difference system)

    Returns:
        x: ndarray of length nants with per-antenna solutions; antennas with no
            usable baselines are np.nan
    '''
    ok = np.isfinite(vals) & (wgts > 0)
    ls_data, ls_wgts = {}, {}
    for bi in np.where(ok)[0]:
        eqn = f'x_{ant_i_idx[bi]} - x_{ant_j_idx[bi]}'
        if eqn in ls_data:
            # weighted-average repeated measurements of the same difference
            wtot = ls_wgts[eqn] + wgts[bi]
            ls_data[eqn] = (ls_data[eqn] * ls_wgts[eqn]
                            + vals[bi] * wgts[bi]) / wtot
            ls_wgts[eqn] = wtot
        else:
            ls_data[eqn] = vals[bi]
            ls_wgts[eqn] = wgts[bi]
    x = np.full(nants, np.nan)
    if len(ls_data) > 0:
        # the explicit mean subtraction after the solve removes the
        # degeneracy by fixing the mean to 0
        sol = linsolve.LinearSolver(ls_data, wgts=ls_wgts).solve(mode=mode)
        for i in range(nants):
            if f'x_{i}' in sol:
                x[i] = float(sol[f'x_{i}'])
        solved = np.isfinite(x)
        x[solved] -= x[solved].mean()
    return x


def model_based_firstcal(data_model_ratio, wgts, freqs, mode='pinv',
                         verbose=False):
    '''Solve for per-antenna delays and phase offsets from the phases of the
    data/model ratio (phases only; amplitudes are untouched), independently
    for each integration. Per baseline and integration, the weighted FFT of
    the ratio across frequency peaks at tau_i - tau_j; per-antenna delays
    follow by weighted least squares with the mean delay fixed to 0 (an
    overall delay is unobservable). Per-antenna phase offsets are then solved
    the same way from the delay-corrected mean phases.

    Arguments:
        data_model_ratio: DataContainer from build_data_model_ratio
        wgts: DataContainer of weights from build_data_model_ratio
        freqs: ndarray of frequencies in Hz
        mode: linsolve.LinearSolver solve mode for the per-antenna solves
            (default 'pinv'; see _solve_per_antenna_weighted_least_squares)
        verbose: print statements if True

    Returns:
        dlys: dict mapping (ant, antpol) e.g. (0, 'Jee') to (Ntimes, 1)
            ndarrays of delays in seconds. Antennas with no usable
            cross-baseline data get 0.0.
        offsets: dict mapping (ant, antpol) to (Ntimes, 1) ndarrays of phase
            offsets in radians. Antennas with no usable cross-baseline data
            get 0.0.
    '''
    freqs = np.asarray(freqs)
    df = np.median(np.diff(freqs))
    dlys, offsets = {}, {}
    for pol in sorted({bl[2] for bl in data_model_ratio}):
        bls_here = [bl for bl in data_model_ratio
                    if bl[2] == pol and bl[0] != bl[1]]
        ratio, ant_i_idx, ant_j_idx, antnums = _pack_baseline_arrays(
            data_model_ratio, bls_here)
        wgt_arr = np.asarray([wgts[bl] for bl in bls_here])
        nants = len(antnums)
        nbls, ntimes = ratio.shape[0], ratio.shape[1]
        wgtd_ratio = np.nan_to_num(ratio) * wgt_arr
        solve_wgts = wgt_arr.sum(axis=2)

        # per-(baseline, integration) delays from the FFT peak
        flat_ratio = wgtd_ratio.reshape(nbls * ntimes, -1)
        flat_wgts = solve_wgts.reshape(nbls * ntimes)
        bl_dlys = np.full(nbls * ntimes, np.nan)
        has_wgt = flat_wgts > 0
        if has_wgt.any():
            bl_dlys[has_wgt] = utils.fft_dly(flat_ratio[has_wgt], df,
                                             compute_offset=False)[0].ravel()
        bl_dlys = bl_dlys.reshape(nbls, ntimes)

        # per-antenna delays (degeneracy fixed: mean delay = 0), then
        # per-antenna offsets from delay-corrected mean phases,
        # independently per integration
        ant_dlys = np.full((ntimes, nants), np.nan)
        ant_offsets = np.full((ntimes, nants), np.nan)
        for tind in range(ntimes):
            ant_dlys[tind] = _solve_per_antenna_weighted_least_squares(
                bl_dlys[:, tind], solve_wgts[:, tind], ant_i_idx, ant_j_idx,
                nants, mode=mode)
            with np.errstate(invalid='ignore'):
                dly_phasor = np.exp(
                    -2j * np.pi * freqs[None, :]
                    * np.nan_to_num(ant_dlys[tind, ant_i_idx]
                                    - ant_dlys[tind, ant_j_idx])[:, None])
            resid_phases = np.angle(
                (wgtd_ratio[:, tind] * dly_phasor).sum(axis=1))
            ant_offsets[tind] = _solve_per_antenna_weighted_least_squares(
                resid_phases, solve_wgts[:, tind], ant_i_idx, ant_j_idx,
                nants, mode=mode)

        n_unsolved = int(np.sum(~np.isfinite(ant_dlys).any(axis=0)))
        if n_unsolved > 0:
            utils.echo(f'{n_unsolved} antennas in {pol} have no usable '
                       'cross-baseline data; setting delays/offsets to 0.',
                       verbose=verbose)
        antpol = utils.split_pol(pol)[0]
        for i, antnum in enumerate(antnums):
            dlys[(antnum, antpol)] = np.nan_to_num(ant_dlys[:, i])[:, None]
            offsets[(antnum, antpol)] = np.nan_to_num(ant_offsets[:, i])[:, None]
    return dlys, offsets


def firstcal_gains(dlys, offsets, freqs):
    '''Expand per-antenna delays and offsets into unit-amplitude gain
    waterfalls.

    Arguments:
        dlys: dict mapping (ant, antpol) to (Ntimes, 1) ndarrays of delays in
            seconds, as returned by model_based_firstcal
        offsets: dict mapping (ant, antpol) to (Ntimes, 1) ndarrays of phase
            offsets in radians, as returned by model_based_firstcal
        freqs: ndarray of frequencies in Hz

    Returns:
        gains: dict mapping (ant, antpol) to complex (Ntimes, len(freqs))
            gain waterfalls, exp(2j pi freqs dly + 1j offset)
    '''
    # same convention as redcal.RedundantCalibrator.firstcal
    return {ant: np.exp(2j * np.pi * dly * np.asarray(freqs) + 1j * offsets[ant])
            for ant, dly in dlys.items()}


########################################################################
# Amplitude calibration from the autocorrelations
########################################################################


def calibrate_abs_amp_from_autos(autos, auto_flags=None):
    '''Derive real, positive per-antenna gain amplitudes from the
    autocorrelations: |g_i| = sqrt(auto_i / median-over-antennas auto). The
    median reference divides out the sky, so each antenna's amplitude carries
    its bandpass and receiver temperature relative to the array median. The
    job of this stage is to start the per-channel refinement from roughly the
    right amplitude scale; the refinement then determines the amplitudes
    absolutely from the cross-correlations. Note that these amplitudes are
    BIASED wherever receiver temperatures differ from antenna to antenna:
    each autocorrelation measures |g|^2 * (T_sky + T_rx) while the
    cross-correlations see only the sky signal, so referencing to the median
    auto effectively assumes one common T_rx. That per-antenna (and mostly
    spectrally smooth) error is subsequently absorbed by the refinement.
    (A useful side effect of using the autos: because autocorrelations are
    exempt from cross-correlation-only signal loss ("decoherence"), none of
    that loss is baked into these starting amplitudes, so it appears cleanly
    in the refined gains instead.)

    Arguments:
        autos: DataContainer containing autocorrelations, keys (ant, ant, pol);
            cross-polarized autos (e.g. 'en') are ignored, so a full-Stokes
            DataContainer can be passed directly
        auto_flags: optional DataContainer/dict of flag waterfalls with the
            same keys; flagged cells are excluded from the median reference

    Returns:
        gains: dict mapping (ant, antpol) to real-positive (Ntimes, Nfreqs)
            gain amplitude waterfalls (complex dtype for downstream merging)
    '''
    gains = {}
    for pol in sorted({bl[2] for bl in autos if bl[0] == bl[1]}):
        # cross-polarized "autos" are not autocorrelation power; including
        # them would clobber the co-pol amplitudes, since split_pol('en')[0]
        # is also 'Jee'
        if utils.split_pol(pol)[0] != utils.split_pol(pol)[1]:
            continue
        auto_bls = sorted(bl for bl in autos if bl[0] == bl[1]
                          and bl[2] == pol)
        stack = np.asarray([np.abs(autos[bl]) for bl in auto_bls], dtype=float)
        if auto_flags is not None:
            for i, bl in enumerate(auto_bls):
                if bl in auto_flags:
                    stack[i][np.asarray(auto_flags[bl])] = np.nan
        ref_auto = np.nanmedian(stack, axis=0)
        antpol = utils.split_pol(pol)[0]
        for bl in auto_bls:
            with np.errstate(invalid='ignore', divide='ignore'):
                amp = np.sqrt(np.abs(autos[bl])
                              / np.where(ref_auto > 0, ref_auto, np.nan))
            gains[(bl[0], antpol)] = amp.astype(complex)
    return gains


########################################################################
# Per-channel complex gain refinement
########################################################################


def _shared_channel_flags(ratio_wgts, ant_i_idx, ant_j_idx, nants):
    '''Validate that the flagging pattern (encoded as zero weights) has the
    uniform structure this solver requires and reduce it to a single shared
    flag waterfall. Acceptable flags are combinations of exactly two kinds:
    whole ANTENNAS flagged (every channel of every baseline containing them
    at this time) and channels flagged for ALL baselines at once (e.g.
    array-wide RFI flags). Under that structure every surviving baseline
    sees the same channels, so every participating antenna appears in every
    kept channel and the per-channel systems are exactly nonsingular with no
    regularization. Anything else — a channel flagged for a strict subset of
    baselines, or a fully-flagged baseline between two otherwise-unflagged
    antennas — raises a ValueError rather than being silently repaired: fix
    the flags upstream (the intended file_calibration flagging produces
    exactly the required structure), and exclude unwanted baselines from the
    solve by omitting them, not by flagging them.

    Arguments:
        ratio_wgts: float ndarray (Nbls, Nfreqs) of weights; 0 = flagged
        ant_i_idx / ant_j_idx: int ndarrays of length Nbls indexing antennas
        nants: total number of antennas indexed

    Returns:
        flagged_ants: boolean ndarray over antennas that are entirely flagged
        chan_flags: boolean ndarray over channels; the OR of the surviving
            baselines' flags (identical for each of them, by validation)
    '''
    unflagged = ratio_wgts > 0
    flagged_bls = ~unflagged.any(axis=1)
    # an antenna is flagged if and only if all of its baselines are
    ant_live = np.zeros(nants, dtype=bool)
    np.logical_or.at(ant_live, ant_i_idx, ~flagged_bls)
    np.logical_or.at(ant_live, ant_j_idx, ~flagged_bls)
    flagged_ants = ~ant_live
    unexplained = flagged_bls & ~(flagged_ants[ant_i_idx]
                                  | flagged_ants[ant_j_idx])
    if unexplained.any():
        raise ValueError(
            'Flagging pattern is not uniform: some baselines are entirely '
            'flagged although neither of their antennas is entirely flagged. '
            'Only whole-antenna flags and channels flagged for ALL baselines '
            'are supported; exclude baselines from the solve by omitting '
            'them, not by flagging them.')
    if flagged_bls.all():
        return flagged_ants, np.ones(ratio_wgts.shape[1], dtype=bool)
    chan_flags = ~unflagged[~flagged_bls].all(axis=0)
    if not (unflagged[~flagged_bls] == ~chan_flags[None, :]).all():
        raise ValueError(
            'Flagging pattern is not uniform: only whole-antenna flags and '
            'channels flagged for ALL baselines are supported, but some '
            'channels are flagged for a strict subset of baselines. Fix the '
            'flags upstream (e.g. broadcast per-antenna channel flags to '
            'all antennas) before calling this solver.')
    return flagged_ants, chan_flags


def _antenna_incidence(ant_idx, nants):
    '''Sparse (nants, Nbls) matrix with a 1 at (ant_idx[b], b), so that
    left-multiplying a (Nbls, ...) array by it sums each antenna's rows.
    scipy accumulates those sums in baseline order, exactly as np.bincount
    would (so the two give bit-identical results), but over every column of
    the array at once.'''
    nbls = len(ant_idx)
    return sparse.csr_array((np.ones(nbls), (ant_idx, np.arange(nbls))),
                            shape=(nants, nbls))


def _build_normal_matrices(round_wgts, sel_i, sel_j, inc_i, inc_j, amp_mats,
                           phase_mats):
    '''Build the batched per-channel normal matrices (the matrices of the two
    weighted least-squares systems solved each round). Amplitude equations
    have the form resid ~ eta_i + eta_j — log-amplitudes ADD, because
    |g_i * conj(g_j)| = |g_i| |g_j| — giving matrices with POSITIVE
    off-diagonal couplings that are positive definite under uniform flagging.
    Phase equations have the form resid ~ phi_i - phi_j — phases SUBTRACT,
    from the conjugation of antenna j's gain — giving graph-Laplacian
    matrices whose one exact null direction (a constant added to every
    phase) is removed by pinning the first participating antenna to 0; the
    caller then removes the degeneracy of the resulting update by setting
    its mean phase to 0.

    Arguments:
        round_wgts: (Nbls, Nchans) ndarray of this round's weights, one row
            per baseline in the solve and one column per channel in the batch
        sel_i / sel_j: int ndarrays of each baseline's two antennas'
            positions among the participating antennas; each antenna pair
            may appear in only one baseline
        inc_i / inc_j: _antenna_incidence matrices of sel_i and sel_j
        amp_mats / phase_mats: (Nchans, nsel, nsel) arrays filled in place.
            Only the diagonal and the baselines' cells of amp_mats are
            written (phase_mats is filled from it), so its other cells must
            be 0 on input; buffers from np.zeros can therefore be reused from
            round to round, since that pattern of cells never changes.

    Returns:
        amp_mats: (Nchans, nsel, nsel) log-amplitude system matrices
        phase_mats: (Nchans, nsel - 1, nsel - 1) phase system matrices
            with the first participating antenna pinned
        Both are views of the transposed buffers: the matrices are exactly
        symmetric, so these are the same matrices, but in the column-major
        memory order that LAPACK uses (sparing np.linalg.solve a strided
        copy).
    '''
    # each off-diagonal cell (i, j) of a channel's matrices holds the weight of
    # the one baseline between antennas i and j (positive for amplitudes,
    # negative for phases), so the cells are simply assigned; only the
    # diagonals, each antenna's summed weights, need accumulating
    nsel = inc_i.shape[0]
    diag = (inc_i @ round_wgts + inc_j @ round_wgts).T
    amp_mats[:, sel_i, sel_j] = amp_mats[:, sel_j, sel_i] = round_wgts.T
    np.negative(amp_mats, out=phase_mats)
    on_diag = (slice(None), np.arange(nsel), np.arange(nsel))
    amp_mats[on_diag] = phase_mats[on_diag] = diag
    return (amp_mats.transpose(0, 2, 1),
            phase_mats.transpose(0, 2, 1)[:, 1:, 1:])


def _phase_sync_init(phasors, round_wgts, sel_i, sel_j, nsel, sync_tol=1e-3,
                     sync_maxiter=200):
    '''Wrap-immune initialization of per-antenna phases by eigenvector phase
    synchronization, batched over channels.

    The problem: given noisy unit-modulus baseline measurements
    u_ij ~ exp(1j * (phi_i - phi_j)) with weights w_ij, estimate per-antenna
    phases phi_i. The obvious approach — weighted least squares on the
    measured angles, angle(u_ij) ~ phi_i - phi_j — is WRAP-BLIND: each
    measured angle determines phi_i - phi_j only modulo 2 pi, so once the
    true phases span more than ~1 radian the linear solve lands on the wrong
    branch. This initialization instead works with the phasors themselves,
    so no angle is ever unwrapped: build the Hermitian matrix
    S[i, j] = w_ij * u_ij (with S[j, i] its conjugate). Up to noise,
    S[i, j] = w_ij * v_i * conj(v_j) for the true phasor vector
    v_i = exp(1j * phi_i), which makes v the leading eigenvector of S; power
    iteration converges to it, and the angles of its entries are the desired
    phases. (This is the standard eigenvector method for the angular
    synchronization problem — see e.g. Singer 2011, Applied and
    Computational Harmonic Analysis, 30, 20.) Iteration stops when the
    largest per-antenna angle change falls below sync_tol. The returned
    angles have their mean over antennas subtracted, since an overall phase
    is unobservable in baseline differences.

    Arguments:
        phasors: (Nbls, Nchans) complex ndarray of unit-modulus measurements
            u_ij, one row per baseline and one column per channel in the batch
        round_wgts: (Nbls, Nchans) ndarray of weights
        sel_i / sel_j: int ndarrays of each baseline's two antennas'
            positions among the participating antennas; each antenna pair
            may appear in only one baseline
        nsel: number of participating antennas
        sync_tol: convergence threshold in radians
        sync_maxiter: iteration cap

    Returns:
        phases: (Nchans, nsel) ndarray of initial per-antenna phases,
            mean 0 over antennas in each channel
    '''
    # each baseline has its own two cells in each channel's matrix
    nchans = phasors.shape[1]
    sync_mats = np.zeros((nchans, nsel, nsel), dtype=np.complex64)
    sync_mats[:, sel_i, sel_j] += (round_wgts * phasors).astype(np.complex64).T
    sync_mats[:, sel_j, sel_i] += (round_wgts * np.conj(phasors)).astype(np.complex64).T
    eigvec = np.ones((nchans, nsel, 1), dtype=np.complex64)
    phases = np.zeros((nchans, nsel))
    for _ in range(sync_maxiter):
        # one power-iteration step toward the leading eigenvector
        eigvec = sync_mats @ eigvec
        eigvec /= np.linalg.norm(eigvec, axis=1, keepdims=True) + 1e-30
        new_phases = np.angle(eigvec[:, :, 0])
        new_phases -= new_phases.mean(axis=1, keepdims=True)
        max_change = np.max(np.abs(np.angle(np.exp(
            1j * (new_phases - phases)))))
        phases = new_phases
        if max_change < sync_tol:
            break
    return phases


def _solve_or_nan(mats, rhs):
    '''np.linalg.solve over a stack of systems, with np.nan solutions for any singular
    members instead of a raise. LAPACK judges near-singular matrices platform-dependently
    (OpenBLAS raises where Accelerate returns garbage), so a diverging channel's collapsed
    normal matrix must not take down the whole batch: its np.nan updates propagate into
    non-finite gains that the refinement loop detects and drops next round.'''
    try:
        return np.linalg.solve(mats, rhs)
    except np.linalg.LinAlgError:
        solutions = np.full(rhs.shape, np.nan)
        for k in range(mats.shape[0]):
            try:
                solutions[k] = np.linalg.solve(mats[k], rhs[k])
            except np.linalg.LinAlgError:
                pass
        return solutions


def _solve_logamp_updates(amp_mats, inc_i, inc_j, round_wgts, resids):
    '''Solve the batched linear weighted least-squares systems for the
    per-antenna log-amplitude updates. Each (baseline, channel) cell
    contributes the equation resid ~ eta_i + eta_j, so both antennas'
    right-hand sides accumulate the residual with POSITIVE sign (see
    _build_normal_matrices). round_wgts and resids are (Nbls, Nchans)
    arrays; inc_i / inc_j are the _antenna_incidence matrices of the
    baselines' two antennas.

    Returns: (Nchans, nsel) ndarray of log-amplitude updates eta.'''
    wgtd_resids = round_wgts * resids
    amp_rhs = (inc_i @ wgtd_resids + inc_j @ wgtd_resids).T
    return _solve_or_nan(amp_mats, amp_rhs[:, :, None])[:, :, 0]


def _solve_phase_updates(phase_mats, inc_i, inc_j, round_wgts, resids):
    '''Solve the batched linear weighted least-squares systems for the
    per-antenna phase updates. Each (baseline, channel) cell contributes the
    equation resid ~ phi_i - phi_j (the sign flip comes from the
    conjugation of antenna j's gain). The systems are the reduced ones with
    the first participating antenna pinned to 0 (see
    _build_normal_matrices); the caller removes the degeneracy of the full
    update by setting its mean phase to 0. Arguments as in
    _solve_logamp_updates.

    Returns: (Nchans, nsel) ndarray of phase updates phi, with the pinned
        antenna's entry equal to 0.'''
    wgtd_resids = round_wgts * resids
    phase_rhs = (inc_i @ wgtd_resids - inc_j @ wgtd_resids).T
    delta_phase = np.zeros(phase_rhs.shape)
    delta_phase[:, 1:] = _solve_or_nan(phase_mats,
                                       phase_rhs[:, 1:, None])[:, :, 0]
    return delta_phase


def _relative_chi2_gradient(vis_ratio, ratio_wgts, full_gains, ant_i_idx,
                            ant_j_idx):
    '''Compute the convergence check reported in meta['conv_crit']: the
    per-channel MAXIMUM of the relative gradient of chi^2 over all solved
    antennas. At the exact weighted least-squares optimum the gradient of
    chi^2 with respect to every gain vanishes — equivalently, every gain
    equals the weighted projection of the data onto the other antennas'
    gains, g_i = sum_j(w_ij * z_ij * g_j) / sum_j(w_ij * |g_j|^2) = U / D — so
    max |U/D - g| / |g|, the chi^2 gradient normalized by the local
    curvature D and gain scale, measures how far each cell is from the
    optimum, independently of the solver's own update sizes. Taking maxima
    (never a median or percentile) is deliberate: a median criterion can
    declare victory while an entire contiguous band remains unconverged.

    NOTE: this deliberately differs from redcal's conv_crit, which is the
    relative step between iterations. A step-size rule shows that the
    solver stopped moving (true distance ~ step / (1 - contraction rate)),
    not that the solution is near the optimum; the chi^2 gradient measures
    distance from the optimum directly and works for gains from any
    solver. The 'iter'/'conv_crit' meta keys are shared with redcal, but
    conv_crit's semantics differ as described here.

    Returns: (Nfreqs,) ndarray of the max residual over solved antennas in
        each channel; np.nan for channels with no solved cells.'''
    wgtd_ratio = np.nan_to_num(vis_ratio) * ratio_wgts
    gains_zeroed = np.nan_to_num(full_gains)
    abs2_gains = np.abs(gains_zeroed)**2
    # each antenna's sums over the baselines it is first in and then over
    # those it is second in are one product with the stacked incidence
    # matrix; the numerator's real and imaginary parts are summed as reals,
    # through float64 views of complex128 terms
    both_ants = _antenna_incidence(np.concatenate([ant_i_idx, ant_j_idx]),
                                   full_gains.shape[0])
    numerator_terms = np.concatenate(
        [wgtd_ratio * gains_zeroed[ant_j_idx],
         np.conj(wgtd_ratio) * gains_zeroed[ant_i_idx]], dtype=complex)
    numerator = (both_ants @ numerator_terms.view(float)).view(complex)
    denominator = both_ants @ np.concatenate(
        [ratio_wgts * abs2_gains[ant_j_idx], ratio_wgts * abs2_gains[ant_i_idx]])
    with np.errstate(invalid='ignore', divide='ignore'):
        resid = np.abs(numerator / np.maximum(denominator, 1e-30)
                       - full_gains) / np.abs(full_gains)
    solved_cells = np.isfinite(full_gains) & (denominator > 0)
    per_chan = np.full(full_gains.shape[1], np.nan)
    solved_chans = solved_cells.any(axis=0)
    per_chan[solved_chans] = np.where(solved_cells, resid,
                                      -np.inf).max(axis=0)[solved_chans]
    return per_chan


def _alternating_gain_updates(cell_ratio, cell_wgts, sel_i, sel_j, inc_i, inc_j,
                              init_gains, tol, maxiter):
    '''The fallback for channels that Gauss-Newton cannot solve (see
    _refine_gains_single_pol_time): alternating updates of the complex gains
    themselves, as in StEFCal (Salvini & Wijnholds 2014, A&A 571, A97). Each
    round sets every antenna's gain to the weighted projection of its data onto
    the other antennas' gains,

        g_i <- sum_j(w_ij * z_ij * g_j) / sum_j(w_ij * |g_j|^2),

    averaging with the previous gains every other round to damp oscillation.
    Gauss-Newton works in log-amplitude and phase, which break down as an
    antenna's gain approaches zero (log|g| runs off and its phase becomes
    undefined), and that is how it fails when one antenna's gain is barely
    determined in a channel. These updates stay well defined there. Each round's
    undamped update is exactly the relative chi^2 gradient that
    _relative_chi2_gradient reports, so a channel converges when its largest
    falls below tol. The overall phase is then fixed as Gauss-Newton fixes it:
    the mean over antennas of each gain's phase change from init_gains is set to
    0 (the same convention unless an antenna's phase moved by more than pi).

    Arguments:
        cell_ratio, cell_wgts: (Nbls, Nchans) data/model ratios and weights of
            the participating baselines, as in _refine_gains_single_pol_time
        sel_i, sel_j, inc_i, inc_j: each baseline's two antennas among the
            participating ones, and their _antenna_incidence matrices
        init_gains: (nsel, Nchans) starting gains
        tol: convergence threshold on the largest relative chi^2 gradient
        maxiter: maximum number of rounds

    Returns:
        gains: (nsel, Nchans) ndarray of gains
        iters: (Nchans,) int ndarray of the rounds each channel used
        converged: (Nchans,) bool ndarray, False where a channel did not
            converge within maxiter rounds or went non-finite
    '''
    gains = init_gains.copy()
    nchans = gains.shape[1]
    # a channel whose starting gains are not all finite never starts, and counts as unconverged
    active = np.all(np.isfinite(gains), axis=0)
    converged = np.zeros(nchans, dtype=bool)
    iters = np.zeros(nchans, dtype=int)
    wgtd_ratio = cell_wgts * cell_ratio
    for niter in range(1, maxiter + 1):
        # only channels still iterating are updated, so converged ones cost nothing
        idx = np.where(active)[0]
        if len(idx) == 0:
            break
        gains_here = gains[:, idx]
        gi, gj = gains_here[sel_i], gains_here[sel_j]
        with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
            # z_ij ~ g_i conj(g_j), so each baseline predicts its first antenna's gain through
            # z_ij g_j ~ g_i |g_j|^2 and its second's through conj(z_ij) g_i ~ g_j |g_i|^2;
            # the incidence matrices sum those over each antenna's baselines
            numerator = (inc_i @ (wgtd_ratio[:, idx] * gj)
                         + inc_j @ (np.conj(wgtd_ratio[:, idx]) * gi))
            denominator = (inc_i @ (cell_wgts[:, idx] * np.abs(gj)**2)
                           + inc_j @ (cell_wgts[:, idx] * np.abs(gi)**2))
            # every antenna is updated at once, from the previous round's gains
            new_gains = numerator / denominator
            # the undamped step relative to each gain is the relative chi^2 gradient
            # (as in _relative_chi2_gradient), so convergence is judged before damping
            rel_gradient = np.max(np.abs(new_gains - gains_here)
                                  / np.abs(gains_here), axis=0)
        if niter % 2 == 0:
            # undamped updates can bounce between two states; averaging every other
            # round damps that, as in StEFCal
            new_gains = (new_gains + gains_here) / 2
        gains[:, idx] = new_gains
        iters[idx] = niter
        # a channel whose gains went non-finite stops, unconverged
        diverged = ~np.all(np.isfinite(new_gains), axis=0)
        done = (rel_gradient < tol) & ~diverged
        converged[idx[done]] = True
        active[idx[done | diverged]] = False
    # the solution is defined only up to one overall phase per channel: fix it as
    # Gauss-Newton does, by zeroing the mean phase change from init_gains
    with np.errstate(invalid='ignore'):
        phase_change = np.angle(gains / init_gains)
    gains *= np.exp(-1j * phase_change.mean(axis=0))[None, :]
    return gains, iters, converged


def _refine_gains_single_pol_time(vis_ratio, ratio_wgts, ant_i_idx, ant_j_idx,
                                  nants, refine_tol=1e-8,
                                  refine_maxiter=100, sync_tol=1e-3,
                                  sync_maxiter=200, fallback_maxiter=200000,
                                  max_divergent_chan_frac=0.0, verbose=False):
    '''Solve for per-antenna, per-channel complex gains g such that
    vis_ratio ~ g_i * conj(g_j) on each baseline, for a single
    (time, polarization).

    The model is BILINEAR in the gains, so the problem itself is not linear.
    It is solved by iteratively linearized weighted least squares
    (Gauss-Newton) — the same strategy as redcal's lincal/omnical — with
    every channel independent and solved as one batch of small dense
    systems:

        1. Initialization: log-amplitudes come from the EXACTLY linear
           system log|vis_ratio_ij| = log|g_i| + log|g_j|; phases come from
           wrap-immune eigenvector phase synchronization (_phase_sync_init),
           because a linearized solve on measured angles cannot be used to
           start — angles are only known modulo 2 pi.
        2. Gauss-Newton rounds: writing the update as
           g <- g * exp(eta + 1j * phi), the residual ratio
           vis_ratio / (g_i * conj(g_j)) = exp(eta_i + eta_j
           + 1j * (phi_i - phi_j)), which is approximately
           1 + (eta_i + eta_j) + 1j * (phi_i - phi_j) for small updates. To
           first order the two kinds of unknowns separate: the REAL part
           minus 1 gives a linear system for the log-amplitude updates and
           the IMAGINARY part gives a linear system for the phase updates.
           Both are solved exactly each round; iterating drives the
           linearization error to zero. Channels whose largest update falls
           below refine_tol drop out of the batch early.
        3. Fallback: channels that diverge or exhaust refine_maxiter are
           solved again from the initialization by alternating updates of the
           complex gains themselves (_alternating_gain_updates). Gauss-Newton
           fails when one antenna's gain is barely determined in a channel:
           its least-squares amplitude can lie near zero, where log|g| runs
           off and its phase is undefined. The alternating updates stay well
           defined there and converge to the same stationary point wherever
           both converge, but take several times more rounds, so they are
           used only where Gauss-Newton fails.

    Relation to redcal's estimators and the logcal bias: only the
    initialization is logcal-like. Linearizing g_i * conj(g_j) shows that
    each Gauss-Newton round solves the normal equations of the UNTRANSFORMED
    complex objective chi^2 = sum_ij w_ij |vis_ratio_ij - g_i * conj(g_j)|^2
    (the (|g_i| |g_j|)^2 weight factor is that objective's Jacobian), so the
    converged solution is the stationary point of the complex chi^2 —
    exactly what _relative_chi2_gradient checks — independent of the
    starting point. The low-signal-to-noise bias of logcal identified by
    Liu et al. (2010, MNRAS 408, 1029) afflicts estimators whose FINAL
    answer is the log-space optimum; here the log-space solve only starts
    the iteration. (Iterating in log space instead was observed, during this
    algorithm's development, to converge to a measurably offset optimum at
    low signal-to-noise — which is why the rounds target the complex
    objective.) The remaining bias is the generic second-order-in-noise bias
    of any nonlinear least-squares fit, shared with redcal's lincal/omnical.

    The flags (zero weights) are required to have a uniform structure —
    whole antennas flagged plus channels flagged for all baselines at once —
    which is validated and reduced to a single shared flag waterfall
    (_shared_channel_flags); this makes every system exactly nonsingular
    with no regularization. The overall phase degeneracy is fixed by pinning
    one antenna inside the solves and then removing the degeneracy from each
    update by setting its mean phase to 0 over participating antennas — the
    same convention as redcal.remove_degen_gains. Each channel converges
    when its largest update falls below refine_tol; channels that diverge
    or exhaust refine_maxiter go to the fallback, and those it cannot
    converge within fallback_maxiter rounds fail, raising a RuntimeError if
    more fail than max_divergent_chan_frac allows. The maximum relative chi^2
    gradient over ALL solved cells (_relative_chi2_gradient) is then
    computed as an independent check on the solution and reported in
    meta['conv_crit'].

    Arguments:
        vis_ratio: complex ndarray (Nbls, Nfreqs) of data/model ratios
            divided by g0_i * conj(g0_j). Cells are excluded by zero
            weights (non-finite ratios must carry zero weight); exactly-zero
            ratios are dropped from the solve as if flagged. Baselines
            that should not participate (e.g. intra-SNAP) must be omitted
            from the input, not flagged.
        ratio_wgts: float ndarray (Nbls, Nfreqs) of inverse-variance weights
            for vis_ratio; 0 excludes a cell
        ant_i_idx / ant_j_idx: int ndarrays of length Nbls indexing antennas;
            each pair of distinct antennas may appear in only one baseline
        nants: total number of antennas indexed
        refine_tol: convergence threshold on the largest per-(antenna,
            channel) update
        refine_maxiter: maximum number of Gauss-Newton rounds
        sync_tol: convergence threshold (radians) for the phase
            synchronization initialization (see _phase_sync_init)
        sync_maxiter: iteration cap for the phase synchronization
        fallback_maxiter: maximum number of rounds of the fallback for
            channels Gauss-Newton cannot solve (_alternating_gain_updates);
            0 turns the fallback off. Each channel stops as soon as it
            converges, so the cap costs nothing for channels that do; it is
            set about twice as high as the ~10^5 rounds the slowest channels
            have needed on real data that we've observed so far.
        max_divergent_chan_frac: fraction of channels allowed to fail
            (diverge or exhaust refine_maxiter, and then fallback_maxiter)
            and come back as np.nan
            instead of raising an error. Default 0.0 requires all to
            converge; a small allowance lets coarse antenna-exclusion
            rounds, which take a median over channels, proceed to remove
            whatever antenna made those channels fail.
        verbose: print statements if True

    Returns:
        gains: complex ndarray (nants, Nfreqs); np.nan where unsolved
        meta: dict of per-channel (Nfreqs,) arrays, following redcal's
            solve_iteratively convention: 'iter' (rounds each channel
            used before its early exit, counting the fallback's rounds
            for channels it solved; 0 where flagged, -1 where it failed)
            and 'conv_crit' (max relative chi^2 gradient over antennas in
            each channel; np.nan where flagged or failed), plus
            'divergent_chans', the indices of the failed channels, and
            'fallback_chans', the indices of the channels the fallback
            solved

    Raises:
        ValueError: if max_divergent_chan_frac is not between 0 and 1, if
            an antenna pair appears in more than one baseline (repeated or
            reversed) or a baseline pairs an antenna with itself, if the
            flagging pattern is not uniform (see _shared_channel_flags), or
            if any unflagged cell has a non-finite data/model ratio (flags or
            zero weights must cover all bad data)
        RuntimeError: if more channels fail than
            max_divergent_chan_frac allows. Failed channels always come
            back as np.nan, never as partial solutions: partially
            converged channels retain memory of the initialization and
            can imprint coherent per-antenna spectral structure.
    '''
    if not 0.0 <= max_divergent_chan_frac <= 1.0:
        raise ValueError('max_divergent_chan_frac must be a fraction between '
                         f'0 and 1, got {max_divergent_chan_frac}.')
    # each baseline needs its own two cells, (i, j) and (j, i), in the normal
    # matrices (see _build_normal_matrices)
    pairs = np.concatenate([ant_i_idx * nants + ant_j_idx,
                            ant_j_idx * nants + ant_i_idx])
    if len(np.unique(pairs)) < len(pairs):
        raise ValueError(
            'Each antenna pair may appear in only one baseline: repeated or '
            'reversed baselines, and baselines pairing an antenna with itself, '
            'are not supported.')
    nfreqs = vis_ratio.shape[1]

    # validate the flags and reduce them to one shared waterfall: whole
    # antennas out, plus channels flagged for everyone; guarantees that the
    # linear systems below are exactly nonsingular (no regularization)
    flagged_ants, chan_flags = _shared_channel_flags(ratio_wgts, ant_i_idx,
                                                     ant_j_idx, nants)
    sel_ants = np.where(~flagged_ants)[0]
    nsel = len(sel_ants)
    good_chan_idx = np.where(~chan_flags)[0]
    nchans = len(good_chan_idx)

    # that structure makes the unflagged cells a dense block: every baseline
    # between two unflagged antennas, in every kept channel. So the solve
    # works on (baseline, channel) arrays of just those cells, with antennas
    # renumbered among the participating ones (sel_i and sel_j hold each
    # baseline's two antennas).
    live_bls = np.where(~(flagged_ants[ant_i_idx] | flagged_ants[ant_j_idx]))[0]
    ant_map = np.full(nants, -1)
    ant_map[sel_ants] = np.arange(nsel)
    sel_i, sel_j = ant_map[ant_i_idx[live_bls]], ant_map[ant_j_idx[live_bls]]
    inc_i, inc_j = _antenna_incidence(sel_i, nsel), _antenna_incidence(sel_j, nsel)
    cell_wgts = ratio_wgts[np.ix_(live_bls, good_chan_idx)]
    cell_ratio = vis_ratio[np.ix_(live_bls, good_chan_idx)]

    # non-finite cells mean bad data without accompanying flags, so fail loudly
    bad_entries = ~np.isfinite(cell_ratio)
    if bad_entries.any():
        raise ValueError(
            f'{int(bad_entries.sum())} unflagged (baseline, channel) cells '
            'have non-finite data/model ratio. Flags or zero '
            'weights must cover all bad data.')
    # exactly-zero cells can be legitimate low-SNR data (due to quantization), but
    # they carry no usable phase and would poison the log-amplitude, so those
    # visibilities are dropped from the solve, exactly as if they had been flagged:
    # zero weight (every other cell's is positive), and a placeholder ratio of 1
    # that keeps their null contributions finite
    zero_cells = cell_ratio == 0
    cell_wgts = np.where(zero_cells, 0.0, cell_wgts)
    cell_ratio = np.where(zero_cells, 1.0, cell_ratio)

    # every round's normal matrices share one pattern of nonzero cells, so they
    # are filled into the same zero-initialized buffers (see
    # _build_normal_matrices)
    amp_buf, phase_buf = np.zeros((2, nchans, nsel, nsel))
    gains = np.ones((nsel, nchans), dtype=complex)
    active_chans = np.ones(nchans, dtype=bool)   # channels still iterating
    failed_chans = np.zeros(nchans, dtype=bool)  # channels that gave up (nan)
    max_failed = int(np.floor(max_divergent_chan_frac * nchans))
    chan_iters = np.zeros(nfreqs, dtype=int)     # rounds each channel used
    niter = 0
    while niter <= refine_maxiter and active_chans.any():
        # restrict to the channels still iterating (no copies while all are)
        active_idx = np.where(active_chans)[0]
        batch = slice(None) if len(active_idx) == nchans else active_idx
        wgts_here = cell_wgts[:, batch]
        gains_here = gains[:, batch]

        # residual ratio: the data with the current gain model divided out;
        # exactly exp(eta_i + eta_j + 1j * (phi_i - phi_j)) for the updates
        # (eta, phi) that remain to be solved
        gi, gj = gains_here[sel_i], gains_here[sel_j]
        with np.errstate(invalid='ignore', divide='ignore'):
            resid_ratio = cell_ratio[:, batch] / (gi * np.conj(gj))
        # weights for this round: the initialization uses the data weights, while
        # Gauss-Newton rounds propagate them through the division by the current
        # gains, which multiplies each inverse variance weight by (|g_i| |g_j|)^2
        with np.errstate(over='ignore', invalid='ignore'):
            abs_gains = np.abs(gains_here)
            round_wgts = (wgts_here if niter == 0
                          else wgts_here * (abs_gains[sel_i] * abs_gains[sel_j])**2)

        # inputs were validated above, so this can only be divergence: either
        # non-finite residuals, or weights that overflowed or underflowed as the
        # gains ran away (which would leave the normal matrices unsolvable, and
        # LAPACK reports that differently on different platforms). Drop the
        # offending channels and carry on; whether too many failed is decided
        # after the solve and the fallback. (Cells dropped from the solve above
        # don't count.)
        bad = ((~np.isfinite(resid_ratio) | ~np.isfinite(round_wgts)
                | (round_wgts <= 0)) & (wgts_here > 0))
        if bad.any():
            newly_failed = active_idx[bad.any(axis=0)]
            failed_chans[newly_failed] = True
            active_chans[newly_failed] = False
            continue

        if niter == 0:
            # ---- initialization round ----
            amp_mats, phase_mats = _build_normal_matrices(
                round_wgts, sel_i, sel_j, inc_i, inc_j,
                amp_buf[:len(active_idx)], phase_buf[:len(active_idx)])
            # log-amplitudes: log|resid_ratio| = eta_i + eta_j is exactly
            # linear in the log-amplitudes — no approximation needed
            amp_resids = np.log(np.abs(resid_ratio))
            # phases: wrap-immune eigenvector synchronization (see helper)
            delta_phase = _phase_sync_init(
                resid_ratio / np.abs(resid_ratio), round_wgts, sel_i, sel_j,
                nsel, sync_tol=sync_tol, sync_maxiter=sync_maxiter)
        else:
            # ---- Gauss-Newton round ----
            amp_mats, phase_mats = _build_normal_matrices(
                round_wgts, sel_i, sel_j, inc_i, inc_j,
                amp_buf[:len(active_idx)], phase_buf[:len(active_idx)])
            # linearize: Im(resid_ratio) ~ phi_i - phi_j and
            # Re(resid_ratio) - 1 ~ eta_i + eta_j
            delta_phase = _solve_phase_updates(
                phase_mats, inc_i, inc_j, round_wgts, np.imag(resid_ratio))
            amp_resids = np.real(resid_ratio) - 1.0
        delta_logamp = _solve_logamp_updates(amp_mats, inc_i, inc_j,
                                             round_wgts, amp_resids)

        # remove the phase degeneracy by setting the update's mean over
        # participating antennas to 0 (same convention as
        # redcal.remove_degen_gains), then apply both updates
        # multiplicatively
        delta_phase -= delta_phase.mean(axis=1, keepdims=True)
        # a diverging channel overflows here before the next round detects
        # and reports its non-finite residual, so the overflow is expected
        with np.errstate(over='ignore', invalid='ignore'):
            gains[:, batch] = gains_here * np.exp(delta_logamp.T
                                                  + 1j * delta_phase.T)
        if niter == 0:
            init_gains = gains.copy()  # where the fallback starts

        # channels whose largest update is below tolerance are converged
        # and drop out of subsequent rounds; record the rounds each used
        # (redcal's solve_iteratively likewise reports per-channel counts)
        if niter > 0:
            max_update = np.hypot(delta_logamp, delta_phase).max(axis=1)
            dropped = active_idx[max_update < refine_tol]
            active_chans[dropped] = False
            chan_iters[good_chan_idx[dropped]] = niter + 1
        niter += 1
    # channels still active exhausted refine_maxiter: they fail too, unless
    # the fallback solves them (or the ones that diverged)
    unconverged = active_chans.copy()
    failed_chans |= unconverged
    fallback_chans = np.zeros(nchans, dtype=bool)
    if fallback_maxiter > 0 and failed_chans.any():
        retry = np.where(failed_chans)[0]
        retry_gains, retry_iters, solved = _alternating_gain_updates(
            cell_ratio[:, retry], cell_wgts[:, retry], sel_i, sel_j, inc_i,
            inc_j, init_gains[:, retry], refine_tol, fallback_maxiter)
        rescued = retry[solved]
        gains[:, rescued] = retry_gains[:, solved]
        chan_iters[good_chan_idx[rescued]] = retry_iters[solved]
        fallback_chans[rescued] = True
        failed_chans[rescued] = False
        unconverged[rescued] = False
        utils.echo(f'The fallback solved {len(rescued)} of the {len(retry)} '
                   'channels Gauss-Newton could not.', verbose=verbose)

    # embed into the full (antenna, channel) grid, blanking failed channels
    # first so nothing downstream ever sees a partial solution
    gains[:, failed_chans] = np.nan
    full_gains = np.full((nants, nfreqs), np.nan, dtype=complex)
    full_gains[np.ix_(sel_ants, good_chan_idx)] = gains

    conv_crit = _relative_chi2_gradient(vis_ratio, ratio_wgts, full_gains,
                                        ant_i_idx, ant_j_idx)
    conv_crit[good_chan_idx[failed_chans]] = np.nan
    chan_iters[good_chan_idx[failed_chans]] = -1   # 0 is reserved for flagged
    if failed_chans.sum() > max_failed:
        worst = (np.nanmax(conv_crit) if np.any(np.isfinite(conv_crit))
                 else np.nan)
        raise RuntimeError(
            f'Per-channel gain refinement did not converge: '
            f'{int(failed_chans.sum())} channels failed '
            f'{good_chan_idx[failed_chans].tolist()} '
            f'({int((failed_chans & ~unconverged).sum())} diverged and '
            f'{int(unconverged.sum())} were still above refine_tol={refine_tol} '
            f'after {refine_maxiter} Gauss-Newton rounds'
            + (f', and none converged in {fallback_maxiter} fallback rounds' if fallback_maxiter > 0 else '')
            + f'; max relative chi^2 gradient over solved channels {worst:.2e}). '
            'Do not proceed with unconverged gains.')
    return full_gains, {'iter': chan_iters, 'conv_crit': conv_crit,
                        'divergent_chans': good_chan_idx[failed_chans],
                        'fallback_chans': good_chan_idx[fallback_chans]}


def refine_gains(data_model_ratio, wgts, g0, ant_to_SNAP_dict=None,
                 refine_tol=1e-8, refine_maxiter=100,
                 sync_tol=1e-3, sync_maxiter=200, fallback_maxiter=200000,
                 max_divergent_chan_frac=0.0, verbose=False):
    '''Solve for per-antenna, per-channel refined gains on cross baselines,
    given starting gains g0. The data/model ratio divided by g0_i g0_j^* should
    be ~1 up to per-antenna corrections beyond g0 — including any per-SNAP
    cross-correlation-only signal loss, which is the quantity this stage is
    designed to capture. If ant_to_SNAP_dict is given, only baselines between
    antennas on DIFFERENT SNAPs are used (intra-SNAP baselines are exempt from
    decoherence and would bias it toward zero).

    Arguments:
        data_model_ratio: DataContainer from build_data_model_ratio
        wgts: DataContainer of weights from build_data_model_ratio
        g0: dict mapping (ant, antpol) to starting gain waterfalls (e.g. the
            product of firstcal_gains and calibrate_abs_amp_from_autos gains)
        ant_to_SNAP_dict: optional dict mapping antenna numbers to SNAP IDs
            (any hashable). If given, EVERY antenna appearing in any cross
            baseline of data_model_ratio must be present, whether or not it
            ends up in the solve (raises ValueError otherwise); if None, all
            cross baselines participate.
        refine_tol, refine_maxiter, sync_tol, sync_maxiter,
            fallback_maxiter, max_divergent_chan_frac: see
            _refine_gains_single_pol_time
        verbose: print statements if True

    Returns:
        refined_gains: dict mapping (ant, antpol) to complex (Ntimes, Nfreqs)
            gain waterfalls; np.nan where unsolved
        meta: dict with 'iter', 'conv_crit', and 'divergent_chans', each
            keyed by (time index, pol) (see
            _refine_gains_single_pol_time)

    Raises:
        ValueError: if ant_to_SNAP_dict is given but missing antennas, if
            an antenna pair appears in more than one baseline (e.g. both
            (i, j) and (j, i)), if the flagging pattern is not uniform (see
            _shared_channel_flags), or if any unflagged cell has non-finite
            data/model ratio
        RuntimeError: if any (time, pol) has more failed channels than
            max_divergent_chan_frac allows
    '''
    bls = [bl for bl in data_model_ratio if bl[0] != bl[1]]
    all_antnums = sorted({antnum for bl in bls for antnum in bl[:2]})
    if ant_to_SNAP_dict is not None:
        missing = [antnum for antnum in all_antnums
                   if antnum not in ant_to_SNAP_dict]
        if len(missing) > 0:
            raise ValueError('ant_to_SNAP_dict is missing antennas that '
                             f'appear in the data: {missing}. All antennas '
                             'must be mapped to SNAPs if any are.')

    refined_gains = {}
    meta = {'iter': {}, 'conv_crit': {}, 'divergent_chans': {}, 'fallback_chans': {}}
    for pol in sorted({bl[2] for bl in bls}):
        antpol = utils.split_pol(pol)[0]
        bls_here = [bl for bl in bls if bl[2] == pol
                    and (bl[0], antpol) in g0 and (bl[1], antpol) in g0]
        if ant_to_SNAP_dict is not None:
            # intra-SNAP baselines are excluded from the solve by omission
            # (they are exempt from decoherence and would bias it low)
            n_cross = len(bls_here)
            bls_here = [bl for bl in bls_here
                        if ant_to_SNAP_dict[bl[0]] != ant_to_SNAP_dict[bl[1]]]
            utils.echo(f'{len(bls_here)} of {n_cross} {pol} baselines are '
                       'inter-SNAP and enter the solve', verbose=verbose)
        if len(bls_here) == 0:
            continue
        ratio, ant_i_idx, ant_j_idx, antnums = _pack_baseline_arrays(
            data_model_ratio, bls_here)
        wgt_arr = np.asarray([wgts[bl] for bl in bls_here])
        g0_arr = np.asarray([g0[(antnum, antpol)] for antnum in antnums])
        nants = len(antnums)
        ntimes, nfreqs = ratio.shape[1], ratio.shape[2]

        for antnum in antnums:
            refined_gains[(antnum, antpol)] = np.full((ntimes, nfreqs), np.nan,
                                                   dtype=complex)
        for tind in range(ntimes):
            gain_ij = g0_arr[ant_i_idx, tind] * np.conj(g0_arr[ant_j_idx, tind])
            with np.errstate(invalid='ignore', divide='ignore'):
                vis_ratio = np.where(
                    np.isfinite(gain_ij) & (np.abs(gain_ij) > 0),
                    ratio[:, tind] / gain_ij, np.nan)
            ratio_wgts = np.where(np.isfinite(vis_ratio),
                                  wgt_arr[:, tind] * np.abs(gain_ij)**2, 0)
            gains_here, meta_here = _refine_gains_single_pol_time(
                vis_ratio, ratio_wgts, ant_i_idx, ant_j_idx, nants,
                refine_tol=refine_tol,
                refine_maxiter=refine_maxiter, sync_tol=sync_tol,
                sync_maxiter=sync_maxiter, fallback_maxiter=fallback_maxiter,
                max_divergent_chan_frac=max_divergent_chan_frac,
                verbose=verbose)
            utils.echo(f't{tind} {pol}: {int(meta_here["iter"].max())} '
                       'rounds, max relative chi^2 gradient '
                       f'{np.nanmax(meta_here["conv_crit"]):.2e}',
                       verbose=verbose)
            for i, antnum in enumerate(antnums):
                refined_gains[(antnum, antpol)][tind] = gains_here[i]
            for key in meta:
                meta[key][(tind, pol)] = meta_here[key]
    return refined_gains, meta


########################################################################
# Full staged calibration pipeline
########################################################################


def sky_calibrate(data, model, autos=None, data_flags=None, model_flags=None,
                  ant_flags=None, auto_flags=None, ant_to_SNAP_dict=None,
                  freqs=None, bls=None, dt=None, df=None, noise_excess=1.0,
                  refine_tol=1e-8, refine_maxiter=100, sync_tol=1e-3,
                  sync_maxiter=200, fallback_maxiter=200000,
                  max_divergent_chan_frac=0.0, verbose=False):
    '''Run the full staged sky-model-based calibration: data/model ratio →
    firstcal delays and offsets → autocorrelation-based amplitudes → per-channel
    refinement on (inter-SNAP) cross baselines. Returns gains g = g0 * refined,
    where g0 (firstcal phases × auto-derived amplitudes) is constructed so that
    per-SNAP cross-correlation-only signal loss can land only in the refined
    gains.

    Arguments:
        data: DataContainer of visibilities, including autocorrelations unless
            autos is given separately
        model: DataContainer or RedDataContainer of model visibilities,
            time-aligned to data. Primarily intended to be LST-stacked,
            redundantly-averaged, and filtered visibilities from prior nights
            (see build_data_model_ratio).
        autos: optional DataContainer of autocorrelations (default: data)
        data_flags, model_flags: optional flag DataContainers
        ant_flags: optional dict mapping (ant, antpol) to flag waterfalls
        auto_flags: optional flags for the autocorrelations (see
            calibrate_abs_amp_from_autos)
        ant_to_SNAP_dict: optional dict mapping antennas to SNAP IDs; see
            refine_gains. The M&C lookup is the caller's responsibility.
        freqs: ndarray of frequencies in Hz (default: data.freqs)
        bls: optional list of baselines to calibrate with
        dt: integration time in seconds (default: inferred from autos)
        df: channel width in Hz (default: inferred from autos)
        noise_excess: as in build_data_model_ratio. It scales meta['wgts'] (and so
            any chi^2 built from them) but not the gains.
        refine_tol, refine_maxiter, sync_tol, sync_maxiter, fallback_maxiter,
            max_divergent_chan_frac: see _refine_gains_single_pol_time
        verbose: print statements if True

    Returns:
        gains: dict mapping (ant, antpol) to complex (Ntimes, Nfreqs) gain
            waterfalls, g0 * refined_gains; np.nan where unsolved
        meta: dict of stage products and diagnostics: 'data_model_ratio',
            'wgts', 'dlys', 'offsets', 'abs_amp_gains', 'g0', 'refined_gains',
            and the refinement's 'iter', 'conv_crit', 'divergent_chans' and
            'fallback_chans' dicts keyed by
            (time index, pol) of per-channel (Nfreqs,) arrays
    '''
    if freqs is None:
        freqs = data.freqs
    freqs = np.asarray(freqs)
    if autos is None:
        autos = data

    utils.echo('Building data/model ratio and weights...', verbose=verbose)
    data_model_ratio, wgts = build_data_model_ratio(
        data, model, autos=autos, data_flags=data_flags,
        model_flags=model_flags, ant_flags=ant_flags, bls=bls, dt=dt, df=df,
        noise_excess=noise_excess)

    utils.echo('Solving model-based firstcal delays and offsets...',
               verbose=verbose)
    dlys, offsets = model_based_firstcal(data_model_ratio, wgts, freqs,
                                         verbose=verbose)
    fc_gains = firstcal_gains(dlys, offsets, freqs)

    utils.echo('Calibrating amplitudes from autocorrelations...',
               verbose=verbose)
    abs_amp_gains = calibrate_abs_amp_from_autos(autos, auto_flags=auto_flags)
    g0 = merge_gains([abs_amp_gains, fc_gains])

    utils.echo('Refining gains per channel on cross baselines...',
               verbose=verbose)
    refined_gains, refine_meta = refine_gains(
        data_model_ratio, wgts, g0, ant_to_SNAP_dict=ant_to_SNAP_dict,
        refine_tol=refine_tol,
        refine_maxiter=refine_maxiter, sync_tol=sync_tol,
        sync_maxiter=sync_maxiter, fallback_maxiter=fallback_maxiter,
        max_divergent_chan_frac=max_divergent_chan_frac, verbose=verbose)

    # every antenna with starting gains must come through refinement — a gap
    # would otherwise be silently dropped by the key intersection in
    # merge_gains. Whole antennas should only ever be excluded by omission
    # from bls, so a gap here is an error, not a fallback.
    unrefined = sorted(set(g0) - set(refined_gains))
    if len(unrefined) > 0:
        raise ValueError('No baselines in the refinement solve for '
                         f'{unrefined} (e.g. all their partners are on the '
                         'same SNAP). Exclude these antennas from bls '
                         'instead.')
    gains = merge_gains([g0, refined_gains])
    meta = {'data_model_ratio': data_model_ratio, 'wgts': wgts, 'dlys': dlys,
            'offsets': offsets, 'abs_amp_gains': abs_amp_gains, 'g0': g0,
            'refined_gains': refined_gains, **refine_meta}
    return gains, meta


def expand_sky_gains(data, model, gains, autos=None, data_flags=None, model_flags=None,
                     ant_flags=None, bls=None, ant_to_SNAP_dict=None, dt=None, df=None,
                     noise_excess=1.0, chisq_per_ant=None):
    '''Solve for the gains of antennas excluded from sky calibration ("spectators")
    against the frozen solved gains and the sky model, updating gains in place.

    With the solved gains g_j held fixed, each spectator's per-channel gain is a
    closed-form weighted least-squares over its baselines to solved antennas:
    the data/model ratio obeys Z_aj ~ g_a * conj(g_j), so
    g_a = sum_j(w Z g_j) / sum_j(w |g_j|^2) -- no iteration, no divergence, and by
    construction no effect on any solved antenna. This gives every antenna in every
    file comparable statistics for downstream full-day flagging: broken antennas get
    garbage gains with huge chi^2, which is the point -- they stay flagged upstream,
    and the statistic records how badly they disagree with the sky. Cells where no
    baseline is usable get np.nan gains.

    NOTE: unlike its namesake redcal.expand_omni_gains, this deliberately does NOT
    iterate to solve spectators against other spectators: only baselines to
    originally-solved antennas are used, so spectator solutions never influence
    anything else.

    Arguments:
        data: DataContainer of visibilities, including the autocorrelations for
            noise weights unless autos is given
        model: DataContainer or RedDataContainer of model visibilities,
            time-aligned to data, as in build_data_model_ratio
        gains: dict mapping (ant, antpol) e.g. (0, 'Jee') to (Ntimes, Nfreqs)
            complex gain waterfalls of the SOLVED antennas, e.g. from
            sky_calibrate (after any relative-phase calibration, so spectators
            inherit that convention). UPDATED IN PLACE with spectator solutions.
        autos, data_flags, model_flags, ant_flags, dt, df, noise_excess: as in
            build_data_model_ratio
        bls: optional list of candidate baselines. Default None considers every
            modeled cross-correlation in data. Only baselines with exactly one
            solved antenna are used either way.
        ant_to_SNAP_dict: optional dict mapping antenna numbers to SNAP IDs. If
            given, only inter-SNAP baselines are used (mirroring refine_gains, so
            per-SNAP decoherence lands in spectator gain amplitudes the same way
            as in solved ones) and baselines with unmapped antennas are skipped.
        chisq_per_ant: optional dict of per-antenna chi^2 waterfalls, updated in
            place: each spectator gets the mean over its baselines of
            w |Z - g_a conj(g_j)|^2, whose expectation is ~1 for noise-like
            residuals (given the correlator's noise_excess), attributed only to the spectator (solved antennas'
            entries are never touched).
    '''
    # candidate baselines with exactly one solved antenna, oriented spectator-first
    # (the containers handle the conjugation implied by reversal)
    if bls is None:
        bls = [bl for bl in data if bl[0] != bl[1] and bl in model]
    spec_bls = []
    for bl in bls:
        if ant_to_SNAP_dict is not None:
            if (bl[0] not in ant_to_SNAP_dict or bl[1] not in ant_to_SNAP_dict
                    or ant_to_SNAP_dict[bl[0]] == ant_to_SNAP_dict[bl[1]]):
                continue
        ant_i, ant_j = utils.split_bl(bl)
        if (ant_i in gains) and (ant_j not in gains):
            spec_bls.append(utils.reverse_bl(bl))
        elif (ant_j in gains) and (ant_i not in gains):
            spec_bls.append(bl)
    if len(spec_bls) == 0:
        return

    ratio, wgts = build_data_model_ratio(data, model, autos=autos, data_flags=data_flags,
                                         model_flags=model_flags, ant_flags=ant_flags,
                                         bls=spec_bls, dt=dt, df=df, noise_excess=noise_excess)

    # closed-form per-channel solve, then chi^2 against the same frozen reference
    num, den = {}, {}
    for bl in spec_bls:
        spec_ant, solved_ant = utils.split_bl(bl)
        num[spec_ant] = num.get(spec_ant, 0) + wgts[bl] * np.nan_to_num(ratio[bl]) * gains[solved_ant]
        den[spec_ant] = den.get(spec_ant, 0) + wgts[bl] * np.abs(gains[solved_ant])**2
    with np.errstate(all='ignore'):
        for ant in num:
            gains[ant] = np.where(den[ant] > 0, num[ant] / np.where(den[ant] > 0, den[ant], 1), np.nan)

    if chisq_per_ant is not None:
        chisq_num, nobs = {}, {}
        for bl in spec_bls:
            spec_ant, solved_ant = utils.split_bl(bl)
            with np.errstate(all='ignore'):
                z2 = wgts[bl] * np.abs(ratio[bl] - gains[spec_ant] * np.conj(gains[solved_ant]))**2
            usable = (wgts[bl] > 0) & np.isfinite(z2)
            chisq_num[spec_ant] = chisq_num.get(spec_ant, 0) + np.where(usable, z2, 0)
            nobs[spec_ant] = nobs.get(spec_ant, 0) + usable
        with np.errstate(all='ignore'):
            for ant in chisq_num:
                chisq_per_ant[ant] = np.where(nobs[ant] > 0,
                                              chisq_num[ant] / np.where(nobs[ant] > 0, nobs[ant], 1),
                                              np.nan)
