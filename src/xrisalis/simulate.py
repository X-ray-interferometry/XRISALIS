"""Simulation stages.

Section 1 (fringe physics): Fresnel diffraction + fringe sampling.
Section 2 (generate): source + ARF + exposure -> Photon List (Poisson photons).
Section 3 (redistribute): Photon List + RMF + optics -> Event List."""

from __future__ import annotations

import warnings

import numpy as np
import scipy.special as sps
import scipy.stats as sampler

from .config import KEV, C, H
from .coords import nominal_pointing
from .io import EventList, PhotonList
from .pointing import attitude_at
from .units import is_skycoord, to_radec_deg, to_seconds

# ==========================================================================
# Fringe and diffraction sampling
# ==========================================================================


def fresnel_diffraction(wavelength, baseline, y_pos=None, samples=1):
    """Fresnel diffraction intensity for a slit of a given baseline.

    Parameters
    ----------
    wavelength : array_like
        Photon wavelength(s) [m].
    baseline : Baseline
        Baseline providing slit width ``W`` and combining length ``L``.
    y_pos : array_like, optional
        Detector positions [m] to evaluate at. If None, sample the slit.
    samples : int
        Number of samples if ``y_pos`` is None.

    Returns
    -------
    intensity, u : ndarray, ndarray
    """
    u_0 = baseline.W * np.sqrt(2 / (wavelength * baseline.L))

    def u_1(u):
        return u - u_0 / 2

    def u_2(u):
        return u + u_0 / 2

    if y_pos is None:
        y_pos = np.linspace(-baseline.W / 2, baseline.W / 2, int(samples))
    u = y_pos * np.sqrt(2 / (wavelength * baseline.L))

    s1, c1 = sps.fresnel(u_1(u))
    s2, c2 = sps.fresnel(u_2(u))
    amp = (c2 - c1) + 1j * (s2 - s1)
    intensity = np.abs(amp * np.conjugate(amp))
    return intensity, u


def sample_detector_positions(
    baseline,
    energies_j,
    thetas,
    rng=None,
    pure_diffraction=False,
    pure_fringes=False,
    max_iter=5000,
    on_unplaceable="drop",
    return_slat=False,
):
    """Accept-reject sample detector y-positions [m] for photons in one baseline.

    The reference sampler, and the one with the diagnostic switches below;
    :meth:`SlattedMirrorBaseline.sample_dety` uses the faster, equivalent
    :func:`sample_detector_positions_icdf`.

    Parameters
    ----------
    baseline : Baseline
    energies_j : ndarray
        Photon energies [J].
    thetas : ndarray
        Off-axis angle [rad] per photon (same length as energies).
    rng : np.random.Generator, optional
    pure_diffraction, pure_fringes : bool
        Diagnostic switches: sample only the single-slit diffraction envelope,
        or only the two-beam fringes.
    max_iter : int
        Cap on accept-reject iterations. Photons still unplaced after this many
        rounds have a fringe packet that cannot land on the detector (source
        beyond the field of view); rather than loop forever they are handled per
        ``on_unplaceable``. Normal (in-FoV) photons place in far fewer rounds.
    on_unplaceable : {'drop', 'raise'}
        'drop' (default) marks unplaceable photons with ``NaN`` (the caller
        vignettes them — see :func:`redistribute`); 'raise' raises RuntimeError.

    return_slat : bool
        If True, also return the per-photon slat index (which comb patch each
        photon landed on; -1 for unplaced photons).

    Returns
    -------
    y_pos : ndarray
        Detector positions [m], one per input photon; ``NaN`` for any photon
        that could not be placed (only when ``on_unplaceable='drop'``).
    slat_id : ndarray of int, optional
        Only if ``return_slat=True`` — the slat/comb-patch index per photon
        (0..num_pairs-1; -1 if unplaced).

    Notes
    -----
    Slatted-mirror comb: the ``num_pairs`` slats (width ``W``, aperture pitch
    ``slat_pitch``) tile the detector into a comb of single-slit envelopes at
    pitch ``slat_pitch``, each filled by the *global* two-beam fringe (period
    ``lambda/beam_angle``, shifted by the source term ``D*sin(theta)``). Keeping
    the fringe global preserves the interferometric phase that reconstruction
    reads. ``slat_pitch = W`` gives a contiguous comb;
    ``slat_pitch > W`` opens dark gaps between patches.
    """
    rng = np.random.default_rng() if rng is None else rng
    thetas = np.asarray(thetas, dtype=float)
    energies_j = np.ravel(np.asarray(energies_j, dtype=float))
    n = len(thetas)
    y_pos = np.zeros(n)
    slat_ids = np.full(n, -1, dtype=np.int32)
    indices = np.arange(n)
    wavelengths = H * C / energies_j
    N = baseline.num_pairs
    W = baseline.W
    p_det = baseline.slat_pitch  # detector comb pitch (mag 1)

    # accept-reject until every photon has a position. Photons whose fringe
    # packet falls outside the detector (source beyond the field of view) can
    # never be accepted and would loop forever, so the loop is bounded by
    # ``max_iter`` and leftovers are dropped (NaN) or raised — see the guard
    # after the loop. In-FoV photons place in far fewer than ``max_iter`` rounds.
    it = 0
    warned_off_fov = False  # the off-FoV notice is raised once per call
    while len(indices) > 0 and it < max_iter:
        it += 1
        m = len(indices)

        # illuminated strip = the full comb span (num_pairs * slat_pitch),
        # shifted by the geometric beam displacement with off-axis angle.
        half_span = N * p_det / 2.0
        width_box = np.array(
            [(-half_span) - baseline.L * thetas, (half_span) - baseline.L * thetas]
        )

        # box height: just above the Fresnel maximum (empirical 2.7x factor)
        height_top = (
            2.7
            * fresnel_diffraction(wavelengths[0], baseline, y_pos=np.array([0.0]))[0][0]
        )

        fringe_spacing = wavelengths / baseline.beam_angle
        # fringes across the comb, plus a margin of two so the fringe centred
        # just beyond either edge is still proposed (width_box already spans
        # all num_pairs slats)
        num_fringes = np.ceil((width_box[1] - width_box[0]) / fringe_spacing) + 2

        off_set_fringes = -(baseline.D * np.sin(thetas)) / (
            2 * np.sin(baseline.beam_angle / 2)
        )

        left_fringe = off_set_fringes - (
            np.ceil(
                (off_set_fringes - baseline.L * thetas + half_span) / fringe_spacing
            )
            * fringe_spacing
        )

        rand_cos = (
            0.5
            * fringe_spacing
            * sampler.cosine.rvs(
                loc=2 * np.pi * left_fringe / fringe_spacing, size=m, random_state=rng
            )
            / np.pi
        )

        if pure_diffraction:
            rand_pos = rng.uniform(width_box[0], width_box[1], size=m)
        else:
            rand_pos = rand_cos + (
                rng.integers(low=0, high=num_fringes + 1, size=m) * fringe_spacing
            )

        if not warned_off_fov and np.logical_or(
            (off_set_fringes < width_box[0]).any(),
            (off_set_fringes > width_box[1]).any(),
        ):
            # Once per call: this is an accept-reject loop, so an unconditional
            # warning here fires on every iteration and buries the output of a
            # long run (thousands of identical lines) instead of informing it.
            warned_off_fov = True
            warnings.warn("There are fringe centers outside the FoV!")

        valid = np.logical_and(rand_pos >= width_box[0], rand_pos <= width_box[1])

        # SLAT COMB: assign each position to its nearest slat patch (centers at
        # (k-(N-1)/2)*p_det, k=0..N-1) and reject positions in the inter-slat
        # gaps (|local| > W/2). local is the within-slat coordinate.
        y_rel = rand_pos + baseline.L * thetas
        kf = y_rel / p_det + (N - 1) / 2.0
        k = np.clip(np.round(kf).astype(int), 0, N - 1)
        local = y_rel - (k - (N - 1) / 2.0) * p_det
        in_slat = np.abs(local) <= (W / 2.0)

        diffraction_value, _ = fresnel_diffraction(wavelengths, baseline, y_pos=local)
        diffraction_value = np.where(in_slat, diffraction_value, 0.0)  # gaps -> reject
        rand_value = rng.uniform(0, height_top, size=m)
        if pure_fringes:
            accept = in_slat
        else:
            accept = rand_value <= diffraction_value

        keep = accept & valid
        y_pos[indices[keep]] = rand_pos[keep]
        slat_ids[indices[keep]] = k[keep]

        thetas = thetas[~keep]
        wavelengths = wavelengths[~keep]
        indices = indices[~keep]

    if len(indices) > 0:  # unplaceable: beyond the field of view
        if on_unplaceable == "raise":
            raise RuntimeError(
                f"sample_detector_positions: {len(indices)} photon(s) could not "
                f"be placed after {max_iter} iterations — fringe packet outside "
                f"the field of view (|theta| too large for this baseline)."
            )
        y_pos[indices] = np.nan  # caller vignettes NaNs
        slat_ids[indices] = -1

    return (y_pos, slat_ids) if return_slat else y_pos


# Envelope quantile tables for sample_detector_positions_icdf: one per slit
# (W, L), rows on a fixed grid in ln(wavelength), filled on first use.
_ENVELOPE_DLN = 2.5e-4  # row step in ln(wavelength)
_ENVELOPE_NL = 4097  # points across the slit for each row's CDF
_ENVELOPE_NQ = 4097  # quantiles per row
_ENVELOPE_TABLES = {}


def _envelope_quantiles(baseline, rows):
    """Quantile table of the slit's Fresnel envelope for wavelength ``rows``.

    Returns ``(rows_held, quant)``: the sorted row indices held for this slit
    and their quantiles ``(len(rows_held), _ENVELOPE_NQ)`` of the local
    (within-slat) position [m]. Missing rows are computed and kept.
    """
    entry = _ENVELOPE_TABLES.setdefault(
        (baseline.W, baseline.L),
        [np.empty(0, np.int64), np.empty((0, _ENVELOPE_NQ))],
    )
    missing = np.setdiff1d(np.unique(rows), entry[0])
    if missing.size:
        local = np.linspace(-baseline.W / 2, baseline.W / 2, _ENVELOPE_NL)
        u = np.linspace(0.0, 1.0, _ENVELOPE_NQ)
        new = np.empty((missing.size, _ENVELOPE_NQ))
        for i, r in enumerate(missing):
            lam = np.exp((r + 0.5) * _ENVELOPE_DLN)
            env = fresnel_diffraction(lam, baseline, y_pos=local)[0]
            cdf = np.concatenate([[0.0], np.cumsum(0.5 * (env[1:] + env[:-1]))])
            new[i] = np.interp(u, cdf / cdf[-1], local)
        held = np.concatenate([entry[0], missing])
        order = np.argsort(held)
        entry[0] = held[order]
        entry[1] = np.vstack([entry[1], new])[order]
    return entry[0], entry[1]


def sample_detector_positions_icdf(
    baseline, energies_j, thetas, rng=None, return_slat=False, max_iter=200
):
    """Detector y-positions [m] for photons in one slatted-mirror baseline.

    Samples the same density as :func:`sample_detector_positions`,

        p(y) ~ E(local(y); lambda) * [1 + cos(2 pi (y - y_0) / dy)]

    on the slats (0 in the gaps), with ``E`` the slit's Fresnel envelope,
    ``dy = lambda / beam_angle`` and ``y_0`` the white-light fringe
    (:meth:`Baseline.fringe_offset`). Every slat has the same envelope, so:
    pick a slat uniformly, draw the local position from the envelope's
    quantile table for the photon's wavelength, and keep the photon with
    probability ``[1 + cos(...)] / 2``. Half the proposals are kept whatever
    the envelope, and no Fresnel integral is evaluated per photon.

    The tables are built per slit on first use (a fixed grid in
    ln(wavelength), step ``_ENVELOPE_DLN``) and reused across calls. Photons
    beyond the field of view should be removed first, as
    :func:`redistribute` does; any still unplaced after ``max_iter`` rounds
    (each keeps half on average) get ``NaN`` and slat ``-1``.

    Returns ``y_pos`` [m], or ``(y_pos, slat_id)`` if ``return_slat``.
    """
    rng = np.random.default_rng() if rng is None else rng
    thetas = np.asarray(thetas, dtype=float)
    lam = H * C / np.ravel(np.asarray(energies_j, dtype=float))
    n = lam.size
    y_pos = np.full(n, np.nan)
    slat_ids = np.full(n, -1, dtype=np.int32)
    if n == 0:
        return (y_pos, slat_ids) if return_slat else y_pos
    N, p_det = baseline.num_pairs, baseline.slat_pitch
    rows = np.floor(np.log(lam) / _ENVELOPE_DLN).astype(np.int64)
    held, quant = _envelope_quantiles(baseline, rows)
    base_row = np.searchsorted(held, rows) * _ENVELOPE_NQ
    quant = quant.ravel()
    spacing = baseline.fringe_spacing(lam)
    y0 = baseline.fringe_offset(thetas)
    todo = np.arange(n)
    for _ in range(max_iter):
        if todo.size == 0:
            break
        m = todo.size
        k = rng.integers(0, N, size=m)
        x = rng.uniform(0.0, 1.0, size=m) * (_ENVELOPE_NQ - 1)
        i = np.minimum(x.astype(np.int64), _ENVELOPE_NQ - 2)
        j = base_row[todo] + i
        local = quant[j] + (x - i) * (quant[j + 1] - quant[j])
        y = (k - (N - 1) / 2.0) * p_det + local - baseline.L * thetas[todo]
        keep = rng.uniform(0.0, 2.0, size=m) <= 1.0 + np.cos(
            2 * np.pi * (y - y0[todo]) / spacing[todo]
        )
        y_pos[todo[keep]] = y[keep]
        slat_ids[todo[keep]] = k[keep]
        todo = todo[~keep]
    return (y_pos, slat_ids) if return_slat else y_pos


def arbitrary_fringe_intensity(y, baseline, wavelength, theta):
    """Interferogram of the ``'arbitrary'`` combiner (unnormalized).

    ``I(y) = 1 + V cos(2 pi (y - y0) / dy)`` inside the overlap window
    ``|y + L theta| <= overlap_width/2`` and 0 outside, with fringe period
    ``dy = lambda / beam_angle`` and fringe-maximum offset
    ``y0 = -D sin(theta) / (2 sin(beam_angle/2))`` (~ ``-D theta/beam_angle``,
    the same phase convention as the slatted sampler, so reconstruction is
    unchanged). No diffraction envelope.
    """
    y = np.asarray(y, float)
    lam = np.asarray(wavelength, float)
    theta = np.asarray(theta, float)
    period = baseline.fringe_spacing(lam)
    y0 = baseline.fringe_offset(theta)
    inside = np.abs(y + baseline.L * theta) <= baseline.overlap_width / 2.0
    val = 1.0 + baseline.visibility * np.cos(2 * np.pi * (y - y0) / period)
    return np.where(inside, val, 0.0)


def sample_arbitrary_positions(
    baseline, energies_j, thetas, rng=None, max_iter=10000, return_slat=False
):
    """Detector DETY positions [m] for an ``'arbitrary'`` beam combiner.

    Idealized two-beam combiner: fringes of period ``lambda/beam_angle`` and
    contrast ``baseline.visibility``, NO diffraction. The interferogram is cut
    off at the edges of the overlap window (width ``baseline.overlap_width``,
    centered at ``-L theta`` -- the geometric beam walk), and **every** photon is
    placed inside it: there is no vignetting and no photon is wasted. See
    :func:`arbitrary_fringe_intensity` for the pattern.

    Sampling is accept-reject from a uniform proposal over the window with
    acceptance ``(1 + V cos)/(1 + V)`` (>= 1/2 on average for a window spanning
    many fringes), so it always terminates for realistic geometries.

    Returns ``y_pos`` (and ``slat_id``, all 0 -- a single overlap patch -- if
    ``return_slat``).
    """
    rng = np.random.default_rng() if rng is None else rng
    thetas = np.ravel(np.asarray(thetas, dtype=float))
    energies_j = np.ravel(np.asarray(energies_j, dtype=float))
    n = thetas.size
    if energies_j.size != n:
        raise ValueError("energies_j and thetas must have the same length")
    lam_all = H * C / energies_j
    half = baseline.overlap_width / 2.0
    V = baseline.visibility
    y_pos = np.empty(n)
    todo = np.arange(n)
    it = 0
    while todo.size and it < max_iter:
        it += 1
        th, lam = thetas[todo], lam_all[todo]
        y = -baseline.L * th + rng.uniform(-half, half, todo.size)
        p = arbitrary_fringe_intensity(y, baseline, lam, th) / (1.0 + V)
        keep = rng.uniform(0.0, 1.0, todo.size) <= p
        y_pos[todo[keep]] = y[keep]
        todo = todo[~keep]
    if todo.size:
        raise RuntimeError(
            f"sample_arbitrary_positions: {todo.size} photon(s) not placed after "
            f"{max_iter} rounds -- overlap window ({baseline.overlap_width:g} m) "
            f"is much narrower than a fringe and sits on a dark fringe.")
    slat_ids = np.zeros(n, dtype=np.int32)
    return (y_pos, slat_ids) if return_slat else y_pos


def off_axis_angles_2d(pointing, toa, loc):
    """Off-axis angle components ``(theta_par, theta_perp)`` [rad] per photon.

    Decomposes the sky offset (source relative to the boresight) into the
    baseline/roll frame: ``theta_par`` along the fringe (DETY, interferometric)
    axis and ``theta_perp`` along the cross (DETZ) axis. ``loc`` is the (N,2)
    sky offset [rad]. ``pointing`` is either an attitude stream indexed by
    ``toa`` (integer row per photon), or, with ``toa=None``, the per-photon
    attitude ``(N, 3)`` itself (see :func:`xrisalis.pointing.attitude_at`).
    """
    att = pointing if toa is None else pointing[toa]
    pos_rel = att[:, :2] - loc
    r = np.sqrt(pos_rel[:, 0] ** 2 + pos_rel[:, 1] ** 2)
    ang = att[:, 2] - np.arctan2(pos_rel[:, 0], pos_rel[:, 1])
    return np.cos(ang) * r, np.sin(ang) * r


def off_axis_angles(pointing, toa, loc):
    """Off-axis angle theta [rad] along the fringe axis (see off_axis_angles_2d)."""
    return off_axis_angles_2d(pointing, toa, loc)[0]


# ---------------------------------------------------------- z (DETZ) sampling --
def _fresnel_slit_intensity(y, aperture, wavelength, dist):
    """1-D Fresnel diffraction intensity of a slit of full width ``aperture``.

    ``y`` is the detector position [m] relative to the slit center, ``dist`` the
    propagation distance [m]. Returns the (unnormalized) intensity.
    """
    s = np.sqrt(2.0 / (wavelength * dist))
    u1 = (y - aperture / 2.0) * s
    u2 = (y + aperture / 2.0) * s
    s1, c1 = sps.fresnel(u1)
    s2, c2 = sps.fresnel(u2)
    return (c2 - c1) ** 2 + (s2 - s1) ** 2


def _fresnel_slit_sample(aperture, wavelengths, dist, rng):
    """Accept-reject sample of the single-slit Fresnel pattern (rare z regime)."""
    wavelengths = np.ravel(np.asarray(wavelengths, float))
    n = wavelengths.size
    span = aperture * 1.6
    ygrid = np.linspace(-span / 2, span / 2, 512)[:, None]
    hmax = (
        _fresnel_slit_intensity(ygrid, aperture, wavelengths[None, :], dist).max()
        * 1.05
    )
    out = np.zeros(n)
    todo = np.arange(n)
    while todo.size:
        m = todo.size
        y = rng.uniform(-span / 2, span / 2, m)
        val = _fresnel_slit_intensity(y, aperture, wavelengths[todo], dist)
        acc = rng.uniform(0, hmax, m) <= val
        out[todo[acc]] = y[acc]
        todo = todo[~acc]
    return out


def sample_detz_positions(
    baseline, energies_j, theta_perp, rng=None, distance=None, geometric_nf=10.0
):
    """Detector cross-axis positions ``DETZ`` [m] for one baseline.

    The z axis carries NO interference (the two beams are separated along the
    baseline/DETY direction), so DETZ is the single-aperture illumination of the
    mirror's z-extent ``Wz`` at the detector plane, shifted by the source's
    perpendicular off-axis angle (the z direction is unfocused — flat mirrors —
    so the shift is ``-theta_perp * Z``).

    For cm-scale mirrors at the ~10 m detector plane the Fresnel number
    ``N_F = (Wz/2)^2/(lambda Z)`` is >> 1, so this is a **geometric shadow**: a
    top-hat of width ``Wz`` (wavelength-independent). Only if ``N_F`` drops below
    ``geometric_nf`` (much longer propagation / smaller mirror) does it fall back
    to sampling the wavelength-dependent Fresnel pattern.
    """
    rng = np.random.default_rng() if rng is None else rng
    e = np.ravel(np.asarray(energies_j, float))
    tperp = np.broadcast_to(np.asarray(theta_perp, float), e.shape)
    Z = baseline.L if distance is None else float(distance)
    Wz = baseline.Wz
    lam = H * C / e
    NF = (Wz / 2.0) ** 2 / (lam * Z)
    center = -tperp * Z  # geometric lateral beam shift [m]
    detz = np.empty(e.size)
    geo = NF >= geometric_nf
    if geo.any():  # geometric shadow: uniform top-hat
        ng = int(geo.sum())
        detz[geo] = center[geo] + rng.uniform(-Wz / 2.0, Wz / 2.0, ng)
    if (~geo).any():  # Fresnel regime (unusual here)
        idx = np.where(~geo)[0]
        detz[idx] = center[idx] + _fresnel_slit_sample(Wz, lam[idx], Z, rng)
    return detz


def simulate_detz(baseline_id, energy_j, theta_perp, baselines, rng=None):
    """Detector cross-axis positions ``DETZ`` [m], per photon, per baseline."""
    rng = np.random.default_rng() if rng is None else rng
    detz = np.zeros(baseline_id.size)
    for k in np.unique(baseline_id):
        sel = baseline_id == k
        detz[sel] = sample_detz_positions(
            baselines[int(k)], energy_j[sel], theta_perp[sel], rng=rng
        )
    return detz


# ==========================================================================
# Photon generation
# ==========================================================================


def _draw_arrival_times(n, exposure, rng, lightcurve=None):
    """Arrival times for a homogeneous (or lightcurve-modulated) Poisson process.

    For a constant rate the arrival times of a fixed number of Poisson events
    are uniform on [0, exposure]; that is the steady-state default. If
    ``lightcurve`` (a callable rate(t) >= 0 on [0, exposure]) is given, times are
    inverse-CDF sampled from its normalized cumulative, enabling source
    variability without changing the count model.
    """
    if lightcurve is None:
        return rng.uniform(0.0, exposure, n)
    t = np.linspace(0.0, exposure, 4096)
    rate = np.clip(np.asarray(lightcurve(t), float), 0, None)
    cdf = np.cumsum(rate)
    if cdf[-1] <= 0:
        return rng.uniform(0.0, exposure, n)
    cdf = cdf / cdf[-1]
    return np.interp(rng.uniform(0, 1, n), cdf, t)


def sample_photons(
    energ_lo,
    energ_hi,
    per_baseline_resp,
    spectra,
    coords,
    exposure,
    rng=None,
    lightcurve=None,
    detect_prob=None,
):
    """Pure-NumPy photon sampler.

    Parameters
    ----------
    energ_lo, energ_hi : (nE,) ndarray
        ARF energy bin edges [keV].
    per_baseline_resp : list[(D_m, resp_cm2)]
        Effective area [cm^2] on the ARF grid, per baseline.
    spectra : list[(energy_kev, fluxdensity)]
        One source spectrum per source (flux density [photon/s/cm^2/keV]).
    coords : (ra_deg, dec_deg)
        Arrays of source sky positions [deg].
    exposure : float
        Exposure time [s].
    rng : np.random.Generator
    lightcurve : callable, optional
        rate(t) for source variability; None = steady state.
    detect_prob : callable, optional
        Probability ``p(E)`` that a photon is detected in a band; photons are
        drawn on the area times it (see :func:`band_arf`).

    Returns
    -------
    dict with keys time, energy_kev, ra_deg, dec_deg, src_id, baseline_id.
    """
    rng = np.random.default_rng() if rng is None else rng
    ra_all, dec_all = np.asarray(coords[0], float), np.asarray(coords[1], float)
    emid_arf = 0.5 * (energ_lo + energ_hi)

    times, energies, ras, decs, sids, bids = [], [], [], [], [], []
    for i, (_, resp) in enumerate(per_baseline_resp):
        for j, (src_e, src_f) in enumerate(spectra):
            src_e = np.asarray(src_e, float)
            # ARF effective area interpolated onto the source energy grid
            resp_interp = np.interp(src_e, emid_arf, resp, left=0.0, right=0.0)
            if detect_prob is not None:
                resp_interp = resp_interp * detect_prob(src_e)
            # integrate over each bin of the SOURCE's own energy grid (not the
            # ARF grid, which need not match the spectrum's sampling)
            binw = np.gradient(src_e) if src_e.size > 1 else np.array([1.0])
            counts_per_bin_per_s = src_f * resp_interp * binw
            expected = counts_per_bin_per_s * exposure
            counts = rng.poisson(np.clip(expected, 0, None))
            if counts.sum() == 0:
                continue
            e = np.repeat(src_e, counts)
            n = e.size
            times.append(_draw_arrival_times(n, exposure, rng, lightcurve))
            energies.append(e)
            ras.append(np.full(n, ra_all[j]))
            decs.append(np.full(n, dec_all[j]))
            sids.append(np.full(n, j, dtype=np.int32))
            bids.append(np.full(n, i, dtype=np.int16))

    if not energies:
        empty = np.array([])
        return {
            "time": empty,
            "energy_kev": empty,
            "ra_deg": empty,
            "dec_deg": empty,
            "src_id": empty.astype(np.int32),
            "baseline_id": empty.astype(np.int16),
        }

    return {
        "time": np.concatenate(times),
        "energy_kev": np.concatenate(energies),
        "ra_deg": np.concatenate(ras),
        "dec_deg": np.concatenate(decs),
        "src_id": np.concatenate(sids),
        "baseline_id": np.concatenate(bids),
    }


def sample_photons_components(arf, components, exposure, rng=None):
    """Generalized photon sampler over source **components** (any morphology).

    Each ``component`` is duck-typed with ``energy_kev``, ``fluxdensity``,
    ``morphology.sample(n, rng) -> (ra_deg, dec_deg)``, ``lightcurve`` and
    ``src_id`` (see :mod:`xrisalis.sources`). This is what lets point, image and
    cube inputs share one generate path. Returns the same dict as
    :func:`sample_photons`.
    """
    rng = np.random.default_rng() if rng is None else rng
    emid = 0.5 * (arf.energ_lo + arf.energ_hi)
    times, energies, ras, decs, sids, bids = [], [], [], [], [], []
    for i, (_, resp) in enumerate(arf.per_baseline):
        for comp in components:
            E = np.asarray(comp.energy_kev, float)
            F = np.asarray(comp.fluxdensity, float)
            binw = np.gradient(E) if E.size > 1 else np.array([1.0])
            resp_i = np.interp(E, emid, resp, left=0.0, right=0.0)
            if arf.detect_prob is not None:
                resp_i = resp_i * arf.detect_prob_at(E)
            expected = F * resp_i * binw * exposure
            counts = rng.poisson(np.clip(expected, 0, None))
            if counts.sum() == 0:
                continue
            e = np.repeat(E, counts)
            n = e.size
            ra, dec = comp.morphology.sample(n, rng)
            times.append(_draw_arrival_times(n, exposure, rng, comp.lightcurve))
            energies.append(e)
            ras.append(np.asarray(ra, float))
            decs.append(np.asarray(dec, float))
            sids.append(np.full(n, comp.src_id, dtype=np.int32))
            bids.append(np.full(n, i, dtype=np.int16))
    if not energies:
        z = np.array([])
        return {
            "time": z,
            "energy_kev": z,
            "ra_deg": z,
            "dec_deg": z,
            "src_id": z.astype(np.int32),
            "baseline_id": z.astype(np.int16),
        }
    return {
        "time": np.concatenate(times),
        "energy_kev": np.concatenate(energies),
        "ra_deg": np.concatenate(ras),
        "dec_deg": np.concatenate(decs),
        "src_id": np.concatenate(sids),
        "baseline_id": np.concatenate(bids),
    }


def _needs_own_sampler(source):
    """True for sources (or combinations) that sample their own photons."""
    if hasattr(source, "sample_arf"):
        return True
    return any(hasattr(s, "sample_arf") for s in getattr(source, "sources", []))


def _concat_samples(parts):
    keys = ("time", "energy_kev", "ra_deg", "dec_deg", "src_id", "baseline_id")
    parts = [p for p in parts if p["time"].size]
    if not parts:
        z = np.array([])
        return {"time": z, "energy_kev": z, "ra_deg": z, "dec_deg": z,
                "src_id": z.astype(np.int32), "baseline_id": z.astype(np.int16)}
    return {k: np.concatenate([p[k] for p in parts]) for k in keys}


def _sample_mixed(source, arf, exposure, rng):
    """Sample a self-sampling source, or a combination of those with ordinary
    component sources (src_id = index of the sub-source, as in CompositeSource)."""
    if hasattr(source, "sample_arf"):
        return source.sample_arf(arf, exposure, rng=rng)
    parts = []
    for k, sub in enumerate(source.sources):
        if hasattr(sub, "sample_arf"):
            d = sub.sample_arf(arf, exposure, rng=rng)
        else:
            d = sample_photons_components(arf, sub.components(), exposure, rng=rng)
        d["src_id"] = np.full(d["time"].size, k, dtype=np.int32)
        parts.append(d)
    return _concat_samples(parts)


def generate_photons(source, arf, exposure, rng=None, lightcurve=None,
                     pointing=None, seed=None):
    """High-level generate stage: -> :class:`~xrisalis.io.PhotonList`.

    ``source`` may be any :class:`xrisalis.sources.SourceModel` (point, image,
    cube, or a combination via ``a + b``) — routed through
    :func:`sample_photons_components` — an :class:`~xrisalis.sources.XrimodelSource`
    (or a combination containing one), which samples its own photons, or a
    SimputSource / object exposing ``ra_deg``, ``dec_deg``, ``spectra`` (the
    point-catalog fast path).

    ``pointing`` is the nominal pointing ``(ra, dec)`` (degrees, Quantities or a
    SkyCoord): the tangent point of all off-axis maths, which the boresight
    ``(pitch, yaw)`` of the attitude stream is measured from (see
    :mod:`xrisalis.coords`). Default: the source's own position (an xrimodel
    model's reference, else the centre of its positions).
    """
    exposure = to_seconds(exposure)                  # accept a time Quantity
    if pointing is None:
        print("No pointing provided, using nominal pointing of the source.")
        ra_pnt, dec_pnt = nominal_pointing(source)
    elif is_skycoord(pointing):
        print("Using SkyCoord pointing:", pointing)
        ra_pnt, dec_pnt = to_radec_deg(pointing)
    else:
        print("Using provided pointing:", pointing)
        ra_pnt, dec_pnt = to_radec_deg(pointing[0], pointing[1])
    if rng is None:
        rng = np.random.default_rng(seed)
    if _needs_own_sampler(source):                    # xrimodel (or a mix with it)
        d = _sample_mixed(source, arf, exposure, rng)
    elif hasattr(source, "components"):               # a SourceModel
        d = sample_photons_components(arf, source.components(), exposure, rng=rng)
    else:  # SimputSource / points
        d = sample_photons(
            arf.energ_lo,
            arf.energ_hi,
            arf.per_baseline,
            source.spectra,
            (source.ra_deg, source.dec_deg),
            exposure,
            rng=rng,
            lightcurve=lightcurve,
            detect_prob=None if arf.detect_prob is None else arf.detect_prob_at,
        )
    return PhotonList(
        time=d["time"], 
        energy_kev=d["energy_kev"],
        ra_deg=d["ra_deg"], 
        dec_deg=d["dec_deg"],
        src_id=d["src_id"], 
        baseline_id=d["baseline_id"],
        exposure=exposure, ra_pnt=float(ra_pnt), 
        dec_pnt=float(dec_pnt),
        meta={"seed": seed},
    )


# ==========================================================================
# Detector stage
# ==========================================================================


def _rmf_cdf(rmf):
    """Per-row channel CDF ``(nE, nChan)`` that :func:`redistribute_rmf` inverts."""
    row_sums = rmf.matrix.sum(axis=1, keepdims=True)
    safe = np.where(row_sums > 0, row_sums, 1.0)
    return np.cumsum(np.clip(rmf.matrix, 0, None), axis=1) / safe


def channel_probability(rmf):
    """
    Probability of each detector channel for a photon in each RMF energy row,
    exactly as :func:`redistribute_rmf` draws channels.

    Parameters:
    ===========
    rmf: RMF
        Response whose rows are the true-energy bins and columns the channels.

    Returns:
    ========
    prob: (nE, nChan) ndarray
        ``prob[r, c]``: chance that a photon in energy row ``r`` is given channel
        ``c``. Each row sums to one.
    """
    cdf = _rmf_cdf(rmf)
    n_e, n_col = cdf.shape
    n_chan = rmf.channel.size
    # channel c is drawn for u in (cdf[c-1], cdf[c]]; u >= every cdf entry gives
    # the last column, and columns beyond the channel list fold onto the last
    edges = np.concatenate(
        [np.zeros((n_e, 1)), np.minimum(cdf[:, :-1], 1.0), np.ones((n_e, 1))], axis=1
    )
    prob = np.diff(edges, axis=1)
    if n_col > n_chan:
        prob[:, n_chan - 1] += prob[:, n_chan:].sum(axis=1)
        prob = prob[:, :n_chan]
    return prob


def band_channels(rmf, band_kev, margin_kev=1e-6):
    """
    Channels whose energy lies in a detected-energy band, widened by a margin so
    that they include every channel any band rule keeps (open, half-open or
    closed, after rounding).

    Parameters:
    ===========
    rmf: RMF
        Response giving the channel energies.

    band_kev: (float, float)
        Detected-energy band [keV].

    margin_kev: float
        Widening on each side [keV]; far below the channel width.

    Returns:
    ========
    mask: (nChan,) bool ndarray
        True for the channels kept.
    """
    lo, hi = float(band_kev[0]), float(band_kev[1])
    ce = rmf.channel_energy
    return (ce >= lo - margin_kev) & (ce <= hi + margin_kev)


def detection_probability(rmf, channels):
    """
    Chance that a photon in each RMF energy row is detected in a set of channels.

    Parameters:
    ===========
    rmf: RMF
        Detector response.

    channels: (nChan,) bool ndarray or (float, float)
        Channels counted as detected, or a band [keV] given to
        :func:`band_channels`.

    Returns:
    ========
    p: (nE,) ndarray
        Detection probability per energy row.
    """
    channels = np.asarray(channels)
    if channels.dtype != bool:
        channels = band_channels(rmf, channels)
    return channel_probability(rmf)[:, channels].sum(axis=1)


def band_arf(arf, rmf, band_kev):
    """
    The ARF with the chance of detection in a band attached (``detect_prob``, per
    energy bin): generating photons with it draws only the photons the detector
    puts in the band, an exact Poisson thinning of the photons the full ARF
    collects. Each sampler multiplies the area it uses at a photon's energy by
    the probability of that energy's RMF row.

    Pass the same band to :func:`redistribute` (``band_kev``), which then gives
    each photon a channel drawn from the RMF row restricted to the band. The
    channels kept are :func:`band_channels`, slightly wider than the band, so
    filter on detected energy afterwards as before.

    Parameters:
    ===========
    arf: ARF
        Full ancillary response, on the same energy bins as ``rmf``.

    rmf: RMF
        Detector response.

    band_kev: (float, float)
        Detected-energy band [keV].

    Returns:
    ========
    arf_band: ARF
        The same areas, with ``detect_prob`` set.
    """
    from .io import ARF

    if arf.energ_lo.shape != rmf.energ_lo.shape or not (
        np.allclose(arf.energ_lo, rmf.energ_lo, rtol=1e-9, atol=0)
        and np.allclose(arf.energ_hi, rmf.energ_hi, rtol=1e-9, atol=0)
    ):
        raise ValueError("band_arf needs the ARF and RMF on the same energy bins")
    if arf.detect_prob is not None:
        raise ValueError("the ARF is already restricted to a band")
    return ARF(
        energ_lo=arf.energ_lo,
        energ_hi=arf.energ_hi,
        total=arf.total,
        per_baseline=arf.per_baseline,
        detect_prob=detection_probability(rmf, band_kev),
    )


def redistribute_rmf(true_energy_kev, rmf, rng=None, chunk=50_000, band_kev=None):
    """Vectorized RMF redistribution.

    Parameters
    ----------
    true_energy_kev : (N,) ndarray
    rmf : RMF
        Provides ``energ_lo/energ_hi`` (energy bins), ``matrix`` (nE x nChan,
        full-width rows starting at channel 0) and channel energy bounds.
    rng : np.random.Generator
    chunk : int
        Unused; kept for compatibility (the lookup needs no chunking).
    band_kev : (float, float), optional
        Draw each channel conditional on landing in :func:`band_channels` of this
        band, for photons generated with :func:`band_arf` (which already
        thinned them by the detection probability). Photons whose row cannot
        reach the band are marked invalid.

    Returns
    -------
    pi : (M,) int channel per surviving photon
    detected_kev : (M,) float channel-mapped energy [keV]
    valid : (N,) bool mask of photons that fell inside the RMF energy range
    """
    rng = np.random.default_rng() if rng is None else rng
    e = np.asarray(true_energy_kev, float)

    # RMF energy bin per photon
    bin_idx = np.searchsorted(rmf.energ_hi, e)
    valid = (bin_idx < rmf.energ_lo.size) & (e >= rmf.energ_lo[0])
    if band_kev is not None:
        return _redistribute_rmf_band(bin_idx, valid, rmf, rng, band_kev)
    bin_idx = bin_idx[valid]

    # per-energy-row channel CDF (full-width rows: channel index == column index)
    cdf = _rmf_cdf(rmf)  # (nE, nChan)

    # inverse-CDF: channel = number of row entries with cdf < u. All rows are
    # searched as one monotone array, row r's CDF plus r; the same draws give
    # the same channels as comparing u with every channel of the row.
    flat = (cdf + np.arange(cdf.shape[0])[:, None]).ravel()
    u = rng.uniform(0, 1, bin_idx.size)
    pi = np.searchsorted(flat, bin_idx + u, side="left") - bin_idx * cdf.shape[1]
    pi = np.clip(pi, 0, rmf.channel.size - 1).astype(np.int32)
    detected_kev = rmf.channel_energy[pi]
    return pi, detected_kev, valid


def _redistribute_rmf_band(bin_idx, valid, rmf, rng, band_kev):
    """:func:`redistribute_rmf` with each channel drawn conditional on the band."""
    keep = band_channels(rmf, band_kev)
    chans = np.flatnonzero(keep)
    prob = channel_probability(rmf)[:, keep]  # (nE, k)
    p_row = prob.sum(axis=1)
    rows = np.where(valid, bin_idx, 0)
    valid = valid & (p_row[rows] > 0)
    bin_idx = bin_idx[valid]
    cdf = np.cumsum(prob, axis=1) / np.where(p_row > 0, p_row, 1.0)[:, None]
    # one search over all rows, row r's CDF plus r (as in redistribute_rmf)
    flat = (cdf + np.arange(cdf.shape[0])[:, None]).ravel()
    u = rng.uniform(0, 1, bin_idx.size)
    j = np.searchsorted(flat, bin_idx + u, side="left") - bin_idx * chans.size
    pi = chans[np.clip(j, 0, chans.size - 1)].astype(np.int32)
    return pi, rmf.channel_energy[pi], valid


def simulate_positions(baseline_id, energy_j, theta, baselines, rng=None):
    """Detector fringe-axis positions ``DETY`` [m] + slat index, per photon.

    Returns ``(dety, slat_id)``; ``slat_id`` is the comb-patch index each photon
    landed on (see the baseline's ``sample_dety``), -1 for unplaced photons.
    """
    rng = np.random.default_rng() if rng is None else rng
    dety = np.zeros(baseline_id.size)
    slat_id = np.full(baseline_id.size, -1, dtype=np.int32)
    for k in np.unique(baseline_id):
        sel = baseline_id == k
        y, s = baselines[int(k)].sample_dety(energy_j[sel], theta[sel], rng)
        dety[sel] = y
        slat_id[sel] = s
    return dety, slat_id


def redistribute(
    photons, instrument, rmf, rng=None, seed=None, readout=None, pointing=None,
    band_kev=None,
):
    """High-level redistribute stage: -> :class:`~xrisalis.io.EventList`.

    ``photons`` is a PhotonList; ``instrument`` an Interferometer (baselines +
    pointing model); ``rmf`` an RMF. ``readout`` optionally maps arrival time to
    read-out time (frame/dead time); default is identity (t_d = t_s).

    ``pointing`` optionally overrides the instrument's boresight attitude for
    this call (any spec accepted by :func:`xrisalis.pointing.as_pointing`: a
    :class:`~xrisalis.pointing.Pointing`, a callable ``f(t)``, a file path, or a
    constant ``(pitch, yaw[, roll])``). If None, ``instrument.pointing`` is used.
    The boresight ``(pitch, yaw)`` are tangent-plane offsets (North, East) from
    the photons' nominal pointing ``(ra_pnt, dec_pnt)``; the target itself is set
    in :func:`generate_photons`.

    ``band_kev`` is for photons generated with :func:`band_arf` for that band:
    each gets a channel drawn from its RMF row restricted to the band's
    channels (:func:`band_channels`). Together they give the same events in the
    band as the full ARF and an unrestricted RMF draw, without simulating the
    photons that land outside it. Do not pass it for photons from the full ARF.
    """
    if rng is None:
        rng = np.random.default_rng(seed)

    # attitude stream + per-photon off-axis angle (fringe axis + cross axis)
    t_s = np.asarray(photons.time, dtype=float)          # arrival times [s]
    attitude = instrument.gen_pointing(float(t_s.max()) if t_s.size else 1.0,
                                       pointing=pointing)
    # attitude rows are spaced by instrument.time_step SECONDS; each photon sees
    # the attitude interpolated at its own arrival time
    att = attitude_at(attitude, instrument.time_step, t_s)
    theta, theta_perp = off_axis_angles_2d(att, None, photons.loc_rad)

    # 1) RMF energy redistribution (vectorized)
    pi, detected_kev, valid = redistribute_rmf(photons.energy_kev, rmf, rng=rng,
                                               band_kev=band_kev)

    # keep only photons that survived the RMF energy range
    bidx = photons.baseline_id[valid]
    true_kev = photons.energy_kev[valid]
    theta_v = theta[valid]
    theta_perp_v = theta_perp[valid]
    time_v = photons.time[valid]
    ra_v, dec_v = photons.ra_deg[valid], photons.dec_deg[valid]

    # 2) fringe positioning -> DETY [m].
    # PHYSICS: the fringe spacing is set by the photon's TRUE wavelength (the
    # actual light that interferes), so positions are sampled with the true
    # energy. Reconstruction, however, only knows the DETECTED (channel) energy.
    # Because the fringe frequency scales with 1/wavelength, this true<->detected
    # gap produces a genuine chromatic decoherence set by the detector energy
    # resolution (the RMF). It is a real effect, not hidden: recover the image
    # with the `fringe_taper` (down-weight decohered high-order fringes) or the
    # sub-band synthesis options in xrisalis.reconstruct. The TRUE_ENERGY column
    # is stored so the ideal (true-energy) reconstruction can be compared against.
    # VIGNETTE: beyond a baseline's geometric (detection) FoV the fringe packet
    # misses the detector, so those photons are never placed (the sampler alone
    # does not enforce this edge and stalls far outside it); combiners that do
    # not vignette (``vignettes = False``) have an infinite detection FoV. Across
    # it (DETZ) the field is set by the beam angle, |theta_perp| <= beta/2.
    # Placements the sampler cannot make come back as NaN too; all are dropped.
    fov = np.array(
        [
            (b.field_of_view(which="detection"), b.field_of_view(which="cross"))
            for b in instrument.baselines
        ]
    )
    inside = (np.abs(theta_v) <= fov[bidx, 0]) & (np.abs(theta_perp_v) <= fov[bidx, 1])
    dety, slat_id = np.full(bidx.size, np.nan), np.full(bidx.size, -1, np.int32)
    dety[inside], slat_id[inside] = simulate_positions(
        bidx[inside],
        true_kev[inside] * KEV,
        theta_v[inside],
        instrument.baselines,
        rng=rng,
    )
    on = np.isfinite(dety)
    n_out = int((~on).sum())
    if n_out:
        frac = 100.0 * n_out / on.size
        warnings.warn(
            f"{n_out} of {on.size} photons ({frac:.1f}%) fall outside the field "
            f"of view and were vignetted. Check the source position and "
            f"pointing/boresight relative to the instrument FoV "
            f"(Interferometer.field_of_view)."
        )
    if not on.any():
        raise ValueError(
            "all photons fall outside the field of view — the source (with the "
            "current pointing/boresight) is not within the instrument's FoV."
        )
    dety = dety[on]
    slat_id = slat_id[on]
    bidx, true_kev = bidx[on], true_kev[on]
    time_v = time_v[on]
    ra_v, dec_v = ra_v[on], dec_v[on]
    pi = pi[on]
    detected_kev = detected_kev[on]
    theta_perp_v = theta_perp_v[on]

    # 2b) cross-axis position -> DETZ [m]: single-aperture illumination of the
    # mirror z-extent (geometric shadow for cm mirrors at the detector plane;
    # Fresnel only over ~km propagation). Sampled with the TRUE wavelength, as
    # for DETY.
    detz = simulate_detz(
        bidx, true_kev * KEV, theta_perp_v, instrument.baselines, rng=rng
    )

    t_d = time_v if readout is None else readout(time_v)

    # 3) focal-plane placement: map each baseline's (DETY, DETZ) onto the
    # (possibly multi-chip) detector so the event list also carries chip id,
    # chip pixel/meter coordinates and total focal-plane coordinates. Uses the
    # instrument's detector layout if it defines chips, else a default tiled
    # layout (one chip per baseline).
    from .detector import Detector

    det = instrument.detector
    if det is None or not getattr(det, "chips", None):
        px = det.pixel_m if det is not None else 1e-5
        det = Detector.tiled_layout(instrument, pixel_m=px)
    place = det.place(bidx, dety, detz)

    # cache the derived imaging FoV (low-energy edge, min over baselines) so
    # reconstruct can default to it without being handed the RMF again.
    fov_img = None
    try:
        if detected_kev.size:
            e_lo = float(np.percentile(detected_kev, 1))
            e_hi = float(np.percentile(detected_kev, 99))
            fov_img = instrument.field_of_view(
                energy_kev=(e_lo, e_hi),
                rmf=rmf,
                which="imaging",
                reduce="low_edge",
                combine="min",
            )
    except Exception:  # never block redistribute
        fov_img = None

    return EventList(
        time=t_d, 
        energy_kev=detected_kev, 
        true_energy_kev=true_kev,
        dety=dety, 
        detz=detz,
        baseline_id=bidx, 
        pi=pi, 
        ra_deg=ra_v, 
        dec_deg=dec_v,
        pointing=attitude, 
        time_step=float(instrument.time_step),
        ra_pnt=float(photons.ra_pnt), 
        dec_pnt=float(photons.dec_pnt),
        ebounds=rmf.ebounds_dict,
        exposure=photons.exposure,
        fov=fov_img,
        slat_id=slat_id,
        chip_id=place["chip_id"],
        chipx=place["chipx"],
        chipy=place["chipy"],
        chipx_m=place["chipx_m"],
        chipy_m=place["chipy_m"],
        focx=place["focx"],
        focy=place["focy"],
        meta={"seed": seed},
    )
