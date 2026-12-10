"""Regression tests for partial (per-component) missing observations.

A frame of multi-sensor readings may have one or more sensors missing.  The
Kalman update must then incorporate exactly the valid readings, producing the
same posterior mean, covariance and observation likelihood as a model built
from only the available sensors.  Missing patterns may change from frame to
frame, fully missing frames are prediction-only, and complete frames keep
their original behaviour.
"""

import numpy as np
import numpy.ma as ma
from numpy.testing import assert_allclose

from ..standard import KalmanFilter, _filter, _loglikelihoods

ATOL = 1e-9


def _make_model(seed=0, n_state=3, n_obs=4, n_timesteps=40):
    """Build a stable linear-Gaussian system with correlated sensor noise."""
    rng = np.random.default_rng(seed)

    transition_matrix = 0.9 * np.eye(n_state) + rng.normal(
        0.0, 0.03, size=(n_state, n_state)
    )
    transition_offset = rng.normal(0.0, 0.05, size=n_state)
    transition_covariance = np.eye(n_state) * 1e-3

    observation_matrix = rng.normal(0.6, 0.25, size=(n_obs, n_state))
    observation_matrix += np.eye(n_obs, n_state) * 0.5
    observation_offset = rng.normal(0.0, 0.1, size=n_obs)

    noise = rng.normal(0.0, 0.2, size=(n_obs, n_obs))
    observation_covariance = noise @ noise.T / n_obs + np.eye(n_obs) * 1e-2

    initial_state_mean = np.zeros(n_state)
    initial_state_covariance = np.eye(n_state) * 0.5

    # simulate a trajectory with the plain generative model
    states = np.zeros((n_timesteps, n_state))
    observations = np.zeros((n_timesteps, n_obs))
    state = initial_state_mean.copy()
    for t in range(n_timesteps):
        if t > 0:
            state = (
                transition_matrix @ state
                + transition_offset
                + rng.multivariate_normal(
                    np.zeros(n_state), transition_covariance
                )
            )
        states[t] = state
        observations[t] = (
            observation_matrix @ state
            + observation_offset
            + rng.multivariate_normal(
                np.zeros(n_obs), observation_covariance
            )
        )

    return {
        "transition_matrix": transition_matrix,
        "transition_offset": transition_offset,
        "transition_covariance": transition_covariance,
        "observation_matrix": observation_matrix,
        "observation_offset": observation_offset,
        "observation_covariance": observation_covariance,
        "initial_state_mean": initial_state_mean,
        "initial_state_covariance": initial_state_covariance,
        "states": states,
        "observations": observations,
    }


def _make_kf(model):
    return KalmanFilter(
        transition_matrices=model["transition_matrix"],
        transition_offsets=model["transition_offset"],
        transition_covariance=model["transition_covariance"],
        observation_matrices=model["observation_matrix"],
        observation_offsets=model["observation_offset"],
        observation_covariance=model["observation_covariance"],
        initial_state_mean=model["initial_state_mean"],
        initial_state_covariance=model["initial_state_covariance"],
    )


def _reference_filter(model, mask):
    """Independent Kalman loop that sub-selects the observed components."""
    A = model["transition_matrix"]
    b = model["transition_offset"]
    Q = model["transition_covariance"]
    C = model["observation_matrix"]
    d = model["observation_offset"]
    R = model["observation_covariance"]
    z_all = model["observations"]
    T, n_state = z_all.shape[0], A.shape[0]

    mean = model["initial_state_mean"].copy()
    cov = model["initial_state_covariance"].copy()
    means = np.zeros((T, n_state))
    covs = np.zeros((T, n_state, n_state))
    loglikelihoods = np.zeros(T)

    for t in range(T):
        if t > 0:
            mean = A @ mean + b
            cov = A @ cov @ A.T + Q

        observed = np.flatnonzero(~mask[t])
        means[t] = mean
        covs[t] = cov
        if observed.size == 0:
            continue

        C_t = C[observed]
        R_t = R[np.ix_(observed, observed)]
        d_t = d[observed]
        z_t = z_all[t, observed]

        pred_obs_mean = C_t @ mean + d_t
        pred_obs_cov = C_t @ cov @ C_t.T + R_t
        gain = np.linalg.solve(pred_obs_cov, C_t @ cov).T
        mean = mean + gain @ (z_t - pred_obs_mean)
        cov = cov - gain @ C_t @ cov
        cov = 0.5 * (cov + cov.T)

        chol = np.linalg.cholesky(pred_obs_cov)
        resid = z_t - pred_obs_mean
        solved = np.linalg.solve(chol, resid)
        loglikelihoods[t] = -0.5 * (
            solved @ solved
            + observed.size * np.log(2.0 * np.pi)
            + 2.0 * np.sum(np.log(np.diag(chol)))
        )
        means[t] = mean
        covs[t] = cov

    return means, covs, loglikelihoods


def _reference_smooth(model, filtered_means, filtered_covs,
                      predicted_means, predicted_covs):
    """Independent Rauch-Tung-Striebel smoother."""
    A = model["transition_matrix"]
    T, n_state = filtered_means.shape
    smooth_mean = filtered_means.copy()
    smooth_cov = filtered_covs.copy()
    for t in reversed(range(T - 1)):
        gain = (
            filtered_covs[t]
            @ A.T
            @ np.linalg.pinv(predicted_covs[t + 1])
        )
        smooth_mean[t] = (
            filtered_means[t]
            + gain @ (smooth_mean[t + 1] - predicted_means[t + 1])
        )
        smooth_cov[t] = (
            filtered_covs[t]
            + gain
            @ (smooth_cov[t + 1] - predicted_covs[t + 1])
            @ gain.T
        )
        smooth_cov[t] = 0.5 * (smooth_cov[t] + smooth_cov[t].T)
    return smooth_mean, smooth_cov


def _varying_mask(n_timesteps, n_obs, seed=0):
    """Mask whose missing component positions change over time."""
    rng = np.random.default_rng(seed)
    mask = rng.random((n_timesteps, n_obs)) < 0.35
    mask[4] = True          # one completely missing frame
    mask[n_timesteps // 2] = True
    return mask


def test_partial_mask_matches_available_sensors_and_reference():
    model = _make_model(seed=1)
    kf = _make_kf(model)
    mask = _varying_mask(model["observations"].shape[0],
                         model["observation_matrix"].shape[0], seed=11)
    X = ma.array(model["observations"], mask=mask)

    filt_mean, filt_cov = kf.filter(X)
    ref_mean, ref_cov, ref_ll = _reference_filter(model, mask)

    assert np.max(np.abs(filt_mean - ref_mean)) < ATOL
    assert np.max(np.abs(filt_cov - ref_cov)) < ATOL

    smooth_mean, smooth_cov = kf.smooth(X)
    params = kf._initialize_parameters()
    tm, to, tc, om, oo, oc, im, ic = params
    pred_mean, pred_cov, _, _, _ = _filter(
        tm, om, tc, oc, to, oo, im, ic, X
    )
    ref_smooth_mean, ref_smooth_cov = _reference_smooth(
        model, filt_mean, filt_cov, pred_mean, pred_cov
    )
    assert np.max(np.abs(smooth_mean - ref_smooth_mean)) < ATOL
    assert np.max(np.abs(smooth_cov - ref_smooth_cov)) < ATOL

    ll = kf.loglikelihood(X)
    per_t = _loglikelihoods(om, oo, oc, pred_mean, pred_cov, X)
    assert np.max(np.abs(per_t - ref_ll)) < ATOL
    assert abs(ll - ref_ll.sum()) < ATOL


def test_masked_full_model_equals_reduced_sensor_model():
    """A partial frame is exactly the model with only the live sensors."""
    model = _make_model(seed=2, n_obs=4, n_timesteps=30)
    n_obs = model["observation_matrix"].shape[0]
    available = np.array([0, n_obs - 1])

    mask = np.zeros((model["observations"].shape[0], n_obs), dtype=bool)
    mask[:, [j for j in range(n_obs) if j not in available]] = True
    X_masked = ma.array(model["observations"], mask=mask)

    kf_full = _make_kf(model)
    full_mean, full_cov = kf_full.filter(X_masked)
    full_smooth_mean, full_smooth_cov = kf_full.smooth(X_masked)
    full_ll = kf_full.loglikelihood(X_masked)

    reduced = KalmanFilter(
        transition_matrices=model["transition_matrix"],
        transition_offsets=model["transition_offset"],
        transition_covariance=model["transition_covariance"],
        observation_matrices=model["observation_matrix"][available],
        observation_offsets=model["observation_offset"][available],
        observation_covariance=(
            model["observation_covariance"][np.ix_(available, available)]
        ),
        initial_state_mean=model["initial_state_mean"],
        initial_state_covariance=model["initial_state_covariance"],
    )
    X_reduced = model["observations"][:, available]
    red_mean, red_cov = reduced.filter(X_reduced)
    red_smooth_mean, red_smooth_cov = reduced.smooth(X_reduced)
    red_ll = reduced.loglikelihood(X_reduced)

    assert_allclose(full_mean, red_mean, atol=1e-12, rtol=0.0)
    assert_allclose(full_cov, red_cov, atol=1e-12, rtol=0.0)
    assert_allclose(full_smooth_mean, red_smooth_mean, atol=1e-12, rtol=0.0)
    assert_allclose(full_smooth_cov, red_smooth_cov, atol=1e-12, rtol=0.0)
    assert abs(full_ll - red_ll) < 1e-10


def test_changing_missing_positions_keeps_filter_and_smoother_continuous():
    model = _make_model(seed=3, n_state=2, n_obs=3, n_timesteps=60)
    kf = _make_kf(model)
    T, n_obs = model["observations"].shape

    # rotating dropout: a different sensor is missing at each step
    mask = np.zeros((T, n_obs), dtype=bool)
    for t in range(T):
        mask[t, t % n_obs] = True
    # irregular extra gaps
    for t in (2, 17, 33, 58):
        mask[t, :] = True

    X = ma.array(model["observations"], mask=mask)
    filt_mean, filt_cov = kf.filter(X)
    smooth_mean, smooth_cov = kf.smooth(X)

    assert np.all(np.isfinite(filt_mean))
    assert np.all(np.isfinite(filt_cov))
    assert np.all(np.isfinite(smooth_mean))
    assert np.all(np.isfinite(smooth_cov))

    ref_mean, ref_cov, _ = _reference_filter(model, mask)
    assert np.max(np.abs(filt_mean - ref_mean)) < ATOL
    assert np.max(np.abs(filt_cov - ref_cov)) < ATOL

    # online filter_update must track the batch result through changing masks
    mean = model["initial_state_mean"].copy()
    cov = model["initial_state_covariance"].copy()
    online_mean = np.zeros_like(filt_mean)
    online_cov = np.zeros_like(filt_cov)
    eye = np.eye(model["transition_matrix"].shape[0])
    zero_q = np.zeros_like(model["transition_covariance"])
    for t in range(T):
        if t == 0:
            mean, cov = kf.filter_update(
                mean, cov, observation=X[t],
                transition_matrix=eye, transition_covariance=zero_q,
                transition_offset=np.zeros_like(model["transition_offset"]),
            )
        else:
            mean, cov = kf.filter_update(mean, cov, observation=X[t])
        online_mean[t] = mean
        online_cov[t] = cov
    assert_allclose(online_mean, filt_mean, atol=1e-12, rtol=0.0)
    assert_allclose(online_cov, filt_cov, atol=1e-12, rtol=0.0)


def test_fully_missing_frame_is_prediction_only():
    model = _make_model(seed=4, n_state=2, n_obs=3, n_timesteps=20)
    kf = _make_kf(model)
    mask = _varying_mask(20, 3, seed=44)
    mask[7] = True
    mask[8] = True
    X = ma.array(model["observations"], mask=mask)

    params = kf._initialize_parameters()
    tm, to, tc, om, oo, oc, im, ic = params
    pred_mean, pred_cov, gains, filt_mean, filt_cov = _filter(
        tm, om, tc, oc, to, oo, im, ic, X
    )

    for t in (7, 8):
        # no observation incorporated: filtered state equals prediction
        assert_allclose(filt_mean[t], pred_mean[t], atol=0.0, rtol=0.0)
        assert_allclose(filt_cov[t], pred_cov[t], atol=0.0, rtol=0.0)
        # and every gain column for the frame is zero
        assert_allclose(gains[t], np.zeros_like(gains[t]), atol=0.0, rtol=0.0)

    # an all-missing sequence is just repeated prediction
    full_mask = np.ones_like(mask)
    X_all_missing = ma.array(model["observations"], mask=full_mask)
    fm, fc = kf.filter(X_all_missing)
    ref_mean, ref_cov, ref_ll = _reference_filter(model, full_mask)
    assert np.max(np.abs(fm - ref_mean)) < ATOL
    assert np.max(np.abs(fc - ref_cov)) < ATOL
    assert kf.loglikelihood(X_all_missing) == 0.0
    pm_all, pm_cov_all, _, _, _ = _filter(
        tm, om, tc, oc, to, oo, im, ic, X_all_missing
    )
    per_t_all = _loglikelihoods(om, oo, oc, pm_all, pm_cov_all, X_all_missing)
    assert np.all(per_t_all == 0.0)
    assert np.all(ref_ll == 0.0)


def test_nan_components_are_treated_as_missing_sensors():
    model = _make_model(seed=5, n_obs=3, n_timesteps=25)
    kf = _make_kf(model)
    mask = _varying_mask(25, 3, seed=55)

    X_masked = ma.array(model["observations"].copy(), mask=mask)
    X_nan = model["observations"].copy()
    X_nan[mask] = np.nan

    masked_mean, masked_cov = kf.filter(X_masked)
    nan_mean, nan_cov = kf.filter(X_nan)
    assert_allclose(nan_mean, masked_mean, atol=1e-12, rtol=0.0)
    assert_allclose(nan_cov, masked_cov, atol=1e-12, rtol=0.0)
    assert abs(kf.loglikelihood(X_nan) - kf.loglikelihood(X_masked)) < 1e-10


def test_complete_observations_match_standard_update():
    """Unmasked, finite data must follow the original full-model update."""
    model = _make_model(seed=6, n_state=3, n_obs=4, n_timesteps=30)
    kf = _make_kf(model)
    X = model["observations"]

    filt_mean, filt_cov = kf.filter(X)
    ref_mean, ref_cov, ref_ll = _reference_filter(
        model, np.zeros(X.shape, dtype=bool)
    )
    assert np.max(np.abs(filt_mean - ref_mean)) < ATOL
    assert np.max(np.abs(filt_cov - ref_cov)) < ATOL
    assert abs(kf.loglikelihood(X) - ref_ll.sum()) < ATOL

    # a masked array with an empty mask is the same input as a plain array
    X_empty_mask = ma.array(X, mask=np.zeros(X.shape, dtype=bool))
    mean2, cov2 = kf.filter(X_empty_mask)
    assert_allclose(mean2, filt_mean, atol=0.0, rtol=0.0)
    assert_allclose(cov2, filt_cov, atol=0.0, rtol=0.0)


def test_filter_update_accepts_partial_masked_frame():
    model = _make_model(seed=7, n_state=2, n_obs=3, n_timesteps=5)
    kf = _make_kf(model)

    mean = model["initial_state_mean"].copy()
    cov = model["initial_state_covariance"].copy()
    # advance one update with the first complete frame (plain array input)
    mean, cov = kf.filter_update(
        mean, cov, observation=np.asarray(model["observations"][0])
    )

    # next frame: sensor index 1 is missing, sensors 0 and 2 report
    partial_mask = np.array([False, True, False])
    row = ma.array(np.asarray(model["observations"][1]), mask=partial_mask)
    mean_partial, cov_partial = kf.filter_update(mean, cov, observation=row)
    mean_partial = np.asarray(mean_partial)
    cov_partial = np.asarray(cov_partial)

    # independent one-step reference from the same prior (after the first step)
    A, Q, b = (model["transition_matrix"], model["transition_covariance"],
               model["transition_offset"])
    m_pred = A @ mean + b
    P_pred = A @ cov @ A.T + Q
    observed = np.array([0, 2])
    C = model["observation_matrix"][observed]
    R = model["observation_covariance"][np.ix_(observed, observed)]
    d = model["observation_offset"][observed]
    z = model["observations"][1, observed]
    S = C @ P_pred @ C.T + R
    K = np.linalg.solve(S, C @ P_pred).T
    expected_mean = m_pred + K @ (z - (C @ m_pred + d))
    expected_cov = P_pred - K @ C @ P_pred

    assert np.max(np.abs(mean_partial - expected_mean)) < ATOL
    assert np.max(np.abs(cov_partial - expected_cov)) < ATOL

    # a fully masked single frame returns the prediction unchanged
    full_missing = ma.array(np.zeros(3), mask=np.ones(3, dtype=bool))
    mean_none, cov_none = kf.filter_update(mean, cov, observation=full_missing)
    assert_allclose(np.asarray(mean_none), m_pred, atol=1e-12, rtol=0.0)
    assert_allclose(np.asarray(cov_none), P_pred, atol=1e-12, rtol=0.0)

    # observation=None is treated as a fully missing frame as well
    mean_none2, cov_none2 = kf.filter_update(mean, cov, observation=None)
    assert_allclose(np.asarray(mean_none2), m_pred, atol=1e-12, rtol=0.0)
    assert_allclose(np.asarray(cov_none2), P_pred, atol=1e-12, rtol=0.0)
