"""Regression tests for numerically stable Kalman covariance updates.

The subtraction-based covariance update
``P_post = P_pred - K C P_pred`` cancels two nearly equal large quantities
when the prior uncertainty is much larger than the observation noise.  A
single observation can then erase the small but resolvable posterior
variance (even reduce it to exactly zero), producing false certainty in
later estimates.  These tests lock in the stabilized (Joseph form) update
and the symmetry / positive-semidefiniteness guarantees needed for nearly
correlated multi-sensor observations and for smoothing.
"""

import numpy as np
import pytest

from ..standard import KalmanFilter


def _scalar_posterior_variance(prior_variance, observation_variance):
    """Analytic posterior variance for a scalar Gaussian update."""
    return (
        prior_variance * observation_variance / (prior_variance + observation_variance)
    )


@pytest.mark.parametrize(
    "prior_variance, observation_variance",
    [
        (1e20, 1.0),
        (1e18, 1.0),
        (1e15, 1.0),
        (1e12, 1.0),
        (1e10, 1.0),
        (1e9, 1e-3),
        (1e8, 1e-8),
        (1e12, 1e-6),
        (1e6, 1e-12),
        (1e10, 1e-10),
    ],
)
def test_single_observation_posterior_variance_matches_information(
    prior_variance, observation_variance
):
    """One diffuse-prior / low-noise update keeps the resolvable variance.

    The recovered posterior variance must agree with the closed-form
    Gaussian posterior to within an absolute error of 1e-9 and must never
    collapse to zero.
    """
    kf = KalmanFilter(
        transition_matrices=np.eye(1),
        observation_matrices=np.eye(1),
        transition_covariance=np.zeros((1, 1)),
        observation_covariance=np.array([[observation_variance]]),
        initial_state_mean=np.zeros(1),
        initial_state_covariance=np.array([[prior_variance]]),
    )

    _, filtered_covariances = kf.filter(np.array([[0.0]]))
    posterior_variance = float(filtered_covariances[0, 0, 0])
    expected = _scalar_posterior_variance(prior_variance, observation_variance)

    assert np.isfinite(posterior_variance)
    assert posterior_variance > 0.0
    assert abs(posterior_variance - expected) < 1e-9


def test_extreme_prior_streaming_keeps_decreasing_uncertainty():
    """After a non-collapsing first update, later updates stay sensible."""
    kf = KalmanFilter(n_dim_state=1, n_dim_obs=1)
    filtered_mean = np.zeros(1)
    filtered_covariance = np.array([[1e20]])

    for observation in (0.0, 0.5, -0.3):
        filtered_mean, filtered_covariance = kf.filter_update(
            filtered_mean,
            filtered_covariance,
            observation=np.array([observation]),
            transition_matrix=np.eye(1),
            transition_offset=np.zeros(1),
            transition_covariance=np.zeros((1, 1)),
            observation_matrix=np.eye(1),
            observation_offset=np.zeros(1),
            observation_covariance=np.eye(1),
        )
        filtered_mean = np.asarray(filtered_mean)
        filtered_covariance = np.asarray(filtered_covariance)
        assert np.all(np.isfinite(filtered_covariance))
        assert filtered_covariance[0, 0] > 0.0

    # Three unit-noise observations and a diffuse prior yield variance 1/3.
    assert abs(float(filtered_covariance[0, 0]) - 1.0 / 3.0) < 1e-9


@pytest.mark.parametrize("correlation_gap", [1e-6, 1e-10, 1e-12])
def test_near_correlated_sensors_keep_symmetric_psd_covariances(
    correlation_gap,
):
    """Nearly redundant sensors must not break the filter or smoother."""
    n_timesteps = 20
    n_dim = 2
    correlation = 1.0 - correlation_gap
    observation_covariance = np.array([[1.0, correlation], [correlation, 1.0]])
    rng = np.random.default_rng(620)
    observations = rng.normal(size=(n_timesteps, n_dim))

    kf = KalmanFilter(
        transition_matrices=np.eye(n_dim),
        observation_matrices=np.eye(n_dim),
        transition_covariance=np.zeros((n_dim, n_dim)),
        observation_covariance=observation_covariance,
        initial_state_mean=np.zeros(n_dim),
        initial_state_covariance=1e6 * np.eye(n_dim),
    )

    filtered_means, filtered_covariances = kf.filter(observations)
    assert filtered_means.shape == observations.shape

    for t, covariance in enumerate(filtered_covariances):
        assert np.allclose(
            covariance, covariance.T, atol=1e-12, rtol=0.0
        ), f"filtered covariance {t} is asymmetric"
        eigenvalues = np.linalg.eigvalsh((covariance + covariance.T) / 2)
        assert (
            eigenvalues.min() >= -1e-10
        ), f"filtered covariance {t} is not PSD: {eigenvalues}"
        # The tiny differential-mode uncertainty is still resolvable.
        assert eigenvalues.min() > 0.0

    smoothed_means, smoothed_covariances = kf.smooth(observations)
    assert smoothed_means.shape == observations.shape
    for t, covariance in enumerate(smoothed_covariances):
        assert np.allclose(
            covariance, covariance.T, atol=1e-12, rtol=0.0
        ), f"smoothed covariance {t} is asymmetric"
        assert (
            np.linalg.eigvalsh(covariance).min() >= -1e-10
        ), f"smoothed covariance {t} is not PSD"

    # Downstream inference paths must keep working.
    assert np.isfinite(kf.loglikelihood(observations))
    kf.em(observations, n_iter=1)


def test_single_timestep_multiple_sensors_is_one_observation():
    """A shape (1, n_sensors) array is one time step with many sensors."""
    observation_covariance = np.array([[1.0, 1.0 - 1e-10], [1.0 - 1e-10, 1.0]])
    kf = KalmanFilter(
        transition_matrices=np.eye(2),
        observation_matrices=np.eye(2),
        transition_covariance=np.zeros((2, 2)),
        observation_covariance=observation_covariance,
        initial_state_mean=np.zeros(2),
        initial_state_covariance=1e12 * np.eye(2),
    )

    observations = np.array([[0.1, -0.1]])
    means, covariances = kf.filter(observations)
    assert means.shape == (1, 2)
    assert covariances.shape == (1, 2, 2)

    covariance = covariances[0]
    assert np.allclose(covariance, covariance.T, atol=1e-12, rtol=0.0)
    assert np.linalg.eigvalsh(covariance).min() >= 0.0

    smoothed_means, smoothed_covariances = kf.smooth(observations)
    assert smoothed_means.shape == (1, 2)
    assert smoothed_covariances.shape == (1, 2, 2)


def test_ordinary_noise_update_unchanged():
    """Well-conditioned updates keep their textbook values."""
    kf = KalmanFilter(
        transition_matrices=[[1.0]],
        observation_matrices=[[1.0]],
        transition_covariance=[[0.0]],
        observation_covariance=[[1.0]],
        initial_state_mean=[0.0],
        initial_state_covariance=[[2.0]],
    )

    _, covariances = kf.filter(np.array([[0.0]]))
    assert abs(float(covariances[0, 0, 0]) - 2.0 / 3.0) < 1e-12
