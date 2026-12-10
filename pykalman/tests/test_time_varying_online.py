"""Tests for time-anchored, batched online continuation of the Kalman Filter.

The whole-segment :meth:`KalmanFilter.filter` indexes time-varying parameters
by global acquisition time (``observation_matrices[t]`` at time ``t`` and
``transition_matrices[t - 1]`` for the transition into ``t``).  These tests
verify that splitting one timeline into arbitrary, unequal batches and
continuing online from a specified acquisition time reproduces the
whole-segment filter at every step to far better than the required absolute
tolerance of ``1e-10``, including missing measurements and collection
interruptions.  Constant-coefficient online calls must keep working.
"""

import numpy as np
import pytest

from ..standard import KalmanFilter

REQUIRED_ABS_TOL = 1e-10
TIGHT_ABS_TOL = 1e-12


def _spd(rng, dim, scale=0.2):
    """A random symmetric positive-definite matrix."""
    value = rng.normal(size=(dim, dim))
    return value @ value.T / dim + np.eye(dim) * scale


def _random_time_varying_model(
    rng, n_state=3, n_obs=2, n_timesteps=24, all_time_varying=True
):
    """Build a random linear-Gaussian model with per-time parameters."""
    transition_matrices = (
        rng.normal(size=(n_timesteps - 1, n_state, n_state)) * 0.1
        + np.eye(n_state) * 0.8
    )
    transition_covariance = np.stack(
        [_spd(rng, n_state) * 0.2 for _ in range(n_timesteps - 1)]
    )
    transition_offsets = rng.normal(size=(n_timesteps - 1, n_state)) * 0.2
    observation_matrices = rng.normal(size=(n_timesteps, n_obs, n_state))
    observation_covariance = np.stack(
        [_spd(rng, n_obs, 0.1) for _ in range(n_timesteps)]
    )
    observation_offsets = rng.normal(size=(n_timesteps, n_obs)) * 0.3
    initial_state_mean = rng.normal(size=n_state)
    initial_state_covariance = _spd(rng, n_state, 1.0)

    if not all_time_varying:
        transition_matrices = transition_matrices[0]
        transition_covariance = transition_covariance[0]
        transition_offsets = transition_offsets[0]
        observation_matrices = observation_matrices[0]
        observation_covariance = observation_covariance[0]
        observation_offsets = observation_offsets[0]

    return dict(
        transition_matrices=transition_matrices,
        transition_covariance=transition_covariance,
        transition_offsets=transition_offsets,
        observation_matrices=observation_matrices,
        observation_covariance=observation_covariance,
        observation_offsets=observation_offsets,
        initial_state_mean=initial_state_mean,
        initial_state_covariance=initial_state_covariance,
    )


def _worst_abs_error(actual_mean, actual_cov, expected_mean, expected_cov):
    return (
        float(np.max(np.abs(actual_mean - expected_mean))),
        float(np.max(np.abs(actual_cov - expected_cov))),
    )


def _anchored_update_loop(kf, observations):
    """Replay a timeline with filter_update(..., time=t)."""
    n_timesteps, n_state = observations.shape[0], kf.n_dim_state
    means = np.zeros((n_timesteps, n_state))
    covariances = np.zeros((n_timesteps, n_state, n_state))
    mean = kf.initial_state_mean
    covariance = kf.initial_state_covariance
    if mean is None:
        _, _, _, _, _, _, mean, covariance = kf._initialize_parameters()
        mean = mean.copy()
        covariance = covariance.copy()
    for t in range(n_timesteps):
        mean, covariance = kf.filter_update(
            mean, covariance, observation=observations[t], time=t
        )
        means[t] = mean
        covariances[t] = covariance
    return means, covariances


@pytest.mark.parametrize("seed", list(range(12)))
def test_unequal_batch_splits_match_whole_filter(seed):
    rng = np.random.default_rng(20261210 + seed)
    n_state = 1 + seed % 4
    n_obs = 1 + (seed // 4) % 3
    n_timesteps = 10 + seed % 12
    options = _random_time_varying_model(rng, n_state, n_obs, n_timesteps)
    kf = KalmanFilter(**options)
    observations = rng.normal(size=(n_timesteps, n_obs)) * 2.0

    full_mean, full_cov = kf.filter(observations)

    # Arbitrary unequal split boundaries (always including both ends).
    n_splits = 1 + seed % 5
    boundaries = sorted(
        {0, n_timesteps} | {int(rng.integers(1, n_timesteps)) for _ in range(n_splits)}
    )
    batches = [
        observations[boundaries[i] : boundaries[i + 1]]
        for i in range(len(boundaries) - 1)
    ]
    starts = boundaries[:-1]

    # 1) One-call multi-batch API with explicit global starts.
    batch_mean, batch_cov = kf.filter_batches(batches, starts=starts)
    err_m, err_c = _worst_abs_error(batch_mean, batch_cov, full_mean, full_cov)
    assert err_m < REQUIRED_ABS_TOL, (seed, err_m)
    assert err_c < REQUIRED_ABS_TOL, (seed, err_c)
    assert err_m < TIGHT_ABS_TOL and err_c < TIGHT_ABS_TOL

    # 2) Manual filter_batch threading across the same split.
    threaded_means, threaded_covs = [], []
    current_mean, current_cov = None, None
    for i, (start, end) in enumerate(zip(boundaries[:-1], boundaries[1:])):
        kwargs = {}
        if i > 0:
            kwargs = dict(
                initial_state_mean=current_mean,
                initial_state_covariance=current_cov,
            )
        mean, cov = kf.filter_batch(observations[start:end], start=start, **kwargs)
        threaded_means.append(mean)
        threaded_covs.append(cov)
        current_mean, current_cov = mean[-1], cov[-1]
    threaded_mean = np.concatenate(threaded_means, axis=0)
    threaded_cov = np.concatenate(threaded_covs, axis=0)
    err_m, err_c = _worst_abs_error(threaded_mean, threaded_cov, full_mean, full_cov)
    assert err_m < TIGHT_ABS_TOL and err_c < TIGHT_ABS_TOL

    # 3) The filter() entry point accepts the same resume anchor.
    first_end = boundaries[1]
    head_mean, head_cov = kf.filter_batch(observations[:first_end], start=0)
    tail_mean, tail_cov = kf.filter(
        observations[first_end:],
        start=first_end,
        initial_state_mean=head_mean[-1],
        initial_state_covariance=head_cov[-1],
    )
    err_m = float(np.max(np.abs(tail_mean - full_mean[first_end:])))
    err_c = float(np.max(np.abs(tail_cov - full_cov[first_end:])))
    assert err_m < TIGHT_ABS_TOL and err_c < TIGHT_ABS_TOL

    # 4) Single-step anchored online loop over the whole timeline.
    online_mean, online_cov = _anchored_update_loop(kf, observations)
    err_m, err_c = _worst_abs_error(online_mean, online_cov, full_mean, full_cov)
    assert err_m < TIGHT_ABS_TOL and err_c < TIGHT_ABS_TOL


@pytest.mark.parametrize("split_at", range(1, 15))
def test_every_two_way_boundary_is_aligned(split_at):
    rng = np.random.default_rng(9910626)
    n_timesteps = 15
    options = _random_time_varying_model(
        rng, n_state=3, n_obs=2, n_timesteps=n_timesteps
    )
    kf = KalmanFilter(**options)
    observations = rng.normal(size=(n_timesteps, 2))
    full_mean, full_cov = kf.filter(observations)

    batches = [observations[:split_at], observations[split_at:]]
    mean, cov = kf.filter_batches(batches, starts=[0, split_at])
    err_m, err_c = _worst_abs_error(mean, cov, full_mean, full_cov)
    assert err_m < REQUIRED_ABS_TOL and err_c < REQUIRED_ABS_TOL


def test_singleton_batches_and_many_unequal_pieces():
    rng = np.random.default_rng(626001)
    n_timesteps = 17
    options = _random_time_varying_model(
        rng, n_state=2, n_obs=3, n_timesteps=n_timesteps
    )
    kf = KalmanFilter(**options)
    observations = rng.normal(size=(n_timesteps, 3))
    full_mean, full_cov = kf.filter(observations)

    # Every batch is a single acquisition: the batched path is the anchored
    # online loop with one row per batch.
    singleton_batches = [observations[t : t + 1] for t in range(n_timesteps)]
    mean, cov = kf.filter_batches(singleton_batches)
    err_m, err_c = _worst_abs_error(mean, cov, full_mean, full_cov)
    assert err_m < TIGHT_ABS_TOL and err_c < TIGHT_ABS_TOL

    # Random piece sizes summing to the whole timeline.
    sizes = rng.integers(1, 5, size=n_timesteps)
    cuts = np.cumsum(sizes)
    cuts = cuts[cuts < n_timesteps]
    boundaries = [0] + list(cuts) + [n_timesteps]
    batches = [
        observations[boundaries[i] : boundaries[i + 1]]
        for i in range(len(boundaries) - 1)
    ]
    mean, cov = kf.filter_batches(batches)
    err_m, err_c = _worst_abs_error(mean, cov, full_mean, full_cov)
    assert err_m < TIGHT_ABS_TOL and err_c < TIGHT_ABS_TOL


def test_dt_dependent_interval_model_across_batches():
    """Motivating case: parameters change with the acquisition interval dt."""
    rng = np.random.default_rng(626002)
    n_timesteps = 26
    dt = rng.uniform(0.05, 0.9, size=n_timesteps - 1)

    # Constant-velocity state [position, velocity]; each interval gets the
    # exact discretization of the continuous-time model for its own dt.
    transition_matrices = np.stack([np.array([[1.0, h], [0.0, 1.0]]) for h in dt])
    q = 0.4
    transition_covariance = np.stack(
        [q * np.array([[h**3 / 3.0, h**2 / 2.0], [h**2 / 2.0, h]]) for h in dt]
    )
    transition_offsets = np.zeros((n_timesteps - 1, 2))
    observation_matrices = np.tile(np.array([[[1.0, 0.0]]]), (n_timesteps, 1, 1))
    observation_covariance = np.array([[0.25]])
    observation_offsets = np.zeros((n_timesteps, 1))
    initial_state_mean = np.array([0.0, 1.0])
    initial_state_covariance = np.diag([1.0, 0.5])

    kf = KalmanFilter(
        transition_matrices=transition_matrices,
        observation_matrices=observation_matrices,
        transition_covariance=transition_covariance,
        observation_covariance=observation_covariance,
        transition_offsets=transition_offsets,
        observation_offsets=observation_offsets,
        initial_state_mean=initial_state_mean,
        initial_state_covariance=initial_state_covariance,
    )
    # Smooth-ish trajectory observed through position only.
    true_state = np.zeros((n_timesteps, 2))
    true_state[0] = initial_state_mean
    for t in range(1, n_timesteps):
        true_state[t] = transition_matrices[t - 1] @ true_state[t - 1]
    observations = np.einsum("tn,tn->t", observation_matrices[:, 0, :], true_state)[
        :, np.newaxis
    ] + rng.normal(scale=0.3, size=(n_timesteps, 1))

    full_mean, full_cov = kf.filter(observations)

    # Split at irregular boundaries unrelated to the dt grid.
    boundaries = [0, 3, 8, 14, 21, n_timesteps]
    batches = [
        observations[boundaries[i] : boundaries[i + 1]]
        for i in range(len(boundaries) - 1)
    ]
    mean, cov = kf.filter_batches(batches, starts=boundaries[:-1])
    err_m, err_c = _worst_abs_error(mean, cov, full_mean, full_cov)
    assert err_m < REQUIRED_ABS_TOL and err_c < REQUIRED_ABS_TOL
    assert err_m < TIGHT_ABS_TOL and err_c < TIGHT_ABS_TOL

    # Every per-interval model change must be used exactly once: replay via
    # anchored update and compare as well.
    online_mean, online_cov = _anchored_update_loop(kf, observations)
    err_m, err_c = _worst_abs_error(online_mean, online_cov, full_mean, full_cov)
    assert err_m < TIGHT_ABS_TOL and err_c < TIGHT_ABS_TOL


def test_missing_measurements_inside_batches():
    rng = np.random.default_rng(626003)
    n_timesteps = 20
    options = _random_time_varying_model(
        rng, n_state=3, n_obs=2, n_timesteps=n_timesteps
    )
    kf = KalmanFilter(**options)
    observations = rng.normal(size=(n_timesteps, 2))

    mask = np.zeros(observations.shape, dtype=bool)
    for t in [0, 2, 5, 5, 9, 13, 13, 19]:
        mask[t, :] = True
    masked = np.ma.array(observations, mask=mask)

    full_mean, full_cov = kf.filter(masked)

    boundaries = [0, 4, 10, 15, n_timesteps]
    batches = [
        masked[boundaries[i] : boundaries[i + 1]] for i in range(len(boundaries) - 1)
    ]
    mean, cov = kf.filter_batches(batches, starts=boundaries[:-1])
    err_m, err_c = _worst_abs_error(mean, cov, full_mean, full_cov)
    assert err_m < TIGHT_ABS_TOL and err_c < TIGHT_ABS_TOL

    # None observation in the anchored single-step path is a missing step.
    mean_state = options["initial_state_mean"].copy()
    cov_state = options["initial_state_covariance"].copy()
    online_means = np.zeros_like(full_mean)
    online_covs = np.zeros_like(full_cov)
    for t in range(n_timesteps):
        obs = None if mask[t].all() else masked[t]
        mean_state, cov_state = kf.filter_update(
            mean_state, cov_state, observation=obs, time=t
        )
        online_means[t] = mean_state
        online_covs[t] = cov_state
    err_m, err_c = _worst_abs_error(online_means, online_covs, full_mean, full_cov)
    assert err_m < TIGHT_ABS_TOL and err_c < TIGHT_ABS_TOL


def test_collection_interruption_gap_indices():
    """Sparse batches with time-index jumps traverse every skipped interval."""
    rng = np.random.default_rng(626004)
    grid_t = 24
    options = _random_time_varying_model(rng, n_state=2, n_obs=2, n_timesteps=grid_t)
    kf = KalmanFilter(**options)
    observations = rng.normal(size=(grid_t, 2))

    # Interruption blocks: slots 6..8 and 15..17 have no measurement rows in
    # the sparse stream; a single missing slot at 11 is masked in the grid.
    missing_slots = {6, 7, 8, 11, 15, 16, 17}
    grid_mask = np.zeros(observations.shape, dtype=bool)
    for t in missing_slots:
        grid_mask[t, :] = True
    grid_z = np.ma.array(observations, mask=grid_mask)
    full_mean, full_cov = kf.filter(grid_z)

    kept = np.array([t for t in range(grid_t) if t not in missing_slots])
    # Partition the kept acquisitions into unequal batches such that several
    # gaps straddle batch boundaries.
    parts = [kept[0:3], kept[3:8], kept[8:13], kept[13:]]
    batches = [observations[idx] for idx in parts]

    mean, cov = kf.filter_batches(batches, time_indices=parts)
    ref_mean = full_mean[kept]
    ref_cov = full_cov[kept]
    err_m, err_c = _worst_abs_error(mean, cov, ref_mean, ref_cov)
    assert err_m < REQUIRED_ABS_TOL and err_c < REQUIRED_ABS_TOL
    assert err_m < TIGHT_ABS_TOL and err_c < TIGHT_ABS_TOL

    # Manual threading with explicit state_time across straddling gaps.
    current_mean = options["initial_state_mean"].copy()
    current_cov = options["initial_state_covariance"].copy()
    out_means, out_covs = [], []
    previous_last = None
    for idx in parts:
        kwargs = {}
        if previous_last is not None:
            kwargs.update(
                initial_state_mean=current_mean,
                initial_state_covariance=current_cov,
                state_time=previous_last,
            )
        batch_mean, batch_cov = kf.filter_batch(
            observations[idx], time_indices=idx, **kwargs
        )
        out_means.append(batch_mean)
        out_covs.append(batch_cov)
        current_mean, current_cov = batch_mean[-1], batch_cov[-1]
        previous_last = int(idx[-1])
    manual_mean = np.concatenate(out_means)
    manual_cov = np.concatenate(out_covs)
    err_m, err_c = _worst_abs_error(manual_mean, manual_cov, ref_mean, ref_cov)
    assert err_m < TIGHT_ABS_TOL and err_c < TIGHT_ABS_TOL

    # A single batch covering the whole sparse index set is equivalent too.
    single_mean, single_cov = kf.filter_batch(observations[kept], time_indices=kept)
    err_m, err_c = _worst_abs_error(single_mean, single_cov, ref_mean, ref_cov)
    assert err_m < TIGHT_ABS_TOL and err_c < TIGHT_ABS_TOL


def test_time_anchor_aliases_and_conflicts():
    rng = np.random.default_rng(626005)
    options = _random_time_varying_model(rng, n_timesteps=8)
    kf = KalmanFilter(**options)
    observations = rng.normal(size=(8, 2))
    full_mean, _ = kf.filter(observations)

    for alias in ("time", "time_index", "t"):
        mean = options["initial_state_mean"].copy()
        cov = options["initial_state_covariance"].copy()
        for t in range(8):
            kwargs = {alias: t}
            mean, cov = kf.filter_update(
                mean, cov, observation=observations[t], **kwargs
            )
        assert np.max(np.abs(mean - full_mean[-1])) < TIGHT_ABS_TOL

    with pytest.raises(ValueError):
        kf.filter_update(
            options["initial_state_mean"],
            options["initial_state_covariance"],
            observation=observations[0],
            time=1,
            t=2,
        )

    for bad in (-1, 1.5, "0", True):
        with pytest.raises((TypeError, ValueError)):
            kf.filter_update(
                options["initial_state_mean"],
                options["initial_state_covariance"],
                observation=observations[0],
                time=bad,
            )


def test_batch_api_validation_errors():
    rng = np.random.default_rng(626006)
    kf = KalmanFilter(
        transition_matrices=np.eye(2),
        observation_matrices=np.eye(2),
        n_dim_state=2,
        n_dim_obs=2,
    )
    batch = rng.normal(size=(4, 2))

    # Continuing at a positive index without a previous state is rejected.
    with pytest.raises(ValueError, match="initial_state"):
        kf.filter_batch(batch, start=3)

    # Index array length must match the number of rows.
    with pytest.raises(ValueError, match="time_indices"):
        kf.filter_batch(batch, time_indices=[0, 1, 2])

    # Indices must be strictly increasing and non-negative.
    with pytest.raises(ValueError, match="strictly increasing"):
        kf.filter_batch(batch, time_indices=[0, 2, 1, 3])
    with pytest.raises(ValueError, match="non-negative"):
        kf.filter_batch(batch, time_indices=[-1, 0, 1, 2])

    # Indices must fit the model's time axes.
    tv_kf = KalmanFilter(
        transition_matrices=rng.normal(size=(3, 2, 2)),
        observation_matrices=rng.normal(size=(4, 2, 2)),
        transition_covariance=np.eye(2),
        observation_covariance=np.eye(2),
        n_dim_state=2,
        n_dim_obs=2,
    )
    with pytest.raises(ValueError, match="outside|transition"):
        tv_kf.filter_batch(
            batch,
            time_indices=[0, 1, 2, 5],
            initial_state_mean=np.zeros(2),
            initial_state_covariance=np.eye(2),
        )

    # filter_batches requires one start/index entry per batch.
    with pytest.raises(ValueError, match="starts must"):
        kf.filter_batches([batch, batch], starts=[0])
    with pytest.raises(ValueError, match="time_indices must"):
        kf.filter_batches([batch, batch], time_indices=[[0, 1, 2, 3]])

    # Empty batch list returns empty, correctly shaped arrays.
    means, covs = kf.filter_batches([])
    assert means.shape == (0, 2)
    assert covs.shape == (0, 2, 2)


def test_legacy_constant_coefficient_online_call_unchanged():
    """The pre-existing filter_update workflow (no time anchor) is preserved."""
    rng = np.random.default_rng(626007)
    n_timesteps = 24
    transition_matrix = np.array([[0.9, 0.1], [0.0, 0.9]])
    observation_matrix = np.eye(2)
    transition_covariance = np.eye(2) * 0.1
    observation_covariance = np.eye(2) * 0.5
    initial_mean = np.zeros(2)
    initial_covariance = np.eye(2)
    kf = KalmanFilter(
        transition_matrix,
        observation_matrix,
        transition_covariance,
        observation_covariance,
        np.zeros(2),
        np.zeros(2),
        initial_mean,
        initial_covariance,
    )
    observations = rng.normal(size=(n_timesteps, 2))
    full_mean, full_cov = kf.filter(observations)

    # Exact replica of the documented/upstream online pattern: explicit
    # per-step matrices passed positionally/by keyword, no time anchor.
    mean = initial_mean.copy()
    cov = initial_covariance.copy()
    online_means = np.zeros_like(full_mean)
    online_covs = np.zeros_like(full_cov)
    for t in range(n_timesteps):
        mean, cov = kf.filter_update(
            mean,
            cov,
            observation=observations[t],
            transition_matrix=np.eye(2) if t == 0 else transition_matrix,
            transition_offset=np.zeros(2),
            transition_covariance=(
                np.zeros((2, 2)) if t == 0 else transition_covariance
            ),
            observation_matrix=observation_matrix,
            observation_offset=np.zeros(2),
            observation_covariance=observation_covariance,
        )
        online_means[t] = mean
        online_covs[t] = cov

    err_m, err_c = _worst_abs_error(online_means, online_covs, full_mean, full_cov)
    assert err_m < 1e-9 and err_c < 1e-9

    # A plain constant-model streaming call (default matrices from self)
    # still runs and returns finite, correctly shaped estimates.
    stream_kf = KalmanFilter(n_dim_state=2, n_dim_obs=2)
    mean, cov = stream_kf._initialize_parameters()[6:8]
    mean = mean.copy()
    cov = cov.copy()
    for observation in observations[:5]:
        mean, cov = stream_kf.filter_update(mean, cov, observation=observation)
    assert mean.shape == (2,) and cov.shape == (2, 2)
    assert np.all(np.isfinite(mean)) and np.all(np.isfinite(cov))


def test_inputs_are_not_mutated_by_batch_processing():
    rng = np.random.default_rng(626008)
    options = _random_time_varying_model(rng, n_timesteps=10)
    kf = KalmanFilter(**options)
    observations = np.asfortranarray(rng.normal(size=(10, 2)))
    mask = np.zeros((10, 2), dtype=bool)
    mask[3] = True
    masked = np.ma.array(observations, mask=np.asfortranarray(mask))
    masked_copy = masked.copy()
    options_copy = {
        k: np.asarray(v).copy() if isinstance(v, np.ndarray) else v
        for k, v in options.items()
    }

    kf.filter_batches([masked[:4], masked[4:]], starts=[0, 4])
    assert np.array_equal(np.ma.getmaskarray(masked), np.ma.getmaskarray(masked_copy))
    assert np.array_equal(np.asarray(masked), np.asarray(masked_copy))
    for key, value in options.items():
        if isinstance(value, np.ndarray):
            assert np.array_equal(value, options_copy[key]), key
