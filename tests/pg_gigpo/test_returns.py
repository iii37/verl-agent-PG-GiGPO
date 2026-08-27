from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gigpo.core_gigpo import compute_pg_step_discounted_returns


def make_batch(rewards, process_rewards, traj_uids):
    size = len(rewards)
    return SimpleNamespace(
        non_tensor_batch={
            "rewards": np.asarray(rewards),
            "process_rewards": np.asarray(process_rewards),
            "traj_uid": np.asarray(traj_uids, dtype=object),
            "active_masks": np.ones(size),
        },
        batch={"input_ids": torch.zeros((size, 1), dtype=torch.long)},
    )


def test_pg_returns_combine_outcome_and_progress_before_discounting():
    batch = make_batch(
        rewards=[0.0, 0.0, 10.0, 0.0],
        process_rewards=[0.5, 0.0, 0.5, 1.0],
        traj_uids=["a", "b", "a", "b"],
    )
    returns = compute_pg_step_discounted_returns(batch, gamma=0.95, lambda_process=0.5)
    assert returns.tolist() == pytest.approx([9.9875, 0.475, 10.25, 0.5])


def test_zero_process_weight_recovers_sparse_step_return():
    batch = make_batch([0.0, 10.0], [0.5, 0.5], ["a", "a"])
    returns = compute_pg_step_discounted_returns(batch, gamma=0.95, lambda_process=0.0)
    assert returns.tolist() == pytest.approx([9.5, 10.0])


def test_negative_process_weight_is_rejected():
    batch = make_batch([0.0], [0.0], ["a"])
    with pytest.raises(ValueError, match="non-negative"):
        compute_pg_step_discounted_returns(batch, gamma=0.95, lambda_process=-0.1)

