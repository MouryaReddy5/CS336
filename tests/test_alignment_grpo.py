import math

import pytest
import torch

from alignment.grader import r1_zero_reward_fn
from alignment.grpo import (
    compute_grpo_clip_loss,
    compute_group_normalized_rewards,
    compute_naive_policy_gradient_loss,
    compute_policy_gradient_loss,
    grpo_microbatch_train_step,
    masked_mean,
)


def _reward_from_string(response, gt):
    r = float(response == gt)
    return {"format_reward": 1.0, "answer_reward": r, "reward": r}


def test_group_normalized_rewards_hand_computed():
    # Two groups of 4. Group 1 rewards [1, 0, 0, 1]; group 2 all correct.
    responses = ["a", "x", "x", "a", "b", "b", "b", "b"]
    gts = ["a"] * 4 + ["b"] * 4
    adv, raw, meta = compute_group_normalized_rewards(
        _reward_from_string, responses, gts, group_size=4, advantage_eps=0.0, normalize_by_std=False
    )
    torch.testing.assert_close(raw, torch.tensor([1.0, 0, 0, 1, 1, 1, 1, 1]))
    torch.testing.assert_close(adv, torch.tensor([0.5, -0.5, -0.5, 0.5, 0, 0, 0, 0]))
    assert meta["frac_groups_with_signal"] == 0.5
    assert meta["reward_mean"] == pytest.approx(0.75)

    adv_std, _, _ = compute_group_normalized_rewards(
        _reward_from_string, responses, gts, group_size=4, advantage_eps=1e-6, normalize_by_std=True
    )
    # Unbiased std of [1,0,0,1] = sqrt((4 * 0.25) / 3) = sqrt(1/3).
    s = math.sqrt(1 / 3)
    expected = torch.tensor([0.5, -0.5, -0.5, 0.5, 0, 0, 0, 0]) / (torch.tensor([s] * 4 + [0.0] * 4) + 1e-6)
    torch.testing.assert_close(adv_std, expected)
    # A constant group stays exactly 0 (0 / (0 + eps)), not NaN.
    assert torch.all(adv_std[4:] == 0)


def test_group_normalized_rewards_with_real_reward_fn():
    responses = [" r </think> <answer> 3 </answer>", " r </think> <answer> 4 </answer>", " no format 3"]
    adv, raw, meta = compute_group_normalized_rewards(
        r1_zero_reward_fn, responses, ["3"] * 3, group_size=3, advantage_eps=1e-6, normalize_by_std=False
    )
    torch.testing.assert_close(raw, torch.tensor([1.0, 0.0, 0.0]))
    torch.testing.assert_close(adv, torch.tensor([2 / 3, -1 / 3, -1 / 3]))
    assert meta["format_reward_mean"] == pytest.approx(2 / 3)


def test_naive_policy_gradient_loss():
    a = torch.tensor([[2.0], [-1.0]])
    logp = torch.tensor([[-0.5, -1.0], [-2.0, -0.1]], requires_grad=True)
    loss = compute_naive_policy_gradient_loss(a, logp)
    torch.testing.assert_close(loss, torch.tensor([[1.0, 2.0], [-2.0, -0.1]]), rtol=0, atol=1e-6)
    loss.sum().backward()
    # Gradient descent on -A log p raises log p where A > 0 and lowers it where A < 0.
    torch.testing.assert_close(logp.grad, torch.tensor([[-2.0, -2.0], [1.0, 1.0]]))


def test_grpo_clip_loss_hand_computed():
    eps = 0.2
    # Four cases: (A, ratio) = (+1, 1.5), (-1, 1.5), (+1, 0.5), (-1, 0.5).
    adv = torch.tensor([[1.0], [-1.0], [1.0], [-1.0]])
    old = torch.zeros(4, 1)
    ratio = torch.tensor([[1.5], [1.5], [0.5], [0.5]])
    logp = torch.log(ratio).requires_grad_()
    loss, meta = compute_grpo_clip_loss(adv, logp, old, eps)
    # (+1, 1.5): min(1.5, 1.2) = 1.2, clipped.     loss -1.2
    # (-1, 1.5): min(-1.5, -1.2) = -1.5, unclipped. loss  1.5
    # (+1, 0.5): min(0.5, 0.8) = 0.5, unclipped.   loss -0.5
    # (-1, 0.5): min(-0.5, -0.8) = -0.8, clipped.  loss  0.8
    torch.testing.assert_close(loss, torch.tensor([[-1.2], [1.5], [-0.5], [0.8]]))
    assert meta["clipped"].flatten().tolist() == [True, False, False, True]
    loss.sum().backward()
    # Clipped tokens get no gradient; unclipped ones get -A * ratio (d ratio / d logp = ratio).
    torch.testing.assert_close(logp.grad, torch.tensor([[0.0], [1.5], [-0.5], [0.0]]))


def test_grpo_clip_on_policy_equals_reinforce_gradient():
    """With old == current (ratio 1) the clipped loss has the REINFORCE-with-baseline gradient."""
    torch.manual_seed(0)
    adv = torch.randn(3, 1)
    base = torch.randn(3, 5)
    lp1 = base.clone().requires_grad_()
    lp2 = base.clone().requires_grad_()
    compute_grpo_clip_loss(adv, lp1, base.detach(), 0.2)[0].sum().backward()
    compute_naive_policy_gradient_loss(adv, lp2).sum().backward()
    torch.testing.assert_close(lp1.grad, lp2.grad)


def test_compute_policy_gradient_loss_dispatch():
    logp = torch.tensor([[-1.0, -2.0]])
    raw = torch.tensor([[1.0]])
    adv = torch.tensor([[0.5]])
    l1, _ = compute_policy_gradient_loss(logp, "no_baseline", raw_rewards=raw)
    l2, _ = compute_policy_gradient_loss(logp, "reinforce_with_baseline", advantages=adv)
    l3, m3 = compute_policy_gradient_loss(logp, "grpo_clip", advantages=adv, old_log_probs=logp, cliprange=0.2)
    torch.testing.assert_close(l1, torch.tensor([[1.0, 2.0]]))
    torch.testing.assert_close(l2, torch.tensor([[0.5, 1.0]]))
    torch.testing.assert_close(l3, torch.tensor([[-0.5, -0.5]]))  # ratio 1: -A
    assert "clipped" in m3
    with pytest.raises(ValueError):
        compute_policy_gradient_loss(logp, "ppo", advantages=adv)


def test_masked_mean():
    t = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    m = torch.tensor([[True, False, True], [False, False, True]])
    assert masked_mean(t, m).item() == pytest.approx((1 + 3 + 6) / 3)
    torch.testing.assert_close(masked_mean(t, m, dim=-1), torch.tensor([2.0, 6.0]))
    torch.testing.assert_close(masked_mean(t, m, dim=0), torch.tensor([1.0, float("nan"), 4.5]), equal_nan=True)


def test_grpo_microbatch_train_step_masked_mean():
    adv = torch.tensor([[1.0], [-2.0]])
    logp = torch.tensor([[-1.0, -2.0, -3.0], [-1.0, -1.0, -1.0]], requires_grad=True)
    mask = torch.tensor([[True, True, False], [True, False, False]])
    loss, _ = grpo_microbatch_train_step(logp, mask, 2, "reinforce_with_baseline", advantages=adv)
    # Row 0: mean(1, 2) = 1.5; row 1: mean(-2) = -2. Batch mean -0.25, / 2 = -0.125.
    assert loss.item() == pytest.approx(-0.125)
    # d/dlogp: -A / (n_tokens_in_row * batch * grad_accum)
    expected = torch.tensor([[-1 / (2 * 2 * 2), -1 / (2 * 2 * 2), 0.0], [2 / (1 * 2 * 2), 0.0, 0.0]])
    torch.testing.assert_close(logp.grad, expected)


def test_grpo_microbatch_train_step_masked_normalize_and_clip_fraction():
    adv = torch.tensor([[1.0], [-2.0]])
    logp = torch.tensor([[-1.0, -2.0, -3.0], [-1.0, -1.0, -1.0]], requires_grad=True)
    old = logp.detach() - torch.tensor([[0.5, 0.0, 0.0], [0.0, 0.0, 0.0]])  # ratio e^0.5 on token (0, 0)
    mask = torch.tensor([[True, True, False], [True, False, False]])
    loss, meta = grpo_microbatch_train_step(
        logp, mask, 1, "grpo_clip", advantages=adv, old_log_probs=old, cliprange=0.2,
        length_normalization="masked_normalize", normalize_constant=4.0,
    )
    # Row 0: -(1.2 * 1) + -(1 * 1) = -2.2 ; row 1: -(1 * -2) = 2.  Each / 4, then batch mean.
    assert loss.item() == pytest.approx(((-2.2) / 4 + 2 / 4) / 2)
    # One of the three response tokens was clipped.
    assert meta["clip_fraction"].item() == pytest.approx(1 / 3)


def test_token_budget_microbatches():
    from alignment.grpo import token_budget_microbatches

    lengths = [10, 300, 20, 290, 15, 100]
    batches = token_budget_microbatches(list(range(6)), lengths, max_tokens=600)
    # Every index appears exactly once, and each microbatch's padded size fits the budget.
    assert sorted(i for b in batches for i in b) == list(range(6))
    for b in batches:
        assert len(b) * max(lengths[i] for i in b) <= 600
    # Sorted by length: the two long sequences end up together.
    assert sorted(batches[-1]) == [1, 3]
    # A single sequence longer than the budget still gets its own microbatch.
    assert token_budget_microbatches([0], [1000], 600) == [[0]]
