import torch

from slac.network.sac import (
    POLICY_LOG_STD_INIT,
    POLICY_LOG_STD_MAX,
    POLICY_LOG_STD_MIN,
    GaussianPolicy,
    LatentGaussianPolicy,
)


def test_latent_policy_initial_log_std_avoids_saturated_startup_actions():
    torch.manual_seed(0)
    policy = LatentGaussianPolicy((2,), 32, 256, (256, 256))
    z = torch.randn(4096, 288)

    mean, log_std = torch.chunk(policy.net(z), 2, dim=-1)
    action, _ = policy.sample(z)

    expected_mean = torch.tensor([0.0, 0.0])
    assert torch.allclose(torch.tanh(mean).mean(dim=0), expected_mean, atol=1e-6)
    assert torch.allclose(log_std, torch.full_like(log_std, POLICY_LOG_STD_INIT))
    assert 0.18 < action.std().item() < 0.36
    assert torch.mean((action.abs() > 0.95).float()).item() < 0.05
    assert torch.mean((torch.tanh(mean).abs() > 0.95).float()).item() < 0.05


def test_sequence_policy_initial_log_std_avoids_saturated_startup_actions():
    torch.manual_seed(0)
    policy = GaussianPolicy((2,), 8, 256, (256, 256))
    feature_action = torch.randn(4096, 8 * 256 + 7 * 2)

    mean, log_std = torch.chunk(policy.net(feature_action), 2, dim=-1)
    action, _ = policy.sample(feature_action)

    expected_mean = torch.tensor([0.0, 0.0])
    assert torch.allclose(torch.tanh(mean).mean(dim=0), expected_mean, atol=1e-6)
    assert torch.allclose(log_std, torch.full_like(log_std, POLICY_LOG_STD_INIT))
    assert 0.18 < action.std().item() < 0.36
    assert torch.mean((action.abs() > 0.95).float()).item() < 0.05


def test_latent_policy_sample_clamps_high_log_std_for_formal_actor_control():
    torch.manual_seed(0)
    policy = LatentGaussianPolicy((2,), 32, 256, (256, 256))
    last = policy.net._modules["last_linear"]
    with torch.no_grad():
        last.weight.zero_()
        last.bias.zero_()
        last.bias[2:].fill_(2.0)

    z = torch.randn(4096, 288)
    action, _ = policy.sample(z)

    assert torch.mean((action.abs() > 0.95).float()).item() < 0.20
    assert 0.38 < action.std().item() < 0.75


def test_latent_policy_sample_clamps_low_log_std_for_formal_exploration():
    torch.manual_seed(0)
    policy = LatentGaussianPolicy((2,), 32, 256, (256, 256))
    last = policy.net._modules["last_linear"]
    with torch.no_grad():
        last.weight.zero_()
        last.bias.zero_()
        last.bias[2:].fill_(-4.0)

    z = torch.randn(4096, 288)
    action, _ = policy.sample(z)

    assert action.std().item() > 0.008
    assert torch.mean((action.abs() > 0.95).float()).item() < 0.05


def test_formal_policy_log_std_range_matches_actor_log_diagnostics():
    assert POLICY_LOG_STD_MIN == -4.50
    assert POLICY_LOG_STD_MAX == -0.75
