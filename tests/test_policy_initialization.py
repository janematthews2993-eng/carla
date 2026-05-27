import torch

from slac.network.sac import GaussianPolicy, LatentGaussianPolicy


def test_latent_policy_initial_log_std_avoids_saturated_startup_actions():
    torch.manual_seed(0)
    policy = LatentGaussianPolicy((2,), 32, 256, (256, 256))
    z = torch.randn(4096, 288)

    mean, log_std = torch.chunk(policy.net(z), 2, dim=-1)
    action, _ = policy.sample(z)

    expected_mean = torch.tensor([0.48, 0.0])
    assert torch.allclose(torch.tanh(mean).mean(dim=0), expected_mean, atol=1e-6)
    assert torch.allclose(log_std, torch.full_like(log_std, -2.0))
    assert torch.mean((action.abs() > 0.95).float()).item() < 0.05
    assert torch.mean((torch.tanh(mean).abs() > 0.95).float()).item() < 0.05


def test_sequence_policy_initial_log_std_avoids_saturated_startup_actions():
    torch.manual_seed(0)
    policy = GaussianPolicy((2,), 8, 256, (256, 256))
    feature_action = torch.randn(4096, 8 * 256 + 7 * 2)

    mean, log_std = torch.chunk(policy.net(feature_action), 2, dim=-1)
    action, _ = policy.sample(feature_action)

    expected_mean = torch.tensor([0.48, 0.0])
    assert torch.allclose(torch.tanh(mean).mean(dim=0), expected_mean, atol=1e-6)
    assert torch.allclose(log_std, torch.full_like(log_std, -2.0))
    assert torch.mean((action.abs() > 0.95).float()).item() < 0.05
