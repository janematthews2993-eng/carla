import math

import torch
from torch import nn

from slac.network.initializer import initialize_weight
from slac.utils import build_mlp, reparameterize

POLICY_LOG_STD_MIN = -2.85
POLICY_LOG_STD_MAX = -2.30
POLICY_LOG_STD_INIT = -2.55


def _initialize_policy_output(
    net,
    action_dim,
    accel_bias=0.22,
    log_std_bias=POLICY_LOG_STD_INIT,
):
    last = net._modules["last_linear"]
    with torch.no_grad():
        last.weight[:action_dim, :].zero_()
        last.bias[:action_dim].zero_()
        if action_dim > 0:
            accel_bias = max(-0.95, min(0.95, float(accel_bias)))
            last.bias[0].fill_(math.atanh(accel_bias))
        last.weight[action_dim:, :].zero_()
        last.bias[action_dim:].fill_(float(log_std_bias))


class LatentGaussianPolicy(nn.Module):#torch.jit.ScriptModule
    """
    Policy parameterized as diagonal gaussian distribution.
    """

    def __init__(self, action_shape, z1_dim, z2_dim, hidden_units=(256, 256)):
        super(LatentGaussianPolicy, self).__init__()

        # NOTE: Conv layers are shared with the latent model.
        self.net = build_mlp(
            input_dim=z1_dim+z2_dim,
            output_dim=2 * action_shape[0],
            hidden_units=hidden_units,
            hidden_activation=nn.LeakyReLU(inplace=True, negative_slope=0.2),
        ).apply(initialize_weight)
        _initialize_policy_output(self.net, action_shape[0])

    #@torch.jit.script_method
    def forward(self, feature_action):
        means = torch.chunk(self.net(feature_action), 2, dim=-1)[0]
        return torch.tanh(means)

    #@torch.jit.script_method
    def sample(self, feature_action):
        mean, log_std = torch.chunk(self.net(feature_action), 2, dim=-1)
        action, log_pi = reparameterize(
            mean, log_std.clamp(POLICY_LOG_STD_MIN, POLICY_LOG_STD_MAX)
        )
        return action, log_pi



class GaussianPolicy(nn.Module):
    """
    Policy parameterized as diagonal gaussian distribution.
    """

    def __init__(self, action_shape, num_sequences, feature_dim, hidden_units=(256, 256)):
        super(GaussianPolicy, self).__init__()

        # NOTE: Conv layers are shared with the latent model.
        self.net = build_mlp(
            input_dim=num_sequences * feature_dim + (num_sequences - 1) * action_shape[0],
            output_dim=2 * action_shape[0],
            hidden_units=(512,)+hidden_units,
            hidden_activation=nn.LeakyReLU(inplace=True, negative_slope=0.2),
        ).apply(initialize_weight)
        _initialize_policy_output(self.net, action_shape[0])

    #@torch.jit.script_method
    def forward(self, feature_action):
        means = torch.chunk(self.net(feature_action), 2, dim=-1)[0]
        return torch.tanh(means)

    #@torch.jit.script_method
    def sample(self, feature_action):
        mean, log_std = torch.chunk(self.net(feature_action), 2, dim=-1)
        action, log_pi = reparameterize(
            mean, log_std.clamp(POLICY_LOG_STD_MIN, POLICY_LOG_STD_MAX)
        )
        return action, log_pi

class TwinnedQNetwork(nn.Module):
    """
    Twinned Q networks.
    """

    def __init__(
        self,
        action_shape,
        z1_dim,
        z2_dim,
        hidden_units=(256, 256),
        disable_twin=False
    ):
        super(TwinnedQNetwork, self).__init__()

        self.net1 = build_mlp(
            input_dim=action_shape[0] + z1_dim + z2_dim,
            output_dim=1,
            hidden_units=hidden_units,
            hidden_activation=nn.LeakyReLU(inplace=True, negative_slope=0.2),
        ).apply(initialize_weight)
        if disable_twin:
            self.net2 = self.net1
        else:
            self.net2 = build_mlp(
                input_dim=action_shape[0] + z1_dim + z2_dim,
                output_dim=1,
                hidden_units=hidden_units,
                hidden_activation=nn.LeakyReLU(inplace=True, negative_slope=0.2),
            ).apply(initialize_weight)

    #@torch.jit.script_method
    def forward(self, z, action):
        x = torch.cat([z, action], dim=1)
        return self.net1(x), self.net2(x)

class SingleQNetwork(nn.Module):
    """
    Single Q networks.
    """

    def __init__(
        self,
        action_shape,
        z1_dim,
        z2_dim,
        hidden_units=(256, 256),
        init_output=0
    ):
        super(SingleQNetwork, self).__init__()

        self.net1 = build_mlp(
            input_dim=action_shape[0] + z1_dim + z2_dim,
            output_dim=1,
            hidden_units=hidden_units,
            hidden_activation=nn.LeakyReLU(inplace=True, negative_slope=0.2),
            output_activation = nn.LeakyReLU(inplace=True, negative_slope=0.01)
        ).apply(initialize_weight)

        torch.nn.init.constant_(self.net1._modules["last_linear"]._parameters["bias"], init_output)
      

    #@torch.jit.script_method
    def forward(self, z, action):
        x = torch.cat([z, action], dim=1)
        return self.net1(x)
    
class DoubleQNetwork(nn.Module):
    """
    Double Q networks.
    """

    def __init__(
        self,
        action_shape,
        z1_dim,
        z2_dim,
        hidden_units=(256, 256),
        init_output=0
    ):
        super(DoubleQNetwork, self).__init__()

        self.net1 = build_mlp(
            input_dim=action_shape[0] + z1_dim + z2_dim,
            output_dim=1,
            hidden_units=hidden_units,
            hidden_activation=nn.LeakyReLU(inplace=True, negative_slope=0.2),
            output_activation = nn.LeakyReLU(inplace=True, negative_slope=0.01)
        ).apply(initialize_weight)
        torch.nn.init.constant_(self.net1._modules["last_linear"]._parameters["bias"], init_output)

        self.net2 = build_mlp(
            input_dim=action_shape[0] + z1_dim + z2_dim,
            output_dim=1,
            hidden_units=hidden_units,
            hidden_activation=nn.LeakyReLU(inplace=True, negative_slope=0.2),
            output_activation = nn.LeakyReLU(inplace=True, negative_slope=0.01)
        ).apply(initialize_weight)

        torch.nn.init.constant_(self.net2._modules["last_linear"]._parameters["bias"], init_output)
      
    #@torch.jit.script_method
    def forward(self, z, action):
        x = torch.cat([z, action], dim=1)
        return self.net1(x), self.net2(x)
