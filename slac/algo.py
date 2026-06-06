import inspect
import math
import os

import numpy as np
import torch
from torch.optim import Adam, SGD
from torch.optim.lr_scheduler import MultiStepLR
from slac.buffer import CostReplayBuffer, ReplayBuffer
from slac.network import GaussianPolicy, LatentModel, TwinnedQNetwork, DoubleQNetwork
from slac.network.latent import CostLatentModel
from slac.network.sac import LatentGaussianPolicy
from slac.utils import create_feature_actions, grad_false, soft_update
from collections import defaultdict
import torch.nn.functional
from torchvision.utils import make_grid, save_image

SAMPLE_DIR = "./samples_slac"
SAMPLE_LATENT_TEMPLATE = "sample-latent-{}.png"
LOSS_KLD = "loss/kld"
LOSS_REWARD = "loss/reward"
LOSS_IMAGE = "loss/image"
LOSS_CRITIC = "loss/critic"
LOSS_ACTOR = "loss/actor"
LOSS_ALPHA = "loss/alpha"
STATS_ALPHA = "stats/alpha"
STATS_ENTROPY = "stats/entropy"
LATENT_MODEL_FILE = "latent.pth"
ACTOR_MODEL_FILE = "actor.pth"
CRITIC_MODEL_FILE = "critic.pth"
SAFETY_CRITIC_MODEL_FILE = "safety_critic.pth"
MODEL_DIR_MISSING = "There are no model dir."
TORCH_LOAD_SUPPORTS_WEIGHTS_ONLY = "weights_only" in inspect.signature(torch.load).parameters


def _episode_horizon_from_config(action_repeat, episode_horizon):
    if episode_horizon is None:
        return int(math.ceil(1000.0 / float(action_repeat)))
    return max(1, int(math.ceil(float(episode_horizon))))


def _make_action_bounds(action_shape, action_low, action_high, device):
    if action_low is None:
        action_low = -np.ones(action_shape, dtype=np.float32)
    if action_high is None:
        action_high = np.ones(action_shape, dtype=np.float32)
    low_np = np.asarray(action_low, dtype=np.float32).reshape(action_shape)
    high_np = np.asarray(action_high, dtype=np.float32).reshape(action_shape)
    if np.any(high_np <= low_np):
        raise ValueError(f"Invalid action bounds: low={low_np} high={high_np}")
    low = torch.tensor(low_np, dtype=torch.float32, device=device)
    high = torch.tensor(high_np, dtype=torch.float32, device=device)
    return low_np, high_np, (high - low) * 0.5, (high + low) * 0.5


def _load_model_state(path, device):
    kwargs = {"map_location": device}
    if TORCH_LOAD_SUPPORTS_WEIGHTS_ONLY:
        kwargs["weights_only"] = True
    return torch.load(path, **kwargs)  # NOSONAR - loads project state_dict files only, with weights_only when available.


def _softplus_inverse_scalar(value):
    value = float(value)
    if value <= 1e-8:
        return -18.420680743952367
    if value > 20.0:
        return value
    return math.log(math.expm1(value))


def _formal_actor_lr(lr_sac, scale=1.0):
    return max(1e-8, float(lr_sac) * float(np.clip(scale, 1e-6, 1.0)))


def _formal_max_lagrange(action_prior_weight=0.0, online_replay_action_prior=False):
    formal_actor_path = (
        bool(online_replay_action_prior) or float(action_prior_weight) > 0.0
    )
    return 4.0 if formal_actor_path else 20.0


def _reset_policy_output_bias(policy, action_dim, log_std_bias, mean_biases=None):
    net = getattr(policy, "net", None)
    if net is None or "last_linear" not in net._modules:
        return False
    last = net._modules["last_linear"]
    action_dim = int(action_dim)
    if last.bias is None or last.bias.numel() < action_dim * 2:
        return False
    with torch.no_grad():
        if mean_biases is not None:
            mean_bias = torch.as_tensor(
                mean_biases,
                dtype=last.bias.dtype,
                device=last.bias.device,
            )
            if mean_bias.numel() != action_dim:
                return False
            mean_bias = torch.clamp(mean_bias, -0.95, 0.95)
            last.weight[:action_dim, :].zero_()
            last.bias[:action_dim].copy_(torch.atanh(mean_bias))
        last.weight[action_dim:, :].zero_()
        last.bias[action_dim:].fill_(float(log_std_bias))
    return True


def _set_policy_log_std_bias(policy, action_dim, log_std_bias):
    return _reset_policy_output_bias(policy, action_dim, log_std_bias)


class SlacAlgorithm:
    """
    Stochactic Latent Actor-Critic(SLAC).

    Paper: https://arxiv.org/abs/1907.00953
    """

    def __init__(
        self,  # NOSONAR - training configs are passed explicitly to preserve the public API.
        state_shape,
        action_shape,                         
        action_repeat,
        device,
        seed=0,
        gamma=0.99,
        batch_size_sac=256,
        batch_size_latent=32,
        buffer_size=10 ** 5,
        num_sequences=8,
        lr_sac=3e-4,
        formal_actor_lr_scale=1.0,
        lr_latent=1e-4,
        lr_lagrange=1e-3,
        feature_dim=256,
        z1_dim=32,
        z2_dim=256,
        hidden_units=(256, 256),
        tau=5e-3,
        record_interval = 1*10**3
    ):
        np.random.seed(seed)
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)

        # Replay buffer.
        self.buffer = ReplayBuffer(buffer_size, num_sequences, state_shape, action_shape, device)
        
        # Networks.
        self.actor = GaussianPolicy(action_shape, num_sequences, feature_dim, hidden_units).to(device)
        self.critic = TwinnedQNetwork(action_shape, z1_dim, z2_dim, hidden_units).to(device)
        self.critic_target = TwinnedQNetwork(action_shape, z1_dim, z2_dim, hidden_units).to(device)
        self.latent = LatentModel(state_shape, action_shape, feature_dim, z1_dim, z2_dim, hidden_units).to(device)
        soft_update(self.critic_target, self.critic, 1.0)
        grad_false(self.critic_target)

        # Target entropy is -|A|.
        self.target_entropy = -float(action_shape[0])
        # We optimize log(alpha) because alpha is always bigger than 0.
        self.log_alpha = torch.zeros(1, requires_grad=True, device=device, dtype=torch.float32)
        with torch.no_grad():
            self.alpha = self.log_alpha.exp()

        # Optimizers.
        self.optim_actor = Adam(self.actor.parameters(), lr=lr_sac, weight_decay=0.0)
        self.optim_critic = Adam(self.critic.parameters(), lr=lr_sac, weight_decay=0.0)
        self.optim_alpha = Adam([self.log_alpha], lr=lr_sac, weight_decay=0.0)
        self.optim_latent = Adam(self.latent.parameters(), lr=lr_latent, weight_decay=0.0)

        self.learning_steps_sac = 0
        self.learning_steps_latent = 0
        self.last_actor_update_applied = False
        self.state_shape = state_shape
        self.action_shape = action_shape
        self.action_repeat = action_repeat
        self.device = device
        self.gamma = gamma
        self.lr_sac = float(lr_sac)
        self.lr_latent = float(lr_latent)
        self.batch_size_sac = batch_size_sac
        self.batch_size_latent = batch_size_latent
        self.num_sequences = num_sequences
        self.tau = tau
        self.record_interval = record_interval

        self.epoch_costreturns = [0]
        self.epoch_rewardreturns = [0]
        self.episode_costreturn = 0
        self.episode_rewardreturn = 0

        self.scheds = []

        self.create_feature_actions = create_feature_actions

    def preprocess(self, ob):
        
        ob_state = ob.state
        state = {}
        state['camera'] = torch.tensor(ob_state['camera'], dtype=torch.uint8, device=self.device).float().div_(255.0)
        state['lidar'] = torch.tensor(ob_state['lidar'], dtype=torch.uint8, device=self.device).float().div_(255.0)
        state['birdeye'] = torch.tensor(ob_state['birdeye'], dtype=torch.uint8, device=self.device).float().div_(255.0)
        with torch.no_grad():
            feature = self.latent.get_features(state).view(1, -1)
        action = torch.tensor(ob.action, dtype=torch.float, device=self.device)
        feature_action = torch.cat([feature, action], dim=1)
        return feature_action

    def explore(self, ob):
        feature_action = self.preprocess(ob)
        with torch.no_grad():
            action = self.actor.sample(feature_action)[0]
        return action.cpu().numpy()[0]

    def exploit(self, ob):
        feature_action = self.preprocess(ob)
        with torch.no_grad():
            action = self.actor(feature_action)
        return action.cpu().numpy()[0]

    def step(self, env, ob, t, is_random, writer):
        del writer
        t += 1
        if is_random:
            action = env.action_space.sample()
        else:
            action = self.explore(ob)
        
        state, reward, done, _, info = env.step(action)
        cost = info["cost"]
        self.episode_costreturn += cost
        self.episode_rewardreturn += reward
        
        mask = False if t == env._max_episode_steps else done
        ob.append(state, action)

        self.buffer.append(action, reward, mask, state, done)

        if done:
            if not is_random:
                self.epoch_costreturns.append(self.episode_costreturn)
                self.epoch_rewardreturns.append(self.episode_rewardreturn)

            self.episode_costreturn = 0
            self.episode_rewardreturn = 0
            t = 0
            state, info = env.reset()
            ob.reset_episode(state)
            self.buffer.reset_episode(state)

        return t

    def update_latent(self, writer):
        self.learning_steps_latent += 1
        state_, action_, reward_, done_ = self.buffer.sample_latent(self.batch_size_latent)
        loss_kld, loss_image, loss_reward = self.latent.calculate_loss(state_, action_, reward_, done_)

        assert torch.isnan(loss_kld + loss_image + loss_reward).sum() == 0, print(loss_kld + loss_image + loss_reward)
        assert torch.isinf(loss_kld + loss_image + loss_reward).sum() == 0, print(loss_kld + loss_image + loss_reward)

        self.optim_latent.zero_grad()
        (loss_kld + loss_image + loss_reward).backward()
        self.optim_latent.step()

        if self.learning_steps_latent % self.record_interval == 0:
            x_concat = self.latent.sample_latent(state_, action_)
            sample_dir = getattr(self, "sample_dir", SAMPLE_DIR)
            os.makedirs(sample_dir, exist_ok=True)
            img_grid = make_grid(x_concat, nrow=self.num_sequences+1)
            save_image(img_grid, os.path.join(sample_dir, SAMPLE_LATENT_TEMPLATE.format(self.learning_steps_latent)))
            writer.add_image("sample_image", img_grid, global_step = self.learning_steps_latent)

        if self.learning_steps_latent % self.record_interval == 0:
            writer.add_scalar(LOSS_KLD, loss_kld.item(), self.learning_steps_latent)
            writer.add_scalar(LOSS_REWARD, loss_reward.item(), self.learning_steps_latent)
            writer.add_scalar(LOSS_IMAGE, loss_image.item(), self.learning_steps_latent)

    def update_sac(self, writer):
        self.learning_steps_sac += 1
        state_, action_, reward, done = self.buffer.sample_sac(self.batch_size_sac)
        z, next_z, action, feature_action, next_feature_action = self.prepare_batch(state_, action_)

        self.update_critic(z, next_z, action, next_feature_action, reward, done, writer)
        self.update_actor(z, feature_action, writer)
        soft_update(self.critic_target, self.critic, self.tau)

    def prepare_batch(self, state_, action_):
        with torch.no_grad():
            # f(1:t+1)
            feature_ = self.latent.get_features(state_)
            # z(1:t+1)
            z_ = torch.cat(self.latent.sample_posterior(feature_, action_)[2:4], dim=-1)

        # z(t), z(t+1)
        z, next_z = z_[:, -2], z_[:, -1]
        # a(t)
        action = action_[:, -1]
        # fa(t)=(x(1:t), a(1:t-1)), fa(t+1)=(x(2:t+1), a(2:t))
        feature_action, next_feature_action = self.create_feature_actions(feature_, action_)

        return z, next_z, action, feature_action, next_feature_action

    def update_critic(self, z, next_z, action, next_feature_action, reward, done, writer):
        curr_q1, curr_q2 = self.critic(z, action)
        with torch.no_grad():
            next_action, log_pi = self.actor.sample(next_feature_action)
            next_q1, next_q2 = self.critic_target(next_z, next_action)
            next_q = torch.min(next_q1, next_q2) - self.alpha * log_pi
        target_q = reward + (1.0 - done) * self.gamma * next_q
        loss_critic = (curr_q1 - target_q).pow_(2).mean() + (curr_q2 - target_q).pow_(2).mean()

        assert torch.isnan(loss_critic).sum() == 0, print(loss_critic)
        assert torch.isinf(loss_critic).sum() == 0, print(loss_critic)

        self.optim_critic.zero_grad()
        loss_critic.backward(retain_graph=False)
        self.optim_critic.step()

        if self.learning_steps_sac % self.record_interval == 0:
            writer.add_scalar(LOSS_CRITIC, loss_critic.item(), self.learning_steps_sac)

    def update_actor(self, z, feature_action, writer):
        action, log_pi = self.actor.sample(feature_action)
        q1, q2 = self.critic(z, action)
        loss_actor = -torch.mean(torch.min(q1, q2) - self.alpha * log_pi)
        loss_actor_base = loss_actor
        loss_prior = torch.zeros((), device=loss_actor.device, dtype=loss_actor.dtype)

        assert torch.isnan(loss_actor).sum() == 0, print(loss_actor)
        assert torch.isinf(loss_actor).sum() == 0, print(loss_actor)

        self.optim_actor.zero_grad()
        loss_actor.backward(retain_graph=False)
        self.optim_actor.step()

        with torch.no_grad():
            entropy = -log_pi.detach().mean()
        loss_alpha = -self.log_alpha * (self.target_entropy - entropy)

        self.optim_alpha.zero_grad()
        loss_alpha.backward(retain_graph=False)
        self.optim_alpha.step()
        with torch.no_grad():
            self.alpha = self.log_alpha.exp()
            self.last_loss_actor = float(loss_actor.detach().cpu().item())
            self.last_loss_actor_base = float(loss_actor_base.detach().cpu().item())
            self.last_loss_actor_prior = float(loss_prior.detach().cpu().item())
            self.last_loss_alpha = float(loss_alpha.detach().cpu().item())
            self.last_stats_alpha = float(self.alpha.detach().cpu().item())
            self.last_stats_entropy = float(entropy.detach().cpu().item())
        
        if self.learning_steps_sac % self.record_interval == 0:
            writer.add_scalar(LOSS_ACTOR, loss_actor.item(), self.learning_steps_sac)
            writer.add_scalar(
                "loss/actor_q_loss_scale",
                float(getattr(self, "last_formal_actor_q_loss_scale", 1.0)),
                self.learning_steps_sac,
            )
            writer.add_scalar(LOSS_ALPHA, loss_alpha.item(), self.learning_steps_sac)
            writer.add_scalar(STATS_ALPHA, self.alpha.item(), self.learning_steps_sac)
            writer.add_scalar(STATS_ENTROPY, entropy.item(), self.learning_steps_sac)
    
    def update_lag(self, t, writer):
        # Base SLAC has no Lagrange multiplier; safe variants override this hook.
        del t, writer
        return None

    def save_model(self, save_dir):
        os.makedirs(save_dir, exist_ok=True)
        # We don't save target network to reduce workloads.
        torch.save(self.latent.state_dict(), os.path.join(save_dir, LATENT_MODEL_FILE))
        torch.save(self.actor.state_dict(), os.path.join(save_dir, ACTOR_MODEL_FILE))
        torch.save(self.critic.state_dict(), os.path.join(save_dir, CRITIC_MODEL_FILE))

    def load_model(self, save_dir):
        if not os.path.exists(save_dir):
            raise ValueError(MODEL_DIR_MISSING)
        self.latent.load_state_dict(_load_model_state(os.path.join(save_dir, LATENT_MODEL_FILE), self.device))
        self.actor.load_state_dict(_load_model_state(os.path.join(save_dir, ACTOR_MODEL_FILE), self.device))
        self.critic.load_state_dict(_load_model_state(os.path.join(save_dir, CRITIC_MODEL_FILE), self.device))

class LatentPolicySlac:
    """
    Latent-based SLAC algorithm.
    """


    def __init__(
        self,  # NOSONAR - training configs are passed explicitly to preserve the public API.
        state_shape,
        action_shape,                         
        action_repeat,
        device,
        seed=0,
        gamma=0.99,
        batch_size_sac=256,
        batch_size_latent=32,
        buffer_size=10 ** 5,
        num_sequences=8,
        lr_sac=3e-4,
        lr_latent=1e-4,
        lr_lagrange=1e-3,
        feature_dim=256,
        z1_dim=32,
        z2_dim=256,
        hidden_units=(256, 256),
        tau=5e-3,
        record_interval = 1*10**3
    ):
        np.random.seed(seed)
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)

        # Replay buffer.
        self.buffer = ReplayBuffer(buffer_size, num_sequences, state_shape, action_shape, device)
        
        # Networks.
        self.actor = LatentGaussianPolicy(action_shape, z1_dim, z2_dim, hidden_units).to(device)
        self.critic = TwinnedQNetwork(action_shape, z1_dim, z2_dim, hidden_units).to(device)
        self.critic_target = TwinnedQNetwork(action_shape, z1_dim, z2_dim, hidden_units).to(device)
        self.latent = LatentModel(state_shape, action_shape, feature_dim, z1_dim, z2_dim, hidden_units).to(device)
        soft_update(self.critic_target, self.critic, 1.0)
        grad_false(self.critic_target)

        # Target entropy is -|A|.
        self.target_entropy = -float(action_shape[0])
        # We optimize log(alpha) because alpha is always bigger than 0.
        self.log_alpha = torch.zeros(1, requires_grad=True, device=device, dtype=torch.float32)
        with torch.no_grad():
            self.alpha = self.log_alpha.exp()

        # Optimizers.
        self.optim_actor = Adam(self.actor.parameters(), lr=lr_sac, weight_decay=0.0)
        self.optim_critic = Adam(self.critic.parameters(), lr=lr_sac, weight_decay=0.0)
        self.optim_alpha = Adam([self.log_alpha], lr=lr_sac, weight_decay=0.0)
        self.optim_latent = Adam(self.latent.parameters(), lr=lr_latent, weight_decay=0.0)

        self.learning_steps_sac = 0
        self.learning_steps_latent = 0
        self.state_shape = state_shape
        self.action_shape = action_shape
        self.action_repeat = action_repeat
        self.device = device
        self.gamma = gamma
        self.lr_sac = float(lr_sac)
        self.lr_latent = float(lr_latent)
        self.batch_size_sac = batch_size_sac
        self.batch_size_latent = batch_size_latent
        self.num_sequences = num_sequences
        self.tau = tau
        self.record_interval = record_interval

        self.epoch_costreturns = [0]
        self.epoch_rewardreturns = [0]
        self.episode_costreturn = 0
        self.episode_rewardreturn = 0

        self.scheds = []

        self.create_feature_actions = create_feature_actions
        self.z1 = None
        self.z2 = None
    
    def preprocess(self, ob):
       
        ob_laststate = ob.last_state
        state = {}
        # state expand seq dim
        state['camera'] = torch.tensor(ob_laststate['camera'], dtype=torch.uint8, device=self.device).float().div_(255.0).unsqueeze_(0)
        state['lidar'] = torch.tensor(ob_laststate['lidar'], dtype=torch.uint8, device=self.device).float().div_(255.0).unsqueeze_(0)
        state['birdeye'] = torch.tensor(ob_laststate['birdeye'], dtype=torch.uint8, device=self.device).float().div_(255.0).unsqueeze_(0)
        with torch.no_grad():
            feature = self.latent.get_features(state)
        # state expand batch dim, seq dim
        action = torch.tensor(ob.last_action, dtype=torch.float, device=self.device).unsqueeze(0).unsqueeze(0)
            
        if self.z2 is None:
            z1_mean, z1_std = self.latent.z1_posterior_init(feature)
            self.z1 = z1_mean + torch.randn_like(z1_std) * z1_std
            z2_mean, z2_std = self.latent.z2_posterior_init(self.z1)
            self.z2 = z2_mean + torch.randn_like(z2_std) * z2_std
        else:
            z1_mean, z1_std = self.latent.z1_posterior(torch.cat([feature, self.z2, action], dim=-1))
            self.z1 = z1_mean + torch.randn_like(z1_std) * z1_std
            # q(z2(t) | z1(t), z2(t-1), a(t-1))
            z2_mean, z2_std = self.latent.z2_posterior(torch.cat([self.z1, self.z2, action], dim=-1))
            self.z2 = z2_mean + torch.randn_like(z2_std) * z2_std
        
        return torch.cat([self.z1,self.z2],dim=-1)
    
    def explore(self, ob):
        z = self.preprocess(ob)
        with torch.no_grad():
            action = self.actor.sample(z)[0][0] # output0 batch0
        return action.cpu().numpy()[0]# sequence0

    def exploit(self, ob):
        z = self.preprocess(ob)
        with torch.no_grad():
            action = self.actor(z)
        return action.cpu().numpy()[0][0]# batch0 sequence0

    def step(self, env, ob, t, is_random, writer):
        del writer
        t += 1
        if is_random:
            action = env.action_space.sample()
        else:
            action = self.explore(ob)
        
        state, reward, done, _, info = env.step(action)
        cost = info["cost"]
        self.episode_costreturn += cost
        self.episode_rewardreturn += reward
        
        mask = False if t == env._max_episode_steps else done
        ob.append(state, action)

        self.buffer.append(action, reward, mask, state, done)

        if done:
            if not is_random:
                self.epoch_costreturns.append(self.episode_costreturn)
                self.epoch_rewardreturns.append(self.episode_rewardreturn)

            self.episode_costreturn = 0
            self.episode_rewardreturn = 0
            t = 0
            state, info = env.reset()
            ob.reset_episode(state)
            self.buffer.reset_episode(state)

        return t

    def update_latent(self, writer):
        self.learning_steps_latent += 1
        state_, action_, reward_, done_ = self.buffer.sample_latent(self.batch_size_latent)
        loss_kld, loss_image, loss_reward = self.latent.calculate_loss(state_, action_, reward_, done_)

        assert torch.isnan(loss_kld + loss_image + loss_reward).sum() == 0, print(loss_kld + loss_image + loss_reward)
        assert torch.isinf(loss_kld + loss_image + loss_reward).sum() == 0, print(loss_kld + loss_image + loss_reward)

        self.optim_latent.zero_grad()
        (loss_kld + loss_image + loss_reward).backward()
        self.optim_latent.step()

        if self.learning_steps_latent % self.record_interval == 0:
            x_concat = self.latent.sample_latent(state_, action_)
            sample_dir = getattr(self, "sample_dir", SAMPLE_DIR)
            os.makedirs(sample_dir, exist_ok=True)
            img_grid = make_grid(x_concat, nrow=self.num_sequences+1)
            save_image(img_grid, os.path.join(sample_dir, SAMPLE_LATENT_TEMPLATE.format(self.learning_steps_latent)))
            writer.add_image("sample_image", img_grid, global_step = self.learning_steps_latent)

        if self.learning_steps_latent % self.record_interval == 0:
            writer.add_scalar(LOSS_KLD, loss_kld.item(), self.learning_steps_latent)
            writer.add_scalar(LOSS_REWARD, loss_reward.item(), self.learning_steps_latent)
            writer.add_scalar(LOSS_IMAGE, loss_image.item(), self.learning_steps_latent)

    def update_sac(self, writer):
        self.learning_steps_sac += 1
        state_, action_, reward, done = self.buffer.sample_sac(self.batch_size_sac)
        z, next_z, action, feature_action, next_feature_action = self.prepare_batch(state_, action_)

        self.update_critic(z, next_z, action, next_feature_action, reward, done, writer)
        self.update_actor(z, feature_action, writer)
        soft_update(self.critic_target, self.critic, self.tau)

    def prepare_batch(self, state_, action_):
        with torch.no_grad():
            # f(1:t+1)
            feature_ = self.latent.get_features(state_)
            # z(1:t+1)
            z_ = torch.cat(self.latent.sample_posterior(feature_, action_)[2:4], dim=-1)

        # z(t), z(t+1)
        z, next_z = z_[:, -2], z_[:, -1]
        # a(t)
        action = action_[:, -1]
        # fa(t)=(x(1:t), a(1:t-1)), fa(t+1)=(x(2:t+1), a(2:t))
        feature_action, next_feature_action = self.create_feature_actions(feature_, action_)

        return z, next_z, action, feature_action, next_feature_action

    def update_critic(self, z, next_z, action, next_feature_action, reward, done, writer):
        del next_feature_action
        curr_q1, curr_q2 = self.critic(z, action)
        with torch.no_grad():
            next_action, log_pi = self.actor.sample(next_z)
            next_q1, next_q2 = self.critic_target(next_z, next_action)
            next_q = torch.min(next_q1, next_q2) - self.alpha * log_pi
        target_q = reward + (1.0 - done) * self.gamma * next_q
        loss_critic = (curr_q1 - target_q).pow_(2).mean() + (curr_q2 - target_q).pow_(2).mean()

        assert torch.isnan(loss_critic).sum() == 0, print(loss_critic)
        assert torch.isinf(loss_critic).sum() == 0, print(loss_critic)

        self.optim_critic.zero_grad()
        loss_critic.backward(retain_graph=False)
        self.optim_critic.step()

        if self.learning_steps_sac % self.record_interval == 0:
            writer.add_scalar(LOSS_CRITIC, loss_critic.item(), self.learning_steps_sac)

    def update_actor(self, z, feature_action, writer):
        del feature_action
        action, log_pi = self.actor.sample(z)
        q1, q2 = self.critic(z, action)
        loss_actor = -torch.mean(torch.min(q1, q2) - self.alpha * log_pi)
        loss_actor_base = loss_actor
        loss_prior = torch.zeros((), device=loss_actor.device, dtype=loss_actor.dtype)

        self.optim_actor.zero_grad()
        loss_actor.backward(retain_graph=False)
        self.optim_actor.step()

        with torch.no_grad():
            entropy = -log_pi.detach().mean()
        loss_alpha = -self.log_alpha * (self.target_entropy - entropy)

        self.optim_alpha.zero_grad()
        loss_alpha.backward(retain_graph=False)
        self.optim_alpha.step()
        with torch.no_grad():
            self.alpha = self.log_alpha.exp()
            self.last_loss_actor = float(loss_actor.detach().cpu().item())
            self.last_loss_actor_base = float(loss_actor_base.detach().cpu().item())
            self.last_loss_actor_prior = float(loss_prior.detach().cpu().item())
            self.last_loss_alpha = float(loss_alpha.detach().cpu().item())
            self.last_stats_alpha = float(self.alpha.detach().cpu().item())
            self.last_stats_entropy = float(entropy.detach().cpu().item())
        
        if self.learning_steps_sac % self.record_interval == 0:
            writer.add_scalar(LOSS_ACTOR, loss_actor.item(), self.learning_steps_sac)
            writer.add_scalar(LOSS_ALPHA, loss_alpha.item(), self.learning_steps_sac)
            writer.add_scalar(STATS_ALPHA, self.alpha.item(), self.learning_steps_sac)
            writer.add_scalar(STATS_ENTROPY, entropy.item(), self.learning_steps_sac)
    
    def update_lag(self, t, writer):
        # This latent-policy variant has no Lagrange multiplier; safe variants override this hook.
        del t, writer
        return None

    def save_model(self, save_dir):
        os.makedirs(save_dir, exist_ok=True)
        # We don't save target network to reduce workloads.
        torch.save(self.latent.state_dict(), os.path.join(save_dir, LATENT_MODEL_FILE))
        torch.save(self.actor.state_dict(), os.path.join(save_dir, ACTOR_MODEL_FILE))
        torch.save(self.critic.state_dict(), os.path.join(save_dir, CRITIC_MODEL_FILE))

    def load_model(self, save_dir):
        if not os.path.exists(save_dir):
            raise ValueError(MODEL_DIR_MISSING)
        self.latent.load_state_dict(_load_model_state(os.path.join(save_dir, LATENT_MODEL_FILE), self.device))
        self.actor.load_state_dict(_load_model_state(os.path.join(save_dir, ACTOR_MODEL_FILE), self.device))
        self.critic.load_state_dict(_load_model_state(os.path.join(save_dir, CRITIC_MODEL_FILE), self.device))

class SafetyCriticSlacAlgorithm:
    """
    History-based safe SLAC algorithm.
    """

    def __init__(
        self,  # NOSONAR - training configs are passed explicitly to preserve the public API.
        state_shape,
        action_shape,                         
        action_repeat,
        device,
        seed=0,
        gamma=0.99,
        gamma_c=0.995,
        batch_size_sac=256,
        batch_size_latent=32,
        buffer_size=10 ** 5,
        num_sequences=8,
        lr_sac=3e-4,
        lr_latent=1e-4,
        lr_lagrange=1e-3,
        feature_dim=256,
        z1_dim=32,
        z2_dim=256,
        hidden_units=(256, 256),
        tau=5e-3,
        start_alpha=3.3e-4,
        start_lagrange=2.5e-2,
        grad_clip_norm=10.0,
        image_noise=0.1,
        budget = 25,
        cost_training_enabled=True,
        record_interval = 1*10**3,
        episode_horizon=None,
        action_low=None,
        action_high=None,
        formal_action_warmup_steps=0,
        formal_initial_steer_limit=1.0,
        formal_steer_limit=1.0,
        formal_steer_throttle_threshold=1.0,
        formal_steer_throttle_cap=1.0,
        formal_min_start_accel=0.0,
        formal_min_start_accel_steps=0,
        formal_failure_recovery_accel_limit_multiplier=1.0,
        formal_low_progress_min_accel=0.0,
        formal_low_progress_speed_threshold_mps=0.8,
        formal_low_progress_progress_epsilon_m=0.03,
        formal_action_prior_weight=0.0,
        formal_bc_loss_weight=1.0,
        formal_bc_accel_loss_weight=1.0,
        formal_bc_steer_loss_weight=1.0,
        formal_bc_quality_weight_enabled=False,
        formal_bc_quality_reward_scale=400.0,
        formal_bc_quality_reward_bonus=0.0,
        formal_bc_quality_cost_scale=80.0,
        formal_bc_quality_min_weight=0.1,
        formal_bc_quality_max_weight=5.0,
        formal_replay_action_prior_mse_weight=0.25,
        formal_replay_action_prior_steer_weight=1.0,
        formal_replay_action_prior_steer_center_weight=0.03,
        formal_action_prior_decay_start_steps=0,
        formal_action_prior_decay_steps=1,
        formal_action_prior_retention_floor=0.25,
        formal_action_prior_early_boost=1.0,
        formal_action_prior_guard_boost=1.0,
        formal_action_prior_bc_scale=0.25,
        formal_replay_action_prior_early_boost=0.0,
        formal_actor_cost_ramp_start_steps=0,
        formal_actor_cost_ramp_steps=1,
        formal_actor_early_lagrange_cap=0.35,
        formal_actor_final_lagrange_cap=1.50,
        formal_actor_guard_lagrange_cap=0.25,
        formal_online_replay_action_prior=False,
        formal_adaptive_action_envelope=False,
        formal_actor_update_start_steps=0,
        formal_actor_update_interval=1,
        formal_critic_update_interval=1,
        formal_latent_update_interval=1,
        formal_actor_q_loss_start_scale=1.0,
        formal_actor_q_loss_ramp_steps=0,
    ):
        np.random.seed(seed)
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)

        self.cost_training_enabled = bool(cost_training_enabled)
        self.budget_undiscounted = budget
        self.steps = _episode_horizon_from_config(action_repeat, episode_horizon)
        self.budget = budget * (1 - gamma_c ** self.steps) / (1 - gamma_c) / self.steps

        # Replay buffer.
        self.buffer = CostReplayBuffer(buffer_size, num_sequences, state_shape, action_shape, device)
        self.grad_clip_norm = grad_clip_norm
        # Networks.
        
        self.actor = GaussianPolicy(action_shape, num_sequences, feature_dim, hidden_units)
        self.critic = TwinnedQNetwork(action_shape, z1_dim, z2_dim, hidden_units)
        self.critic_target = TwinnedQNetwork(action_shape, z1_dim, z2_dim, hidden_units)
        self.safety_critic = DoubleQNetwork(action_shape, z1_dim, z2_dim, hidden_units, init_output=self.budget)
        self.safety_critic_target = DoubleQNetwork(action_shape, z1_dim, z2_dim, hidden_units, init_output=self.budget)

        self.latent = CostLatentModel(state_shape, action_shape, feature_dim, z1_dim, z2_dim, hidden_units, image_noise=image_noise)
        soft_update(self.critic_target, self.critic, 1.0)
        soft_update(self.safety_critic_target, self.safety_critic, 1.0)
        
        parts = [(self.actor, None, "actor"),
        (self.critic, None, "critic"),
        (self.critic_target, None, "critic_target"),
        (self.safety_critic, None, "safety_critic"),
        (self.safety_critic_target, None, "safety_critic_target"),
        (self.latent, None, "latent")]
        for model, _, name in parts:
            model.to(device)
            if "target" not in name:
                model.train()

        grad_false(self.critic_target)
        grad_false(self.safety_critic_target)

        # Target entropy is -|A|.
        self.target_entropy = -np.prod(action_shape)
        # We optimize log(alpha) because alpha is always bigger than 0.
        self.start_alpha = float(start_alpha)
        self.log_alpha = torch.tensor([np.log(self.start_alpha)], requires_grad=True, device=device, dtype=torch.float32)
        with torch.no_grad():
            self.alpha = self.log_alpha.exp()
        
        self.max_lagrange = _formal_max_lagrange(
            formal_action_prior_weight,
            formal_online_replay_action_prior,
        )
        start_lagrange = min(max(float(start_lagrange), 1e-8), self.max_lagrange)
        self.raw_lag = torch.tensor([_softplus_inverse_scalar(start_lagrange)], requires_grad=True, device=device, dtype=torch.float32)
        with torch.no_grad():
            self.lagrange = torch.nn.functional.softplus(self.raw_lag)

        # Optimizers.
        self.optim_actor = Adam(
            self.actor.parameters(),
            lr=_formal_actor_lr(lr_sac, formal_actor_lr_scale),
            weight_decay=0.0,
        )
        self.optim_critic = Adam(self.critic.parameters(), lr=lr_sac, weight_decay=0.0)
        self.optim_safety_critic = Adam(self.safety_critic.parameters(), lr=lr_sac, weight_decay=0.0)
        self.optim_alpha = Adam([self.log_alpha], lr=lr_sac, weight_decay=0.0)
        self.lr_lagrange = float(lr_lagrange)
        self.optim_lagrange = SGD(
            [self.raw_lag],
            lr=self.lr_lagrange,
            momentum=0.0,
            weight_decay=0.0,
        )
        self.optim_latent = Adam(self.latent.parameters(), lr=lr_latent, weight_decay=0.0)

        self.sched_actor = MultiStepLR(self.optim_actor, milestones=[400], gamma=0.5)
        self.sched_critic = MultiStepLR(self.optim_critic, milestones=[400], gamma=0.5)
        self.sched_safety_critic = MultiStepLR(self.optim_safety_critic, milestones=[400], gamma=0.5)
        self.sched_alpha = MultiStepLR(self.optim_alpha, milestones=[400], gamma=0.5)
        self.sched_lagrange = MultiStepLR(self.optim_lagrange, milestones=[400], gamma=0.5)
        self.sched_latent = MultiStepLR(self.optim_latent, milestones=[400], gamma=0.5)
        self.scheds = [self.sched_actor, self.sched_critic, self.sched_safety_critic, self.sched_alpha, self.sched_lagrange, self.sched_latent]
        
        self.learning_steps_sac = 0
        self.learning_steps_latent = 0
        self.state_shape = state_shape
        self.action_shape = action_shape
        self.action_repeat = action_repeat
        self.device = device
        self.gamma = gamma
        self.gamma_c = gamma_c
        self.lr_sac = float(lr_sac)
        self.formal_actor_lr_scale = float(np.clip(formal_actor_lr_scale, 1e-6, 1.0))
        self.lr_latent = float(lr_latent)
        self.batch_size_sac = batch_size_sac
        self.batch_size_latent = batch_size_latent
        self.num_sequences = num_sequences
        self.tau = tau
        self.record_interval = record_interval
        self.random_action = np.zeros(action_shape, dtype=np.float32)
        if len(self.random_action) > 0:
            self.random_action[0] = 0.65
        (
            self.action_low_np,
            self.action_high_np,
            self.action_scale,
            self.action_bias,
        ) = _make_action_bounds(action_shape, action_low, action_high, device)
        self.last_raw_policy_action = None
        self.last_unshaped_policy_action = None
        self.last_scaled_policy_action = None
        self.last_policy_low_progress_context = False
        self.formal_env_step = 0
        self.formal_recovery_q_loss_multiplier = 1.0
        self.formal_recovery_steer_limit_multiplier = 1.0
        self.formal_recovery_accel_limit_multiplier = float(
            np.clip(float(formal_failure_recovery_accel_limit_multiplier), 0.0, 1.0)
        )
        self.formal_action_warmup_steps = max(0, int(formal_action_warmup_steps))
        self.formal_initial_steer_limit = float(
            np.clip(abs(float(formal_initial_steer_limit)), 0.0, 1.0)
        )
        self.formal_steer_limit = float(
            np.clip(abs(float(formal_steer_limit)), 0.0, 1.0)
        )
        self.formal_steer_throttle_threshold = float(
            np.clip(abs(float(formal_steer_throttle_threshold)), 0.0, 1.0)
        )
        self.formal_steer_throttle_cap = float(
            np.clip(float(formal_steer_throttle_cap), -1.0, 1.0)
        )
        self.formal_min_start_accel = float(
            np.clip(float(formal_min_start_accel), 0.0, 1.0)
        )
        self.formal_min_start_accel_steps = max(0, int(formal_min_start_accel_steps))
        self.formal_low_progress_min_accel = float(
            np.clip(float(formal_low_progress_min_accel), 0.0, 1.0)
        )
        self.formal_low_progress_speed_threshold_mps = max(
            0.0,
            float(formal_low_progress_speed_threshold_mps),
        )
        self.formal_low_progress_progress_epsilon_m = max(
            0.0,
            float(formal_low_progress_progress_epsilon_m),
        )
        self.formal_action_prior_weight = max(0.0, float(formal_action_prior_weight))
        self.formal_bc_loss_weight = max(0.0, float(formal_bc_loss_weight))
        self.formal_bc_accel_loss_weight = max(
            0.0,
            float(formal_bc_accel_loss_weight),
        )
        self.formal_bc_steer_loss_weight = max(
            0.0,
            float(formal_bc_steer_loss_weight),
        )
        self.formal_bc_quality_weight_enabled = bool(
            formal_bc_quality_weight_enabled
        )
        self.formal_bc_quality_reward_scale = max(
            1e-6,
            float(formal_bc_quality_reward_scale),
        )
        self.formal_bc_quality_reward_bonus = max(
            0.0,
            float(formal_bc_quality_reward_bonus),
        )
        self.formal_bc_quality_cost_scale = max(
            1e-6,
            float(formal_bc_quality_cost_scale),
        )
        self.formal_bc_quality_min_weight = max(
            1e-6,
            float(formal_bc_quality_min_weight),
        )
        self.formal_bc_quality_max_weight = max(
            self.formal_bc_quality_min_weight,
            float(formal_bc_quality_max_weight),
        )
        self.formal_replay_action_prior_mse_weight = max(
            0.0,
            float(formal_replay_action_prior_mse_weight),
        )
        self.formal_replay_action_prior_steer_weight = max(
            0.0,
            float(formal_replay_action_prior_steer_weight),
        )
        self.formal_replay_action_prior_steer_center_weight = max(
            0.0,
            float(formal_replay_action_prior_steer_center_weight),
        )
        self.formal_action_prior_decay_start_steps = max(
            0,
            int(formal_action_prior_decay_start_steps),
        )
        self.formal_action_prior_decay_steps = max(
            1,
            int(formal_action_prior_decay_steps),
        )
        self.formal_action_prior_retention_floor = float(
            np.clip(float(formal_action_prior_retention_floor), 0.0, 1.0)
        )
        self.formal_action_prior_early_boost = max(
            0.0,
            float(formal_action_prior_early_boost),
        )
        self.formal_action_prior_guard_boost = max(
            0.0,
            float(formal_action_prior_guard_boost),
        )
        self.formal_action_prior_bc_scale = max(
            0.0,
            float(formal_action_prior_bc_scale),
        )
        self.formal_replay_action_prior_early_boost = max(
            0.0,
            float(formal_replay_action_prior_early_boost),
        )
        self.formal_actor_cost_ramp_start_steps = max(
            0,
            int(formal_actor_cost_ramp_start_steps),
        )
        self.formal_actor_cost_ramp_steps = max(
            1,
            int(formal_actor_cost_ramp_steps),
        )
        self.formal_actor_early_lagrange_cap = max(
            0.0,
            float(formal_actor_early_lagrange_cap),
        )
        self.formal_actor_final_lagrange_cap = max(
            self.formal_actor_early_lagrange_cap,
            float(formal_actor_final_lagrange_cap),
        )
        self.formal_actor_guard_lagrange_cap = max(
            0.0,
            float(formal_actor_guard_lagrange_cap),
        )
        self.formal_online_replay_action_prior = bool(
            formal_online_replay_action_prior
        )
        self.formal_adaptive_action_envelope = bool(
            formal_adaptive_action_envelope
        )
        self.formal_actor_update_start_steps = max(
            0,
            int(formal_actor_update_start_steps),
        )
        self.formal_actor_update_interval = max(
            1,
            int(formal_actor_update_interval),
        )
        self.formal_critic_update_interval = max(
            1,
            int(formal_critic_update_interval),
        )
        self.formal_latent_update_interval = max(
            1,
            int(formal_latent_update_interval),
        )
        self.formal_actor_q_loss_start_scale = float(
            np.clip(float(formal_actor_q_loss_start_scale), 1e-6, 1.0)
        )
        self.formal_actor_q_loss_ramp_steps = max(
            0,
            int(formal_actor_q_loss_ramp_steps),
        )
        self.last_formal_actor_q_loss_scale = self.formal_actor_q_loss_start_scale
        self.formal_online_sac_updates = 0

        self.epoch_costreturns = []
        self.epoch_rewardreturns = []
        self.episode_costreturn = 0
        self.episode_rewardreturn = 0
        self.episode_length = 0
        self.target_cost_rate = float(self.budget_undiscounted) / float(max(1, self.steps))
        self.cost_rate_ema_beta = 0.02
        self.cost_rate_ema = self.target_cost_rate
        self.lagrange_observed_cost_rate = self.target_cost_rate
        self.last_episode_cost_rate = None
        self.last_info = {}
        self.last_episode_summary = None
        self.last_collection_curriculum_info = {}
        self.formal_random_exploration_active = False
        self.formal_actor_health_guard_active = False
        self.last_actor_update_applied = False
        self.last_loss_actor = None
        self.last_loss_actor_base = None
        self.last_loss_actor_prior = None
        self.last_loss_alpha = None
        self.last_stats_alpha = float(self.alpha.detach().cpu().item())
        self.last_stats_entropy = None
        self.last_loss_critic = None
        self.last_loss_latent_kld = None
        self.last_loss_latent_reward = None
        self.last_loss_latent_image = None
        self.last_loss_latent_cost = None
        
        self.loss_averages = defaultdict(lambda : 0)

        self.create_feature_actions = create_feature_actions

    def _scale_action_tensor(self, action):
        return action * self.action_scale + self.action_bias

    def reset_policy_log_std(self, log_std_bias):
        return _set_policy_log_std_bias(
            self.actor,
            int(np.prod(self.action_shape)),
            log_std_bias,
        )

    def reset_policy_output(self, log_std_bias, mean_biases=None):
        return _reset_policy_output_bias(
            self.actor,
            int(np.prod(self.action_shape)),
            log_std_bias,
            mean_biases,
        )

    def _unscale_action_tensor(self, action):
        return torch.clamp((action - self.action_bias) / self.action_scale, -1.0, 1.0)

    def _scale_action_np(self, action):
        action = np.asarray(action, dtype=np.float32)
        scaled = action * self.action_scale.detach().cpu().numpy() + self.action_bias.detach().cpu().numpy()
        return np.clip(scaled, self.action_low_np, self.action_high_np)

    def set_formal_env_step(self, step):
        self.formal_env_step = max(0, int(step))

    def set_formal_recovery_multipliers(
        self,
        q_loss_multiplier=1.0,
        steer_limit_multiplier=1.0,
        accel_limit_multiplier=1.0,
    ):
        self.formal_recovery_q_loss_multiplier = float(
            np.clip(float(q_loss_multiplier), 0.0, 1.0)
        )
        self.formal_recovery_steer_limit_multiplier = float(
            np.clip(float(steer_limit_multiplier), 0.0, 1.0)
        )
        self.formal_recovery_accel_limit_multiplier = float(
            np.clip(float(accel_limit_multiplier), 0.0, 1.0)
        )

    def _formal_warmup_fraction(self):
        if self.formal_action_warmup_steps <= 0:
            return 1.0
        return float(
            np.clip(
                float(self.formal_env_step) / float(self.formal_action_warmup_steps),
                0.0,
                1.0,
            )
        )

    def _current_formal_steer_limit(self):
        fraction = self._formal_warmup_fraction()
        base = float(
            self.formal_initial_steer_limit
            + fraction * (self.formal_steer_limit - self.formal_initial_steer_limit)
        )
        multiplier = float(
            np.clip(
                getattr(self, "formal_recovery_steer_limit_multiplier", 1.0),
                0.0,
                1.0,
            )
        )
        return float(np.clip(base * multiplier, 0.0, 1.0))

    def _current_formal_min_start_accel(self):
        steps = int(getattr(self, "formal_min_start_accel_steps", 0))
        if steps <= 0:
            return 0.0
        base = float(getattr(self, "formal_min_start_accel", 0.0))
        if base <= 0.0:
            return 0.0
        fraction = float(np.clip(float(self.formal_env_step) / float(steps), 0.0, 1.0))
        return float(base * (1.0 - fraction))

    def _formal_env_accel_to_raw_np(self, env_accel):
        scale = float(self.action_scale.detach().cpu().numpy()[0])
        bias = float(self.action_bias.detach().cpu().numpy()[0])
        if abs(scale) < 1e-6:
            return 0.0
        return float(np.clip((float(env_accel) - bias) / scale, -1.0, 1.0))

    def _formal_adaptive_action_envelope(self, base_steer_limit, base_throttle_cap):
        return {
            "active": False,
            "steer_limit": float(base_steer_limit),
            "throttle_cap": float(base_throttle_cap),
            "route_error_pressure": 0.0,
        }

    def _formal_low_speed_no_progress_context(self):
        info = getattr(self, "last_info", {}) or {}
        try:
            speed = float(info.get("speed_mps", info.get("ego_speed_mps", np.inf)))
        except (TypeError, ValueError):
            speed = np.inf
        try:
            progress = float(info.get("route_progress_delta", 0.0))
        except (TypeError, ValueError):
            progress = 0.0
        stopped = bool(info.get("ego_is_stopped", False))
        speed_threshold = float(
            getattr(self, "formal_low_progress_speed_threshold_mps", 0.8)
        )
        progress_epsilon = float(
            getattr(self, "formal_low_progress_progress_epsilon_m", 0.03)
        )
        return (speed < speed_threshold and progress < progress_epsilon) or stopped

    def _apply_formal_action_safety_np(self, raw_action):
        unshaped = np.asarray(raw_action, dtype=np.float32).copy()
        raw = np.clip(unshaped, -1.0, 1.0).astype(np.float32, copy=False)
        warmup_fraction = self._formal_warmup_fraction()
        base_steer_limit = float(np.clip(self._current_formal_steer_limit(), 0.0, 1.0))
        initial_throttle_cap = float(
            np.clip(self.formal_steer_throttle_cap, 0.0, 1.0)
        )
        base_throttle_cap = float(
            initial_throttle_cap
            + warmup_fraction * (1.0 - initial_throttle_cap)
        )
        recovery_accel_multiplier = float(
            np.clip(
                getattr(self, "formal_recovery_accel_limit_multiplier", 1.0),
                0.0,
                1.0,
            )
        )
        base_throttle_cap *= recovery_accel_multiplier
        envelope = self._formal_adaptive_action_envelope(
            base_steer_limit,
            base_throttle_cap,
        )
        steer_limit = float(
            np.clip(envelope.get("steer_limit", base_steer_limit), 0.0, 1.0)
        )
        throttle_cap = float(
            np.clip(envelope.get("throttle_cap", base_throttle_cap), -1.0, 1.0)
        )
        steer_for_throttle = abs(float(unshaped[1])) if raw.shape[0] >= 2 else 0.0
        steer_limited = False
        throttle_limited = False
        if raw.shape[0] >= 2:
            before = float(raw[1])
            raw[1] = float(np.clip(raw[1], -steer_limit, steer_limit))
            steer_limited = abs(float(raw[1]) - before) > 1e-6
        turn_threshold = float(
            np.clip(getattr(self, "formal_steer_throttle_threshold", 1.0), 0.0, 1.0)
        )
        turn_throttle_cap = 1.0
        effective_accel_cap = throttle_cap
        if raw.shape[0] >= 1 and raw.shape[0] >= 2 and steer_for_throttle > turn_threshold:
            turn_throttle_cap = min(1.0, float(self.formal_steer_throttle_cap))
            effective_accel_cap = min(throttle_cap, turn_throttle_cap)
            before = float(raw[0])
            raw[0] = float(np.clip(raw[0], -1.0, effective_accel_cap))
            throttle_limited = throttle_limited or abs(float(raw[0]) - before) > 1e-6
        elif raw.shape[0] >= 1 and throttle_cap < 1.0:
            before = float(raw[0])
            raw[0] = float(np.clip(raw[0], -1.0, throttle_cap))
            throttle_limited = abs(float(raw[0]) - before) > 1e-6
        start_accel_floor = 0.0
        start_accel_floor_raw = 0.0
        start_accel_floor_applied = False
        warmup_start_steps = int(getattr(self, "formal_min_start_accel_steps", 0))
        warmup_start_active = (
            warmup_start_steps > 0 and self.formal_env_step < warmup_start_steps
        )
        low_progress_context = self._formal_low_speed_no_progress_context()
        if raw.shape[0] >= 1 and (warmup_start_active or low_progress_context):
            start_accel_floor = float(
                np.clip(self._current_formal_min_start_accel(), 0.0, 1.0)
            )
            if low_progress_context:
                start_accel_floor = max(
                    start_accel_floor,
                    float(getattr(self, "formal_low_progress_min_accel", 0.0)),
                )
            start_accel_floor_raw = start_accel_floor
            start_accel_floor_raw = min(start_accel_floor_raw, effective_accel_cap)
            if start_accel_floor_raw > 0.0 and raw[0] < start_accel_floor_raw:
                before = float(raw[0])
                raw[0] = float(start_accel_floor_raw)
                throttle_limited = throttle_limited or abs(raw[0] - before) > 1e-6
                start_accel_floor_applied = True
        return raw, {
            "fraction": warmup_fraction,
            "steer_limit": steer_limit,
            "accel_limit_multiplier": recovery_accel_multiplier,
            "steer_limited": steer_limited,
            "throttle_limited": throttle_limited,
            "unshaped": unshaped,
            "steer_for_throttle": steer_for_throttle,
            "turn_throttle_cap": turn_throttle_cap,
            "adaptive_envelope_active": bool(envelope.get("active", False)),
            "adaptive_steer_limit": float(envelope.get("steer_limit", steer_limit)),
            "adaptive_throttle_cap": float(envelope.get("throttle_cap", throttle_cap)),
            "adaptive_route_error_pressure": float(
                envelope.get("route_error_pressure", 0.0)
            ),
            "start_accel_cap": throttle_cap if warmup_fraction < 1.0 else None,
            "start_accel_floor": start_accel_floor,
            "start_accel_floor_raw": start_accel_floor_raw,
            "start_accel_floor_applied": start_accel_floor_applied,
            "low_progress_context": low_progress_context,
        }

    def _formal_action_prior_loss(
        self,
        policy_action,
        replay_action=None,
        include_replay_mse=True,
        online_schedule=True,
    ):
        if self.formal_action_prior_weight <= 0.0:
            return policy_action.new_tensor(0.0)
        learning_step = max(0, int(getattr(self, "learning_steps_sac", 0)))
        decay_start = max(
            0,
            int(getattr(self, "formal_action_prior_decay_start_steps", 0)),
        )
        decay_steps = max(
            1,
            int(getattr(self, "formal_action_prior_decay_steps", 1)),
        )
        prior_decay = min(
            1.0,
            max(0.0, (learning_step - decay_start) / float(decay_steps)),
        )
        if online_schedule:
            retention_floor = float(
                np.clip(
                    getattr(self, "formal_action_prior_retention_floor", 0.25),
                    0.0,
                    1.0,
                )
            )
            retention = 1.0 - (1.0 - retention_floor) * prior_decay
            early_boost = 1.0 + float(
                getattr(self, "formal_action_prior_early_boost", 1.0)
            ) * (1.0 - prior_decay)
            if bool(getattr(self, "formal_actor_health_guard_active", False)):
                early_boost = max(
                    early_boost,
                    float(getattr(self, "formal_action_prior_guard_boost", 1.0)),
                )
            weight = self.formal_action_prior_weight * retention * early_boost
        else:
            weight = self.formal_action_prior_weight * float(
                getattr(self, "formal_action_prior_bc_scale", 0.25)
            )
        if weight <= 0.0:
            return policy_action.new_tensor(0.0)
        loss = policy_action.new_tensor(0.0)
        has_replay_prior = include_replay_mse and replay_action is not None
        if policy_action.size(-1) >= 2:
            steer = policy_action[:, 1]
            steer_prior = min(
                0.55,
                max(0.20, 0.55 * self._current_formal_steer_limit()),
            )
            steer_center_weight = (
                float(
                    getattr(
                        self,
                        "formal_replay_action_prior_steer_center_weight",
                        0.03,
                    )
                )
                if has_replay_prior
                else 0.20
            )
            loss = loss + steer_center_weight * torch.mean(steer.pow(2))
            loss = loss + torch.mean(
                torch.nn.functional.relu(torch.abs(steer) - steer_prior).pow(2)
            )
        if policy_action.size(-1) >= 1:
            accel = policy_action[:, 0]
            loss = loss + 0.30 * torch.mean(torch.nn.functional.relu(-accel).pow(2))
            loss = loss + 0.60 * torch.mean(
                torch.nn.functional.relu(accel - 0.55).pow(2)
            )
            if policy_action.size(-1) >= 2:
                turn_threshold = min(
                    float(getattr(self, "formal_steer_throttle_threshold", 1.0)),
                    0.45,
                )
                turn_excess = torch.nn.functional.relu(
                    torch.abs(policy_action[:, 1]) - turn_threshold
                )
                loss = loss + 1.25 * torch.mean(
                    torch.nn.functional.relu(accel - 0.35).pow(2)
                    * turn_excess.pow(2)
                )
        if has_replay_prior:
            replay_raw = self._unscale_action_tensor(replay_action.detach())
            replay_mse_weight = float(
                getattr(self, "formal_replay_action_prior_mse_weight", 0.25)
            )
            if online_schedule:
                replay_mse_weight *= 1.0 + float(
                    getattr(self, "formal_replay_action_prior_early_boost", 0.0)
                ) * (1.0 - prior_decay)
                if bool(getattr(self, "formal_actor_health_guard_active", False)):
                    replay_mse_weight *= 2.0
            replay_diff = (policy_action - replay_raw).pow(2)
            if replay_diff.size(-1) >= 2:
                dim_weights = torch.ones_like(replay_diff)
                dim_weights[:, 1] = float(
                    getattr(self, "formal_replay_action_prior_steer_weight", 1.0)
                )
                replay_diff = replay_diff * dim_weights
            loss = loss + replay_mse_weight * torch.mean(replay_diff)
        return weight * loss

    def _executed_action_from_info(self, info, fallback):
        action = info.get("executed_action", fallback)
        return np.clip(np.asarray(action, dtype=np.float32), self.action_low_np, self.action_high_np)

    def _attach_action_info(self, info, env_action, replay_action):
        env_action = np.asarray(env_action, dtype=np.float32)
        replay_action = np.asarray(replay_action, dtype=np.float32)
        info["scaled_action_accel"] = float(env_action[0])
        info["scaled_action_steer"] = float(env_action[1])
        info["replay_action_accel"] = float(replay_action[0])
        info["replay_action_steer"] = float(replay_action[1])
        if self.last_raw_policy_action is not None:
            raw = np.asarray(self.last_raw_policy_action, dtype=np.float32)
            info["policy_raw_action_accel"] = float(raw[0])
            info["policy_raw_action_steer"] = float(raw[1])
            info["actor_raw_action"] = raw.astype(np.float32, copy=True)
        if self.last_unshaped_policy_action is not None:
            raw = np.asarray(self.last_unshaped_policy_action, dtype=np.float32)
            info["policy_unshaped_action_accel"] = float(raw[0])
            info["policy_unshaped_action_steer"] = float(raw[1])
        info["policy_action_warmup_fraction"] = self._formal_warmup_fraction()
        info["policy_steer_limit"] = self._current_formal_steer_limit()
        info["policy_steer_limit_multiplier"] = float(
            getattr(self, "formal_recovery_steer_limit_multiplier", 1.0)
        )
        info["policy_accel_limit_multiplier"] = float(
            getattr(self, "formal_recovery_accel_limit_multiplier", 1.0)
        )
        info["policy_steer_limited"] = bool(
            getattr(self, "last_policy_steer_limited", False)
        )
        info["policy_low_progress_context"] = bool(
            getattr(self, "last_policy_low_progress_context", False)
        )
        info["policy_throttle_limited"] = bool(
            getattr(self, "last_policy_throttle_limited", False)
        )
        info["policy_steer_for_throttle"] = float(
            getattr(self, "last_policy_steer_for_throttle", 0.0)
        )
        info["policy_turn_throttle_cap"] = float(
            getattr(
                self,
                "last_policy_turn_throttle_cap",
                self.formal_steer_throttle_cap,
            )
        )
        info["policy_adaptive_envelope_active"] = bool(
            getattr(self, "last_policy_adaptive_envelope_active", False)
        )
        info["policy_adaptive_steer_limit"] = float(
            getattr(self, "last_policy_adaptive_steer_limit", self.formal_steer_limit)
        )
        info["policy_adaptive_throttle_cap"] = float(
            getattr(
                self,
                "last_policy_adaptive_throttle_cap",
                self.formal_steer_throttle_cap,
            )
        )
        info["policy_adaptive_route_error_pressure"] = float(
            getattr(self, "last_policy_adaptive_route_error_pressure", 0.0)
        )
        start_accel_cap = getattr(self, "last_policy_start_accel_cap", None)
        if start_accel_cap is not None:
            info["policy_start_accel_cap"] = float(start_accel_cap)
        info["policy_start_accel_floor"] = float(
            getattr(self, "last_policy_start_accel_floor", 0.0) or 0.0
        )
        info["policy_start_accel_floor_raw"] = float(
            getattr(self, "last_policy_start_accel_floor_raw", 0.0) or 0.0
        )
        info["policy_start_accel_floor_applied"] = bool(
            getattr(self, "last_policy_start_accel_floor_applied", False)
        )
        info["actor_scaled_action"] = env_action.astype(np.float32, copy=True)
        if "final_control_action" in info:
            final_control = np.asarray(info["final_control_action"], dtype=np.float32)
            if final_control.shape[0] >= 3:
                info["final_control_throttle"] = float(final_control[0])
                info["final_control_brake"] = float(final_control[1])
                info["final_control_steer"] = float(final_control[2])

    def _record_cost_observation(self, cost):
        if not self.cost_training_enabled:
            return
        cost = float(cost)
        if self.cost_rate_ema is None:
            self.cost_rate_ema = cost
        else:
            beta = float(np.clip(self.cost_rate_ema_beta, 0.0, 1.0))
            self.cost_rate_ema = (1.0 - beta) * float(self.cost_rate_ema) + beta * cost
        self.lagrange_observed_cost_rate = float(self.cost_rate_ema)

    def _record_episode_cost_rate(self, length):
        observed = float(self.episode_costreturn) / float(max(1, int(length)))
        self.last_episode_cost_rate = observed
        if self.cost_training_enabled:
            self.lagrange_observed_cost_rate = observed
        return observed

    def _clamp_lagrange(self):
        with torch.no_grad():
            self.raw_lag.clamp_(
                min=_softplus_inverse_scalar(1e-8),
                max=_softplus_inverse_scalar(self.max_lagrange),
            )
            self.lagrange = torch.nn.functional.softplus(self.raw_lag).clamp(
                0.0,
                self.max_lagrange,
            )

    def _actor_cost_penalty(self, c1, c2):
        if not self.cost_training_enabled:
            return 0.0
        cost_value = torch.min(c1, c2)
        effective_lagrange = self.lagrange.detach()
        formal_actor_path = bool(
            getattr(self, "formal_online_replay_action_prior", False)
        ) or float(getattr(self, "formal_action_prior_weight", 0.0)) > 0.0
        if formal_actor_path:
            learning_step = max(0, int(getattr(self, "learning_steps_sac", 0)))
            ramp_start = max(
                0,
                int(getattr(self, "formal_actor_cost_ramp_start_steps", 0)),
            )
            ramp_steps = max(
                1,
                int(getattr(self, "formal_actor_cost_ramp_steps", 1)),
            )
            ramp = min(1.0, max(0.0, (learning_step - ramp_start) / float(ramp_steps)))
            early_cap = float(
                getattr(self, "formal_actor_early_lagrange_cap", 0.35)
            ) + (
                float(getattr(self, "formal_actor_final_lagrange_cap", 1.50))
                - float(getattr(self, "formal_actor_early_lagrange_cap", 0.35))
            ) * ramp
            if bool(getattr(self, "formal_actor_health_guard_active", False)):
                early_cap = min(
                    early_cap,
                    float(getattr(self, "formal_actor_guard_lagrange_cap", 0.25)),
                )
            effective_lagrange = torch.clamp(
                effective_lagrange,
                max=float(min(self.max_lagrange, early_cap)),
            )
            cost_cap = max(
                20.0,
                min(160.0, 1.5 * float(getattr(self, "budget_undiscounted", 80.0))),
            )
            cost_value = torch.clamp(cost_value, min=0.0, max=cost_cap)
        with torch.no_grad():
            self.last_actor_effective_lagrange = float(
                effective_lagrange.detach().max().cpu().item()
            )
            self.last_actor_cost_value = float(
                cost_value.detach().mean().cpu().item()
            )
        return effective_lagrange * cost_value

    def _should_update_actor(self):
        formal_update_step = int(
            getattr(self, "formal_online_sac_updates", self.learning_steps_sac)
        )
        return (
            formal_update_step
            >= max(0, int(getattr(self, "formal_actor_update_start_steps", 0)))
            and
            formal_update_step
            % max(1, int(getattr(self, "formal_actor_update_interval", 1)))
            == 0
        )

    def _formal_actor_q_loss_scale(self):
        start_scale = float(
            np.clip(
                float(getattr(self, "formal_actor_q_loss_start_scale", 1.0)),
                1e-6,
                1.0,
            )
        )
        ramp_steps = max(0, int(getattr(self, "formal_actor_q_loss_ramp_steps", 0)))
        if ramp_steps <= 0:
            scale = 1.0
        else:
            actor_start = max(
                0,
                int(getattr(self, "formal_actor_update_start_steps", 0)),
            )
            formal_update_step = int(
                getattr(self, "formal_online_sac_updates", self.learning_steps_sac)
            )
            progress = max(0.0, float(formal_update_step - actor_start))
            ramp = min(1.0, progress / float(ramp_steps))
            scale = start_scale + (1.0 - start_scale) * ramp
        multiplier = float(
            np.clip(
                getattr(self, "formal_recovery_q_loss_multiplier", 1.0),
                0.0,
                1.0,
            )
        )
        scale *= multiplier
        self.last_formal_actor_q_loss_scale = float(scale)
        return scale

    def _formal_scaled_actor_q_loss(self, loss_actor_base):
        scale = self._formal_actor_q_loss_scale()
        normalizer = loss_actor_base.detach().abs().clamp_min(1.0)
        return scale * (loss_actor_base / normalizer)

    def _should_update_critic(self):
        return (
            int(self.learning_steps_sac)
            % max(1, int(getattr(self, "formal_critic_update_interval", 1)))
            == 0
        )

    def preprocess(self, ob):
        
        ob_state = ob.state
        state = {}
        state['camera'] = torch.tensor(ob_state['camera'], dtype=torch.uint8, device=self.device).float().div_(255.0)
        state['lidar'] = torch.tensor(ob_state['lidar'], dtype=torch.uint8, device=self.device).float().div_(255.0)
        state['birdeye'] = torch.tensor(ob_state['birdeye'], dtype=torch.uint8, device=self.device).float().div_(255.0)
        with torch.no_grad():
            feature = self.latent.get_features(state).view(1, -1)
        action = torch.tensor(ob.action, dtype=torch.float, device=self.device)
        feature_action = torch.cat([feature, action], dim=1)
        return feature_action

    def explore(self, ob):
        feature_action = self.preprocess(ob)
        with torch.no_grad():
            action = self.actor.sample(feature_action)[0]
        raw_action = action.cpu().numpy()[0]
        scaled_action = self._scale_action_np(raw_action)
        self.last_raw_policy_action = raw_action
        self.last_scaled_policy_action = scaled_action
        return scaled_action

    def exploit(self, ob):
        feature_action = self.preprocess(ob)
        with torch.no_grad():
            action = self.actor(feature_action)
        raw_action = action.cpu().numpy()[0]
        scaled_action = self._scale_action_np(raw_action)
        self.last_raw_policy_action = raw_action
        self.last_scaled_policy_action = scaled_action
        return scaled_action

    def set_formal_actor_health_guard_active(self, enabled):
        self.formal_actor_health_guard_active = bool(enabled)

    def step(self, env, ob, t, is_random, writer=None):
        del writer
        
        t += 1

        guard_action_prior = bool(
            getattr(self, "formal_actor_health_guard_active", False)
        )
        if is_random:
            action = np.tanh(self.rng.normal(loc=0, scale=2, size=env.action_space.shape)) * env.action_space.high
            self.last_raw_policy_action = None
        elif guard_action_prior:
            action = self.explore(ob)
        else:
            action = self.explore(ob)
       
        state, reward, done, _, info = env.step(action)
        info["formal_actor_health_guard_action_prior_active"] = bool(
            guard_action_prior
        )
        replay_action = self._executed_action_from_info(info, action)
        self._attach_action_info(info, action, replay_action)
        self.last_info = dict(info)
        self.last_episode_summary = None
        cost = info["cost"]
        self.lastcost = cost
        self.episode_costreturn += cost
        self.episode_rewardreturn += reward
        self.episode_length = int(t)
        self._record_cost_observation(cost)
        training_cost = cost if self.cost_training_enabled else 0.0
        mask = False if t >= env._max_episode_steps else done
        ob.append(state, replay_action)

        self.buffer.append(replay_action, reward, mask, state, done, training_cost)

        if done:
            if not is_random:
                self.last_costreturn = self.episode_costreturn
                episode_cost_rate = self._record_episode_cost_rate(t)
                self.epoch_costreturns.append(self.episode_costreturn)
                self.epoch_rewardreturns.append(self.episode_rewardreturn)
                self.last_episode_summary = {
                    "length": int(t),
                    "reward_return": float(self.episode_rewardreturn),
                    "cost_return": float(self.episode_costreturn),
                    "cost_rate": float(episode_cost_rate),
                    "terminal_reason": str(info.get("terminal_reason", "")),
                    "success": float(info.get("is_success", False)),
                    "collision": float(info.get("is_collision", False)),
                    "timeout": float(info.get("is_timeout", False)),
                    "offroad": float(info.get("is_offroad", False)),
                    "solid_or_offroad_wheel": float(
                        info.get(
                            "solid_or_offroad_wheel",
                            info.get("is_solid_or_offroad_wheel", False),
                        )
                    ),
                    "route_deviation": float(info.get("route_deviation", False)),
                    "stuck": float(info.get("is_stuck", False)),
                    "idle_no_action_stuck": float(
                        info.get("idle_no_action_stuck", False)
                    ),
                }
            self.episode_costreturn = 0
            self.episode_rewardreturn = 0
            self.episode_length = 0
            t = 0
            state, info = env.reset()
            ob.reset_episode(state)
            self.buffer.reset_episode(state)
        return t

    def update_latent(self, writer):
        if bool(getattr(self, "detect_autograd_anomaly", False)):
            torch.autograd.set_detect_anomaly(True)

        self.learning_steps_latent += 1
        state_, action_, reward_, done_, cost_ = self.buffer.sample_latent(self.batch_size_latent)
        loss_kld, loss_image, loss_reward, loss_cost = self.latent.calculate_loss(state_, action_, reward_, done_, cost_)
        if not self.cost_training_enabled:
            loss_cost = torch.zeros((), device=self.device, dtype=loss_reward.dtype)

        self.optim_latent.zero_grad()
        (loss_kld + loss_image + loss_reward + loss_cost).backward()
        torch.nn.utils.clip_grad_norm_(self.latent.parameters(), self.grad_clip_norm)
        self.optim_latent.step()

        if self.learning_steps_latent % self.record_interval == 0:
            x_concat = self.latent.sample_latent(state_, action_)
            sample_dir = getattr(self, "sample_dir", SAMPLE_DIR)
            os.makedirs(sample_dir, exist_ok=True)
            img_grid = make_grid(x_concat, nrow=self.num_sequences+1)
            save_image(img_grid, os.path.join(sample_dir, SAMPLE_LATENT_TEMPLATE.format(self.learning_steps_latent)))
            writer.add_image("sample_image", img_grid, global_step = self.learning_steps_latent)

        if self.learning_steps_latent % self.record_interval == 0:
            writer.add_scalar(LOSS_KLD, loss_kld.item(), self.learning_steps_latent)
            writer.add_scalar(LOSS_REWARD, loss_reward.item(), self.learning_steps_latent)
            if self.cost_training_enabled:
                writer.add_scalar("loss/cost", loss_cost.item(), self.learning_steps_latent)
            writer.add_scalar(LOSS_IMAGE, loss_image.item(), self.learning_steps_latent)
            

    def update_sac(self, writer):
        self.learning_steps_sac += 1
        self.formal_online_sac_updates = int(
            getattr(self, "formal_online_sac_updates", 0)
        ) + 1
        self.last_actor_update_applied = False
        self.last_critic_update_applied = False
        if not self._should_update_critic():
            return
        state_, action_, reward, done, cost = self.buffer.sample_sac(self.batch_size_sac)
        z, next_z, action, feature_action, next_feature_action = self.prepare_batch(state_, action_)

        self.update_critic(z, next_z, action, next_feature_action, reward, done, writer)
        if self.cost_training_enabled:
            self.update_safety_critic(z, next_z, action, next_feature_action, cost, done, writer)
        self.last_critic_update_applied = True
        if self._should_update_actor():
            self.update_actor(z, feature_action, writer)
            self.last_actor_update_applied = True
        soft_update(self.critic_target, self.critic, self.tau)
        if self.cost_training_enabled:
            soft_update(self.safety_critic_target, self.safety_critic, self.tau)

    def prepare_batch(self, state_, action_):
        with torch.no_grad():
            # f(1:t+1)
            feature_ = self.latent.get_features(state_)
            # z(1:t+1)
            z_ = torch.cat(self.latent.sample_posterior(feature_, action_)[2:4], dim=-1)

        # z(t), z(t+1)
        z, next_z = z_[:, -2], z_[:, -1]
        # a(t)
        action = action_[:, -1]
        # fa(t)=(x(1:t), a(1:t-1)), fa(t+1)=(x(2:t+1), a(2:t))
        feature_action, next_feature_action = self.create_feature_actions(feature_, action_)

        return z, next_z, action, feature_action, next_feature_action

    def update_critic(self, z, next_z, action, next_feature_action, reward, done, writer):
        curr_q1, curr_q2 = self.critic(z, action)
        with torch.no_grad():
            next_policy_action, log_pi = self.actor.sample(next_feature_action)
            next_action = self._scale_action_tensor(next_policy_action)
            next_q1, next_q2 = self.critic_target(next_z, next_action)
            next_q = torch.min(next_q1, next_q2) - self.alpha * log_pi
        target_q = reward + (1.0 - done) * self.gamma * next_q
        loss_critic = (curr_q1 - target_q).pow_(2).mean() + (curr_q2 - target_q).pow_(2).mean()

        self.optim_critic.zero_grad()
        loss_critic.backward(retain_graph=False)
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self.grad_clip_norm)
        self.optim_critic.step()

        if self.learning_steps_sac % self.record_interval == 0:
            writer.add_scalar(LOSS_CRITIC, loss_critic.item(), self.learning_steps_sac)

    def update_safety_critic(self, z, next_z, action, next_feature_action, cost, done, writer):
        if not self.cost_training_enabled:
            return
        
        curr_c1, curr_c2 = self.safety_critic(z, action)
        with torch.no_grad():
            next_policy_action, _ = self.actor.sample(next_feature_action)
            next_action = self._scale_action_tensor(next_policy_action)
            next_c1, next_c2 = self.safety_critic_target(next_z, next_action)
            next_c = torch.min(next_c1, next_c2)
            target_c = cost + (1.0 - done) * self.gamma_c * next_c
        loss_safety_critic = (curr_c1 - target_c).pow_(2).mean() + (curr_c2 - target_c).pow_(2).mean()

        self.optim_safety_critic.zero_grad()
        loss_safety_critic.backward(retain_graph=False)
        torch.nn.utils.clip_grad_norm_(self.safety_critic.parameters(), self.grad_clip_norm)
        self.optim_safety_critic.step()

        if self.learning_steps_sac % self.record_interval == 0:
            writer.add_scalar("loss/safety_critic", loss_safety_critic.item(), self.learning_steps_sac)

    def update_actor(self, z, feature_action, writer):
        policy_action, log_pi = self.actor.sample(feature_action)
        action = self._scale_action_tensor(policy_action)
        q1, q2 = self.critic(z, action)
        if self.cost_training_enabled:
            c1, c2 = self.safety_critic(z, action)
            cost_penalty = self._actor_cost_penalty(c1, c2)
        else:
            cost_penalty = 0.0

        loss_actor_base = -torch.mean(
            torch.min(q1, q2) - self.alpha * log_pi - cost_penalty,
            dim=0,
        )
        loss_actor = self._formal_scaled_actor_q_loss(loss_actor_base)
        loss_prior = torch.zeros((), device=loss_actor.device, dtype=loss_actor.dtype)

        self.optim_actor.zero_grad()
        loss_actor.backward(retain_graph=False)
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.grad_clip_norm*2)
        self.optim_actor.step()

        with torch.no_grad():
            entropy = -log_pi.detach().mean()   
        loss_alpha = -self.log_alpha * (self.target_entropy - entropy)

        self.optim_alpha.zero_grad()
        loss_alpha.backward(retain_graph=False)
        torch.nn.utils.clip_grad_norm_(self.log_alpha, self.grad_clip_norm)
        self.optim_alpha.step()
        with torch.no_grad():
            self.alpha = self.log_alpha.exp()
            self.last_loss_actor = float(loss_actor.detach().cpu().item())
            self.last_loss_actor_base = float(loss_actor_base.detach().cpu().item())
            self.last_loss_actor_prior = float(loss_prior.detach().cpu().item())
            self.last_loss_alpha = float(loss_alpha.detach().cpu().item())
            self.last_stats_alpha = float(self.alpha.detach().cpu().item())
            self.last_stats_entropy = float(entropy.detach().cpu().item())
        
        if self.learning_steps_sac % self.record_interval == 0:
            writer.add_scalar(LOSS_ACTOR, loss_actor.item(), self.learning_steps_sac)
            writer.add_scalar(LOSS_ALPHA, loss_alpha.item(), self.learning_steps_sac)
            writer.add_scalar(STATS_ALPHA, self.alpha.item(), self.learning_steps_sac)
            writer.add_scalar(STATS_ENTROPY, entropy.item(), self.learning_steps_sac)

    def update_lag(self, t, writer):
        del t
        if not self.cost_training_enabled:
            return
        try:
            observed_cost_rate = float(self.lagrange_observed_cost_rate)
        except (AttributeError, TypeError, ValueError):
            return
        if not np.isfinite(observed_cost_rate):
            return
        target_cost_rate = float(self.target_cost_rate)
        loss_lag = (
            torch.nn.functional.softplus(self.raw_lag)
            / torch.nn.functional.softplus(self.raw_lag).detach()
            * (target_cost_rate - observed_cost_rate)
        ).mean()

        self.optim_lagrange.zero_grad()
        loss_lag.backward(retain_graph=False)
        torch.nn.utils.clip_grad_norm_(self.raw_lag, self.grad_clip_norm*50)

        self.optim_lagrange.step()
        self._clamp_lagrange()
            
        if self.learning_steps_sac % self.record_interval == 0:
            writer.add_scalar("stats/lag", self.lagrange.item(), self.learning_steps_sac)
            writer.add_scalar("train/lagrange", self.lagrange.item(), self.learning_steps_sac)
            writer.add_scalar("train/lag_observed_cost_rate", observed_cost_rate, self.learning_steps_sac)
            writer.add_scalar("train/target_cost_rate", target_cost_rate, self.learning_steps_sac)

    def save_model(self, save_dir):
        os.makedirs(save_dir, exist_ok=True)
        # We don't save target network to reduce workloads.
        torch.save(self.latent.state_dict(), os.path.join(save_dir, LATENT_MODEL_FILE))
        torch.save(self.actor.state_dict(), os.path.join(save_dir, ACTOR_MODEL_FILE))
        torch.save(self.critic.state_dict(), os.path.join(save_dir, CRITIC_MODEL_FILE))
        torch.save(self.safety_critic.state_dict(), os.path.join(save_dir, SAFETY_CRITIC_MODEL_FILE))

    def load_model(self, save_dir):
        if not os.path.exists(save_dir):
            raise ValueError(MODEL_DIR_MISSING)
        self.latent.load_state_dict(_load_model_state(os.path.join(save_dir, LATENT_MODEL_FILE), self.device))
        self.actor.load_state_dict(_load_model_state(os.path.join(save_dir, ACTOR_MODEL_FILE), self.device))
        self.critic.load_state_dict(_load_model_state(os.path.join(save_dir, CRITIC_MODEL_FILE), self.device))
        self.safety_critic.load_state_dict(
            _load_model_state(os.path.join(save_dir, SAFETY_CRITIC_MODEL_FILE), self.device)
        )

class LatentPolicySafetyCriticSlac(SafetyCriticSlacAlgorithm):
    """
    Latent state-based safe SLAC algorithm.
    """

    def __init__(
        self,  # NOSONAR - training configs are passed explicitly to preserve the public API.
        state_shape,
        action_shape,                         
        action_repeat,
        device,
        seed=0,
        gamma=0.99,
        gamma_c=0.995,
        batch_size_sac=256,
        batch_size_latent=32,
        buffer_size=10 ** 5,
        num_sequences=8,
        lr_sac=3e-4,
        formal_actor_lr_scale=1.0,
        lr_latent=1e-4,
        lr_lagrange=1e-3,
        feature_dim=256,
        z1_dim=32,
        z2_dim=256,
        hidden_units=(256, 256),
        tau=5e-3,
        start_alpha=3.3e-4,
        start_lagrange=2.5e-2,
        grad_clip_norm=10.0,
        image_noise=0.1,
        budget = 25,
        cost_training_enabled=True,
        record_interval = 1*10**3,
        episode_horizon=None,
        action_low=None,
        action_high=None,
        formal_action_warmup_steps=0,
        formal_initial_steer_limit=1.0,
        formal_steer_limit=1.0,
        formal_steer_throttle_threshold=1.0,
        formal_steer_throttle_cap=1.0,
        formal_min_start_accel=0.0,
        formal_min_start_accel_steps=0,
        formal_failure_recovery_accel_limit_multiplier=1.0,
        formal_low_progress_min_accel=0.0,
        formal_low_progress_speed_threshold_mps=0.8,
        formal_low_progress_progress_epsilon_m=0.03,
        formal_action_prior_weight=0.0,
        formal_bc_loss_weight=1.0,
        formal_bc_accel_loss_weight=1.0,
        formal_bc_steer_loss_weight=1.0,
        formal_bc_quality_weight_enabled=False,
        formal_bc_quality_reward_scale=400.0,
        formal_bc_quality_reward_bonus=0.0,
        formal_bc_quality_cost_scale=80.0,
        formal_bc_quality_min_weight=0.1,
        formal_bc_quality_max_weight=5.0,
        formal_replay_action_prior_mse_weight=0.25,
        formal_replay_action_prior_steer_weight=1.0,
        formal_replay_action_prior_steer_center_weight=0.03,
        formal_action_prior_decay_start_steps=0,
        formal_action_prior_decay_steps=1,
        formal_action_prior_retention_floor=0.25,
        formal_action_prior_early_boost=1.0,
        formal_action_prior_guard_boost=1.0,
        formal_action_prior_bc_scale=0.25,
        formal_replay_action_prior_early_boost=0.0,
        formal_actor_cost_ramp_start_steps=0,
        formal_actor_cost_ramp_steps=1,
        formal_actor_early_lagrange_cap=0.35,
        formal_actor_final_lagrange_cap=1.50,
        formal_actor_guard_lagrange_cap=0.25,
        formal_online_replay_action_prior=False,
        formal_adaptive_action_envelope=False,
        formal_actor_update_start_steps=0,
        formal_actor_update_interval=1,
        formal_critic_update_interval=1,
        formal_latent_update_interval=1,
        formal_actor_q_loss_start_scale=1.0,
        formal_actor_q_loss_ramp_steps=0,
        formal_random_min_normalized_accel=0.25,
        formal_random_max_normalized_accel=0.60,
        formal_random_steer_limit=0.45,
    ):
        np.random.seed(seed)
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)

        self.cost_training_enabled = bool(cost_training_enabled)
        self.budget_undiscounted = budget
        self.steps = _episode_horizon_from_config(action_repeat, episode_horizon)
        self.budget = budget * (1 - gamma_c ** self.steps) / (1 - gamma_c) / self.steps

        # Replay buffer.
        self.buffer = CostReplayBuffer(buffer_size, num_sequences, state_shape, action_shape, device)
        self.grad_clip_norm = grad_clip_norm
        # Networks.
        
        self.actor = LatentGaussianPolicy(action_shape, z1_dim, z2_dim, hidden_units)
        self.critic = TwinnedQNetwork(action_shape, z1_dim, z2_dim, hidden_units)
        self.critic_target = TwinnedQNetwork(action_shape, z1_dim, z2_dim, hidden_units)
        self.safety_critic = DoubleQNetwork(action_shape, z1_dim, z2_dim, hidden_units, init_output=self.budget)
        self.safety_critic_target = DoubleQNetwork(action_shape, z1_dim, z2_dim, hidden_units, init_output=self.budget)

        self.latent = CostLatentModel(state_shape, action_shape, feature_dim, z1_dim, z2_dim, hidden_units, image_noise=image_noise)
        soft_update(self.critic_target, self.critic, 1.0)
        soft_update(self.safety_critic_target, self.safety_critic, 1.0)
        
        parts = [(self.actor, None, "actor"),
        (self.critic, None, "critic"),
        (self.critic_target, None, "critic_target"),
        (self.safety_critic, None, "safety_critic"),
        (self.safety_critic_target, None, "safety_critic_target"),
        (self.latent, None, "latent")]
        for model, _, name in parts:
            model.to(device)
            if "target" not in name:
                model.train()

        grad_false(self.critic_target)
        grad_false(self.safety_critic_target)

        # Target entropy is -|A|.
        self.target_entropy = -np.prod(action_shape)*1.0
        # We optimize log(alpha) because alpha is always bigger than 0.
        self.start_alpha = float(start_alpha)
        self.log_alpha = torch.tensor([np.log(self.start_alpha)], requires_grad=True, device=device, dtype=torch.float32)
        with torch.no_grad():
            self.alpha = self.log_alpha.exp()
        
        self.max_lagrange = _formal_max_lagrange(
            formal_action_prior_weight,
            formal_online_replay_action_prior,
        )
        start_lagrange = min(max(float(start_lagrange), 1e-8), self.max_lagrange)
        self.raw_lag = torch.tensor([_softplus_inverse_scalar(start_lagrange)], requires_grad=True, device=device, dtype=torch.float32)
        with torch.no_grad():
            self.lagrange = torch.nn.functional.softplus(self.raw_lag)
        # Optimizers.
        self.optim_actor = Adam(
            self.actor.parameters(),
            lr=_formal_actor_lr(lr_sac, formal_actor_lr_scale),
            weight_decay=0.0,
        )
        self.optim_critic = Adam(self.critic.parameters(), lr=lr_sac, weight_decay=0.0)
        self.optim_safety_critic = Adam(self.safety_critic.parameters(), lr=lr_sac, weight_decay=0.0)
        self.optim_alpha = Adam([self.log_alpha], lr=lr_sac, weight_decay=0.0)
        self.lr_lagrange = float(lr_lagrange)
        self.optim_lagrange = SGD(
            [self.raw_lag],
            lr=self.lr_lagrange,
            momentum=0.0,
            weight_decay=0.0,
        )
        self.optim_latent = Adam(self.latent.parameters(), lr=lr_latent, weight_decay=0.0)

        self.sched_actor = MultiStepLR(self.optim_actor, milestones=[400], gamma=0.5)
        self.sched_critic = MultiStepLR(self.optim_critic, milestones=[400], gamma=0.5)
        self.sched_safety_critic = MultiStepLR(self.optim_safety_critic, milestones=[400], gamma=0.5)
        self.sched_alpha = MultiStepLR(self.optim_alpha, milestones=[400], gamma=0.5)
        self.sched_lagrange = MultiStepLR(self.optim_lagrange, milestones=[400], gamma=0.5)
        self.sched_latent = MultiStepLR(self.optim_latent, milestones=[400], gamma=0.5)
        self.scheds = [self.sched_actor, self.sched_critic, self.sched_safety_critic, self.sched_alpha, self.sched_lagrange, self.sched_latent]

        self.learning_steps_sac = 0
        self.learning_steps_latent = 0
        self.state_shape = state_shape
        self.action_shape = action_shape
        self.action_repeat = action_repeat
        self.device = device
        self.gamma = gamma
        self.gamma_c = gamma_c
        self.lr_sac = float(lr_sac)
        self.formal_actor_lr_scale = float(np.clip(formal_actor_lr_scale, 1e-6, 1.0))
        self.lr_latent = float(lr_latent)
        self.batch_size_sac = batch_size_sac
        self.batch_size_latent = batch_size_latent
        self.num_sequences = num_sequences
        self.tau = tau
        self.record_interval = record_interval
        self.random_action = np.zeros(action_shape, dtype=np.float32)
        if len(self.random_action) > 0:
            self.random_action[0] = 0.65
        (
            self.action_low_np,
            self.action_high_np,
            self.action_scale,
            self.action_bias,
        ) = _make_action_bounds(action_shape, action_low, action_high, device)
        self.last_raw_policy_action = None
        self.last_unshaped_policy_action = None
        self.last_scaled_policy_action = None
        self.last_policy_low_progress_context = False
        self.formal_env_step = 0
        self.formal_recovery_q_loss_multiplier = 1.0
        self.formal_recovery_steer_limit_multiplier = 1.0
        self.formal_recovery_accel_limit_multiplier = float(
            np.clip(float(formal_failure_recovery_accel_limit_multiplier), 0.0, 1.0)
        )
        self.formal_action_warmup_steps = max(0, int(formal_action_warmup_steps))
        self.formal_initial_steer_limit = float(
            np.clip(abs(float(formal_initial_steer_limit)), 0.0, 1.0)
        )
        self.formal_steer_limit = float(
            np.clip(abs(float(formal_steer_limit)), 0.0, 1.0)
        )
        self.formal_steer_throttle_threshold = float(
            np.clip(abs(float(formal_steer_throttle_threshold)), 0.0, 1.0)
        )
        self.formal_steer_throttle_cap = float(
            np.clip(float(formal_steer_throttle_cap), -1.0, 1.0)
        )
        self.formal_min_start_accel = float(
            np.clip(float(formal_min_start_accel), 0.0, 1.0)
        )
        self.formal_min_start_accel_steps = max(0, int(formal_min_start_accel_steps))
        self.formal_low_progress_min_accel = float(
            np.clip(float(formal_low_progress_min_accel), 0.0, 1.0)
        )
        self.formal_low_progress_speed_threshold_mps = max(
            0.0,
            float(formal_low_progress_speed_threshold_mps),
        )
        self.formal_low_progress_progress_epsilon_m = max(
            0.0,
            float(formal_low_progress_progress_epsilon_m),
        )
        self.formal_action_prior_weight = max(0.0, float(formal_action_prior_weight))
        self.formal_bc_loss_weight = max(0.0, float(formal_bc_loss_weight))
        self.formal_bc_accel_loss_weight = max(
            0.0,
            float(formal_bc_accel_loss_weight),
        )
        self.formal_bc_steer_loss_weight = max(
            0.0,
            float(formal_bc_steer_loss_weight),
        )
        self.formal_bc_quality_weight_enabled = bool(
            formal_bc_quality_weight_enabled
        )
        self.formal_bc_quality_reward_scale = max(
            1e-6,
            float(formal_bc_quality_reward_scale),
        )
        self.formal_bc_quality_reward_bonus = max(
            0.0,
            float(formal_bc_quality_reward_bonus),
        )
        self.formal_bc_quality_cost_scale = max(
            1e-6,
            float(formal_bc_quality_cost_scale),
        )
        self.formal_bc_quality_min_weight = max(
            1e-6,
            float(formal_bc_quality_min_weight),
        )
        self.formal_bc_quality_max_weight = max(
            self.formal_bc_quality_min_weight,
            float(formal_bc_quality_max_weight),
        )
        self.formal_replay_action_prior_mse_weight = max(
            0.0,
            float(formal_replay_action_prior_mse_weight),
        )
        self.formal_replay_action_prior_steer_weight = max(
            0.0,
            float(formal_replay_action_prior_steer_weight),
        )
        self.formal_replay_action_prior_steer_center_weight = max(
            0.0,
            float(formal_replay_action_prior_steer_center_weight),
        )
        self.formal_action_prior_decay_start_steps = max(
            0,
            int(formal_action_prior_decay_start_steps),
        )
        self.formal_action_prior_decay_steps = max(
            1,
            int(formal_action_prior_decay_steps),
        )
        self.formal_action_prior_retention_floor = float(
            np.clip(float(formal_action_prior_retention_floor), 0.0, 1.0)
        )
        self.formal_action_prior_early_boost = max(
            0.0,
            float(formal_action_prior_early_boost),
        )
        self.formal_action_prior_guard_boost = max(
            0.0,
            float(formal_action_prior_guard_boost),
        )
        self.formal_action_prior_bc_scale = max(
            0.0,
            float(formal_action_prior_bc_scale),
        )
        self.formal_replay_action_prior_early_boost = max(
            0.0,
            float(formal_replay_action_prior_early_boost),
        )
        self.formal_actor_cost_ramp_start_steps = max(
            0,
            int(formal_actor_cost_ramp_start_steps),
        )
        self.formal_actor_cost_ramp_steps = max(
            1,
            int(formal_actor_cost_ramp_steps),
        )
        self.formal_actor_early_lagrange_cap = max(
            0.0,
            float(formal_actor_early_lagrange_cap),
        )
        self.formal_actor_final_lagrange_cap = max(
            self.formal_actor_early_lagrange_cap,
            float(formal_actor_final_lagrange_cap),
        )
        self.formal_actor_guard_lagrange_cap = max(
            0.0,
            float(formal_actor_guard_lagrange_cap),
        )
        self.formal_online_replay_action_prior = bool(
            formal_online_replay_action_prior
        )
        self.formal_adaptive_action_envelope = bool(
            formal_adaptive_action_envelope
        )
        self.formal_actor_update_start_steps = max(
            0,
            int(formal_actor_update_start_steps),
        )
        self.formal_actor_update_interval = max(
            1,
            int(formal_actor_update_interval),
        )
        self.formal_critic_update_interval = max(
            1,
            int(formal_critic_update_interval),
        )
        self.formal_latent_update_interval = max(
            1,
            int(formal_latent_update_interval),
        )
        self.formal_actor_q_loss_start_scale = float(
            np.clip(float(formal_actor_q_loss_start_scale), 1e-6, 1.0)
        )
        self.formal_actor_q_loss_ramp_steps = max(
            0,
            int(formal_actor_q_loss_ramp_steps),
        )
        self.last_formal_actor_q_loss_scale = self.formal_actor_q_loss_start_scale
        self.formal_online_sac_updates = 0
        self.formal_random_min_normalized_accel = float(
            np.clip(float(formal_random_min_normalized_accel), -1.0, 1.0)
        )
        self.formal_random_max_normalized_accel = float(
            np.clip(float(formal_random_max_normalized_accel), -1.0, 1.0)
        )
        if (
            self.formal_random_min_normalized_accel
            > self.formal_random_max_normalized_accel
        ):
            self.formal_random_min_normalized_accel = (
                self.formal_random_max_normalized_accel
            )
        self.formal_random_steer_limit = float(
            np.clip(abs(float(formal_random_steer_limit)), 0.0, 1.0)
        )

        self.epoch_costreturns = []
        self.epoch_rewardreturns = []
        self.episode_costreturn = 0
        self.episode_rewardreturn = 0
        self.episode_length = 0
        self.target_cost_rate = float(self.budget_undiscounted) / float(max(1, self.steps))
        self.cost_rate_ema_beta = 0.02
        self.cost_rate_ema = self.target_cost_rate
        self.lagrange_observed_cost_rate = self.target_cost_rate
        self.last_episode_cost_rate = None
        self.last_info = {}
        self.last_episode_summary = None
        self.last_collection_curriculum_info = {}
        self.formal_actor_health_guard_active = False
        self.last_actor_update_applied = False
        self.last_loss_actor = None
        self.last_loss_actor_base = None
        self.last_loss_actor_prior = None
        self.last_loss_alpha = None
        self.last_stats_alpha = float(self.alpha.detach().cpu().item())
        self.last_stats_entropy = None
        self.last_loss_critic = None
        self.last_loss_latent_kld = None
        self.last_loss_latent_reward = None
        self.last_loss_latent_image = None
        self.last_loss_latent_cost = None
        
        self.loss_averages = defaultdict(lambda : 0)

        self.create_feature_actions = create_feature_actions

        self.z1 = None
        self.z2 = None

    def _scale_action_tensor(self, action):
        return action * self.action_scale + self.action_bias

    def _scale_action_np(self, action):
        action = np.asarray(action, dtype=np.float32)
        scaled = action * self.action_scale.detach().cpu().numpy() + self.action_bias.detach().cpu().numpy()
        return np.clip(scaled, self.action_low_np, self.action_high_np)

    def _executed_action_from_info(self, info, fallback):
        action = info.get("executed_action", fallback)
        return np.clip(np.asarray(action, dtype=np.float32), self.action_low_np, self.action_high_np)

    def _attach_action_info(self, info, env_action, replay_action):
        env_action = np.asarray(env_action, dtype=np.float32)
        replay_action = np.asarray(replay_action, dtype=np.float32)
        info["scaled_action_accel"] = float(env_action[0])
        info["scaled_action_steer"] = float(env_action[1])
        info["replay_action_accel"] = float(replay_action[0])
        info["replay_action_steer"] = float(replay_action[1])
        if self.last_raw_policy_action is not None:
            raw = np.asarray(self.last_raw_policy_action, dtype=np.float32)
            info["policy_raw_action_accel"] = float(raw[0])
            info["policy_raw_action_steer"] = float(raw[1])
            info["actor_raw_action"] = raw.astype(np.float32, copy=True)
        if self.last_unshaped_policy_action is not None:
            raw = np.asarray(self.last_unshaped_policy_action, dtype=np.float32)
            info["policy_unshaped_action_accel"] = float(raw[0])
            info["policy_unshaped_action_steer"] = float(raw[1])
        info["policy_action_warmup_fraction"] = self._formal_warmup_fraction()
        info["policy_steer_limit"] = self._current_formal_steer_limit()
        info["policy_steer_limit_multiplier"] = float(
            getattr(self, "formal_recovery_steer_limit_multiplier", 1.0)
        )
        info["policy_accel_limit_multiplier"] = float(
            getattr(self, "formal_recovery_accel_limit_multiplier", 1.0)
        )
        info["policy_steer_limited"] = bool(
            getattr(self, "last_policy_steer_limited", False)
        )
        info["policy_low_progress_context"] = bool(
            getattr(self, "last_policy_low_progress_context", False)
        )
        info["policy_throttle_limited"] = bool(
            getattr(self, "last_policy_throttle_limited", False)
        )
        info["policy_steer_for_throttle"] = float(
            getattr(self, "last_policy_steer_for_throttle", 0.0)
        )
        info["policy_turn_throttle_cap"] = float(
            getattr(
                self,
                "last_policy_turn_throttle_cap",
                self.formal_steer_throttle_cap,
            )
        )
        info["policy_adaptive_envelope_active"] = bool(
            getattr(self, "last_policy_adaptive_envelope_active", False)
        )
        info["policy_adaptive_steer_limit"] = float(
            getattr(self, "last_policy_adaptive_steer_limit", self.formal_steer_limit)
        )
        info["policy_adaptive_throttle_cap"] = float(
            getattr(
                self,
                "last_policy_adaptive_throttle_cap",
                self.formal_steer_throttle_cap,
            )
        )
        info["policy_adaptive_route_error_pressure"] = float(
            getattr(self, "last_policy_adaptive_route_error_pressure", 0.0)
        )
        start_accel_cap = getattr(self, "last_policy_start_accel_cap", None)
        if start_accel_cap is not None:
            info["policy_start_accel_cap"] = float(start_accel_cap)
        info["policy_start_accel_floor"] = float(
            getattr(self, "last_policy_start_accel_floor", 0.0) or 0.0
        )
        info["policy_start_accel_floor_raw"] = float(
            getattr(self, "last_policy_start_accel_floor_raw", 0.0) or 0.0
        )
        info["policy_start_accel_floor_applied"] = bool(
            getattr(self, "last_policy_start_accel_floor_applied", False)
        )
        info["actor_scaled_action"] = env_action.astype(np.float32, copy=True)
        if "final_control_action" in info:
            final_control = np.asarray(info["final_control_action"], dtype=np.float32)
            if final_control.shape[0] >= 3:
                info["final_control_throttle"] = float(final_control[0])
                info["final_control_brake"] = float(final_control[1])
                info["final_control_steer"] = float(final_control[2])

    def _record_cost_observation(self, cost):
        if not self.cost_training_enabled:
            return
        cost = float(cost)
        if self.cost_rate_ema is None:
            self.cost_rate_ema = cost
        else:
            beta = float(np.clip(self.cost_rate_ema_beta, 0.0, 1.0))
            self.cost_rate_ema = (1.0 - beta) * float(self.cost_rate_ema) + beta * cost
        self.lagrange_observed_cost_rate = float(self.cost_rate_ema)

    def _record_episode_cost_rate(self, length):
        observed = float(self.episode_costreturn) / float(max(1, int(length)))
        self.last_episode_cost_rate = observed
        if self.cost_training_enabled:
            self.lagrange_observed_cost_rate = observed
        return observed

    def _clamp_lagrange(self):
        with torch.no_grad():
            self.raw_lag.clamp_(
                min=_softplus_inverse_scalar(1e-8),
                max=_softplus_inverse_scalar(self.max_lagrange),
            )
            self.lagrange = torch.nn.functional.softplus(self.raw_lag).clamp(
                0.0,
                self.max_lagrange,
            )

    def _should_update_actor(self):
        formal_update_step = int(
            getattr(self, "formal_online_sac_updates", self.learning_steps_sac)
        )
        return (
            formal_update_step
            >= max(0, int(getattr(self, "formal_actor_update_start_steps", 0)))
            and
            formal_update_step
            % max(1, int(getattr(self, "formal_actor_update_interval", 1)))
            == 0
        )

    def _should_update_critic(self):
        return (
            int(self.learning_steps_sac)
            % max(1, int(getattr(self, "formal_critic_update_interval", 1)))
            == 0
        )

    def _reset_random_action(self):
        self.random_action = np.zeros(self.action_shape, dtype=np.float32)
        if len(self.random_action) > 0:
            self.random_action[0] = 0.65

    def _sample_smooth_random_action(self, env):
        bias = np.zeros(self.action_shape, dtype=np.float32)
        if len(bias) > 0:
            bias[0] = 0.65
        noise_scale = np.full(self.action_shape, 0.10, dtype=np.float32)
        if len(noise_scale) > 0:
            noise_scale[0] = 0.08
        noise = self.rng.normal(loc=0.0, scale=noise_scale).astype(np.float32)
        self.random_action = 0.92 * self.random_action + 0.08 * bias + noise
        if len(self.random_action) > 0:
            self.random_action[0] = max(self.random_action[0], 0.25)
        return np.clip(self.random_action, env.action_space.low, env.action_space.high)

    @staticmethod
    def _env_float(env, name, default):
        try:
            return float(getattr(env, name, default))
        except (TypeError, ValueError):
            return float(default)

    @staticmethod
    def _env_int(env, name, default):
        try:
            return int(getattr(env, name, default))
        except (TypeError, ValueError):
            return int(default)

    @staticmethod
    def _env_bool(env, name, default):
        return bool(getattr(env, name, default))

    def _collection_progress(self, env):
        progress = getattr(env, "collection_progress_fraction", None)
        if progress is not None:
            try:
                return float(np.clip(float(progress), 0.0, 1.0))
            except (TypeError, ValueError):
                pass
        step = self._env_int(env, "collection_progress_step", 0)
        total = self._env_int(env, "collection_progress_total", 1)
        return float(np.clip(float(step) / float(max(1, total)), 0.0, 1.0))

    def _blend_collection_route_random_action(self, env, route_action):
        low = np.asarray(env.action_space.low, dtype=np.float32)
        high = np.asarray(env.action_space.high, dtype=np.float32)
        progress = self._collection_progress(env)
        route_start = self._env_float(env, "collection_route_mix_start", 0.10)
        route_end = self._env_float(env, "collection_route_mix_end", 0.90)
        noise_start = self._env_float(env, "collection_action_noise_start", 0.85)
        noise_end = self._env_float(env, "collection_action_noise_end", 0.18)
        burst_start = self._env_float(env, "collection_random_burst_prob_start", 0.35)
        burst_end = self._env_float(env, "collection_random_burst_prob_end", 0.06)
        pure_random_fraction = self._env_float(
            env,
            "collection_pure_random_fraction",
            0.0,
        )
        safe_window = self._env_bool(env, "collection_safe_random_window_active", False)
        safe_deviation = self._env_float(env, "collection_safety_deviation_m", 0.0)
        safe_yaw = self._env_float(env, "collection_safety_yaw_rad", 0.0)
        safe_speed = self._env_float(env, "collection_safety_speed_mps", float("inf"))
        safe_progress_delta = self._env_float(
            env,
            "collection_safety_progress_delta_m",
            0.0,
        )
        safe_min_speed = self._env_float(
            env,
            "collection_safe_random_min_speed_mps",
            1.50,
        )
        explore_end = self._env_float(env, "collection_explore_end_fraction", 0.35)
        strict_enabled = self._env_bool(env, "collection_strict_route_enabled", False)
        strict_start = self._env_float(env, "collection_strict_route_start_fraction", 1.0)
        min_accel = float(np.clip(
            self._env_float(env, "collection_min_normalized_accel", float(low[0])),
            float(low[0]),
            float(high[0]),
        ))
        low_speed_min_accel = float(np.clip(
            self._env_float(
                env,
                "collection_low_speed_min_normalized_accel",
                min_accel,
            ),
            float(low[0]),
            float(high[0]),
        ))
        low_speed_floor_active = bool(
            self._env_bool(env, "collection_low_speed_no_progress_active", False)
            or self._env_bool(env, "collection_recovery_active", False)
            or safe_speed < safe_min_speed
        )
        if low_speed_floor_active:
            min_accel = max(min_accel, low_speed_min_accel)
        random_steer_limit = float(np.clip(
            self._env_float(env, "collection_random_steer_limit", float(high[1])),
            0.0,
            max(abs(float(low[1])), abs(float(high[1]))),
        ))
        base_random_steer_limit = random_steer_limit
        safe_random_steer_limit = float(np.clip(
            self._env_float(env, "collection_safe_random_steer_limit", random_steer_limit),
            0.0,
            max(abs(float(low[1])), abs(float(high[1]))),
        ))
        safe_noise_start = float(np.clip(
            self._env_float(env, "collection_safe_action_noise_start", noise_start),
            0.0,
            1.0,
        ))
        safe_burst_start = float(np.clip(
            self._env_float(
                env,
                "collection_safe_random_burst_prob_start",
                burst_start,
            ),
            0.0,
            1.0,
        ))
        explore_end = float(np.clip(explore_end, 0.0, 1.0))
        strict_start = float(np.clip(strict_start, explore_end, 1.0))
        pure_random_fraction = float(
            np.clip(pure_random_fraction, 0.0, min(explore_end, strict_start))
        )
        strict_active = strict_enabled and progress >= strict_start
        recovery_route_active = bool(
            self._env_bool(env, "collection_recovery_active", False)
            or self._env_bool(env, "collection_low_speed_no_progress_active", False)
        )
        safe_window = bool(safe_window and not strict_active)
        route_action = np.clip(np.asarray(route_action, dtype=np.float32), low, high)

        if strict_active or recovery_route_active:
            action = route_action.astype(np.float32, copy=True)
            random_action = self.random_action.astype(np.float32, copy=True)
            route_weight = 1.0
            random_weight = 0.0
            noise_scale = 0.0
            burst_prob = 0.0
            burst = False
            phase = "strict_route" if strict_active else "recovery"
            self.random_action = action.astype(np.float32, copy=True)
            self.last_collection_curriculum_info = {
                "collection_progress_fraction": progress,
                "collection_explore_end_fraction": explore_end,
                "collection_strict_route_start_fraction": strict_start,
                "collection_pure_random_fraction": pure_random_fraction,
                "collection_phase": phase,
                "collection_route_weight": route_weight,
                "collection_random_weight": random_weight,
                "collection_action_noise_scale": noise_scale,
                "collection_random_burst_prob": burst_prob,
                "collection_random_burst": burst,
                "collection_strict_route_active": bool(strict_active),
                "collection_recovery_route_active": bool(recovery_route_active),
                "collection_pure_random_active": False,
                "collection_min_normalized_accel": min_accel,
                "collection_random_steer_limit": random_steer_limit,
                "collection_base_random_steer_limit": base_random_steer_limit,
                "collection_safe_random_window_active": bool(safe_window),
                "collection_safe_random_deviation_m": safe_deviation,
                "collection_safe_random_yaw_rad": safe_yaw,
                "collection_safe_random_speed_mps": safe_speed,
                "collection_safe_random_progress_delta_m": safe_progress_delta,
                "collection_effective_random_steer_limit": random_steer_limit,
                "collection_effective_min_normalized_accel": min_accel,
                "collection_low_speed_min_accel_active": low_speed_floor_active,
                "collection_route_action_accel": float(route_action[0]),
                "collection_route_action_steer": float(route_action[1]),
                "collection_random_action_accel": float(random_action[0]),
                "collection_random_action_steer": float(random_action[1]),
            }
            return action

        route_mid = route_start + 0.20 * (route_end - route_start)
        noise_mid = noise_start + 0.30 * (noise_end - noise_start)
        burst_mid = burst_start + 0.35 * (burst_end - burst_start)

        def interpolate(left, right, fraction):
            return float(np.clip(left + (right - left) * fraction, 0.0, 1.0))

        pure_random_active = bool(
            pure_random_fraction > 0.0 and progress < pure_random_fraction
        )
        if pure_random_active:
            phase = "pure_random"
            route_weight = 0.0
            noise_scale = noise_start
            burst_prob = burst_start
        elif explore_end > 0.0 and progress < explore_end:
            denominator = max(1e-9, explore_end - pure_random_fraction)
            local_progress = float(
                np.clip((progress - pure_random_fraction) / denominator, 0.0, 1.0)
            )
            phase = "explore"
            route_weight = interpolate(route_start, route_mid, local_progress)
            noise_scale = interpolate(noise_start, noise_mid, local_progress)
            burst_prob = interpolate(burst_start, burst_mid, local_progress)
        else:
            denominator = max(1e-9, strict_start - explore_end)
            local_progress = float(
                np.clip((progress - explore_end) / denominator, 0.0, 1.0)
            )
            phase = "mixed"
            route_weight = interpolate(route_mid, route_end, local_progress)
            noise_scale = interpolate(noise_mid, noise_end, local_progress)
            burst_prob = interpolate(burst_mid, burst_end, local_progress)
        if safe_window:
            strict_denominator = max(1e-9, strict_start)
            strong_fraction = float(np.clip(progress / strict_denominator, 0.0, 1.0))
            strong_random_weight = 1.0 - strong_fraction
            random_steer_limit = max(
                random_steer_limit,
                base_random_steer_limit
                + (safe_random_steer_limit - base_random_steer_limit)
                * strong_random_weight,
            )
            noise_scale = max(
                noise_scale,
                safe_noise_start + (noise_end - safe_noise_start) * strong_fraction,
            )
            burst_prob = max(
                burst_prob,
                safe_burst_start + (burst_end - safe_burst_start) * strong_fraction,
            )
            random_steer_limit = float(np.clip(
                random_steer_limit,
                0.0,
                max(abs(float(low[1])), abs(float(high[1]))),
            ))
            noise_scale = float(np.clip(noise_scale, 0.0, 1.0))
            burst_prob = float(np.clip(burst_prob, 0.0, 1.0))
        random_weight = 1.0 - route_weight

        burst = bool(self.rng.random() < burst_prob)
        target_random = self.rng.uniform(low=low, high=high, size=self.action_shape).astype(np.float32)
        target_random[0] = max(float(target_random[0]), min_accel)
        target_random[1] = float(np.clip(target_random[1], -random_steer_limit, random_steer_limit))
        if burst:
            random_action = target_random
        else:
            prior_random = self.random_action.astype(np.float32, copy=True)
            prior_random[0] = max(float(prior_random[0]), min_accel)
            prior_random[1] = float(np.clip(
                prior_random[1],
                -random_steer_limit,
                random_steer_limit,
            ))
            self.random_action = 0.75 * prior_random + 0.25 * target_random
            random_action = self.random_action.astype(np.float32, copy=True)
        random_action[0] = max(float(random_action[0]), min_accel)
        random_action[1] = float(np.clip(random_action[1], -random_steer_limit, random_steer_limit))

        span = high - low
        noise = self.rng.uniform(
            low=-0.5 * span * noise_scale,
            high=0.5 * span * noise_scale,
            size=self.action_shape,
        ).astype(np.float32)
        action = route_weight * route_action + random_weight * random_action + noise
        action[0] = max(float(action[0]), min_accel)
        action = np.clip(action, low, high).astype(np.float32)
        self.random_action = action.astype(np.float32, copy=True)
        self.last_collection_curriculum_info = {
            "collection_progress_fraction": progress,
            "collection_explore_end_fraction": explore_end,
            "collection_strict_route_start_fraction": strict_start,
            "collection_pure_random_fraction": pure_random_fraction,
            "collection_phase": phase,
            "collection_route_weight": route_weight,
            "collection_random_weight": random_weight,
            "collection_action_noise_scale": noise_scale,
            "collection_random_burst_prob": burst_prob,
            "collection_random_burst": burst,
            "collection_strict_route_active": False,
            "collection_recovery_route_active": False,
            "collection_pure_random_active": pure_random_active,
            "collection_min_normalized_accel": min_accel,
            "collection_random_steer_limit": random_steer_limit,
            "collection_base_random_steer_limit": base_random_steer_limit,
            "collection_safe_random_window_active": bool(safe_window),
            "collection_safe_random_deviation_m": safe_deviation,
            "collection_safe_random_yaw_rad": safe_yaw,
            "collection_safe_random_speed_mps": safe_speed,
            "collection_safe_random_progress_delta_m": safe_progress_delta,
            "collection_effective_random_steer_limit": random_steer_limit,
            "collection_effective_min_normalized_accel": min_accel,
            "collection_low_speed_min_accel_active": low_speed_floor_active,
            "collection_route_action_accel": float(route_action[0]),
            "collection_route_action_steer": float(route_action[1]),
            "collection_random_action_accel": float(random_action[0]),
            "collection_random_action_steer": float(random_action[1]),
        }
        return action

    def _sample_collection_action(self, env):
        self.last_collection_curriculum_info = {}
        route_guided = getattr(env, "sample_route_guided_action", None)
        if route_guided is None:
            route_guided = getattr(env, "route_guided_action", None)
        if (
            getattr(env, "collection_mode", False)
            and getattr(env, "route_guided_collection", False)
        ):
            if route_guided is None:
                raise RuntimeError("Route-guided collection is enabled but no route action provider exists.")
            action = route_guided()
            if action is not None:
                action = self._blend_collection_route_random_action(env, action)
                setter = getattr(env, "set_collection_curriculum_diagnostics", None)
                if setter is not None:
                    setter(self.last_collection_curriculum_info)
                return action
            raise RuntimeError("Route-guided collection failed to produce an action.")
        return self._sample_smooth_random_action(env)

    def set_formal_random_exploration_active(self, enabled):
        self.formal_random_exploration_active = bool(enabled)

    def set_formal_actor_health_guard_active(self, enabled):
        self.formal_actor_health_guard_active = bool(enabled)

    def _sample_formal_random_action(self, env):
        low = np.asarray(env.action_space.low, dtype=np.float32)
        high = np.asarray(env.action_space.high, dtype=np.float32)
        target = self.rng.uniform(low=low, high=high, size=self.action_shape)
        target = np.where(np.isfinite(target), target, 0.0).astype(np.float32)
        min_accel = float(
            np.clip(
                getattr(self, "formal_random_min_normalized_accel", 0.25),
                float(low[0]),
                float(high[0]),
            )
        )
        max_accel = float(
            np.clip(
                getattr(self, "formal_random_max_normalized_accel", 0.60),
                min_accel,
                float(high[0]),
            )
        )
        steer_limit = float(
            np.clip(
                getattr(self, "formal_random_steer_limit", 0.45),
                0.0,
                max(abs(float(low[1])), abs(float(high[1]))),
            )
        )
        if len(target) > 0:
            target[0] = float(self.rng.uniform(min_accel, max_accel))
        if len(target) > 1:
            target[1] = float(self.rng.uniform(-steer_limit, steer_limit))
        previous = np.clip(
            np.asarray(self.random_action, dtype=np.float32),
            low,
            high,
        )
        if len(previous) > 0:
            previous[0] = float(np.clip(previous[0], min_accel, max_accel))
        if len(previous) > 1:
            previous[1] = float(np.clip(previous[1], -steer_limit, steer_limit))
        action = 0.85 * previous + 0.15 * target
        action = np.clip(action, low, high).astype(np.float32)
        if len(action) > 0:
            action[0] = float(np.clip(action[0], min_accel, max_accel))
        if len(action) > 1:
            action[1] = float(np.clip(action[1], -steer_limit, steer_limit))
        self.random_action = action.astype(np.float32, copy=True)
        self.last_unshaped_policy_action = action.astype(np.float32, copy=True)
        self.last_raw_policy_action = action.astype(np.float32, copy=True)
        self.last_policy_steer_limited = False
        self.last_policy_throttle_limited = False
        self.last_policy_steer_for_throttle = (
            abs(float(action[1])) if len(action) >= 2 else 0.0
        )
        self.last_policy_turn_throttle_cap = 1.0
        self.last_policy_adaptive_envelope_active = False
        self.last_policy_adaptive_steer_limit = 1.0
        self.last_policy_adaptive_throttle_cap = 1.0
        self.last_policy_adaptive_route_error_pressure = 0.0
        self.last_policy_start_accel_cap = None
        self.last_policy_start_accel_floor = 0.0
        self.last_policy_start_accel_floor_raw = 0.0
        self.last_policy_start_accel_floor_applied = False
        self.last_policy_low_progress_context = False
        return action
    
    def preprocess(self, ob):
       
        ob_laststate = ob.last_state
        state = {}
        # state expand seq dim
        state['camera'] = torch.tensor(ob_laststate['camera'], dtype=torch.uint8, device=self.device).float().div_(255.0).unsqueeze_(0)
        state['lidar'] = torch.tensor(ob_laststate['lidar'], dtype=torch.uint8, device=self.device).float().div_(255.0).unsqueeze_(0)
        state['birdeye'] = torch.tensor(ob_laststate['birdeye'], dtype=torch.uint8, device=self.device).float().div_(255.0).unsqueeze_(0)
        with torch.no_grad():
            feature = self.latent.get_features(state)
        # state expand batch dim, seq dim
        action = torch.tensor(ob.last_action, dtype=torch.float, device=self.device).unsqueeze(0).unsqueeze(0)
            
        if self.z2 is None:
            z1_mean, z1_std = self.latent.z1_posterior_init(feature)
            self.z1 = z1_mean + torch.randn_like(z1_std) * z1_std
            z2_mean, z2_std = self.latent.z2_posterior_init(self.z1)
            self.z2 = z2_mean + torch.randn_like(z2_std) * z2_std
        else:
            z1_mean, z1_std = self.latent.z1_posterior(torch.cat([feature, self.z2, action], dim=-1))
            self.z1 = z1_mean + torch.randn_like(z1_std) * z1_std
            # q(z2(t) | z1(t), z2(t-1), a(t-1))
            z2_mean, z2_std = self.latent.z2_posterior(torch.cat([self.z1, self.z2, action], dim=-1))
            self.z2 = z2_mean + torch.randn_like(z2_std) * z2_std
        
        return torch.cat([self.z1,self.z2],dim=-1)
    
    def explore(self, ob):
        z = self.preprocess(ob)
        with torch.no_grad():
            action = self.actor.sample(z)[0][0]
        raw_action = action.cpu().numpy()[0]
        shaped_action, safety_info = self._apply_formal_action_safety_np(raw_action)
        scaled_action = self._scale_action_np(shaped_action)
        self.last_unshaped_policy_action = safety_info["unshaped"]
        self.last_raw_policy_action = shaped_action
        self.last_policy_steer_limited = safety_info["steer_limited"]
        self.last_policy_throttle_limited = safety_info["throttle_limited"]
        self.last_policy_steer_for_throttle = safety_info["steer_for_throttle"]
        self.last_policy_turn_throttle_cap = safety_info["turn_throttle_cap"]
        self.last_policy_adaptive_envelope_active = safety_info[
            "adaptive_envelope_active"
        ]
        self.last_policy_adaptive_steer_limit = safety_info["adaptive_steer_limit"]
        self.last_policy_adaptive_throttle_cap = safety_info[
            "adaptive_throttle_cap"
        ]
        self.last_policy_adaptive_route_error_pressure = safety_info[
            "adaptive_route_error_pressure"
        ]
        self.last_policy_start_accel_cap = safety_info["start_accel_cap"]
        self.last_policy_start_accel_floor = safety_info["start_accel_floor"]
        self.last_policy_start_accel_floor_raw = safety_info["start_accel_floor_raw"]
        self.last_policy_start_accel_floor_applied = safety_info[
            "start_accel_floor_applied"
        ]
        self.last_policy_low_progress_context = safety_info["low_progress_context"]
        self.last_scaled_policy_action = scaled_action
        return scaled_action

    def exploit(self, ob):
        z = self.preprocess(ob)
        with torch.no_grad():
            action = self.actor(z)
        raw_action = action.cpu().numpy()[0][0]
        shaped_action, safety_info = self._apply_formal_action_safety_np(raw_action)
        scaled_action = self._scale_action_np(shaped_action)
        self.last_unshaped_policy_action = safety_info["unshaped"]
        self.last_raw_policy_action = shaped_action
        self.last_policy_steer_limited = safety_info["steer_limited"]
        self.last_policy_throttle_limited = safety_info["throttle_limited"]
        self.last_policy_steer_for_throttle = safety_info["steer_for_throttle"]
        self.last_policy_turn_throttle_cap = safety_info["turn_throttle_cap"]
        self.last_policy_adaptive_envelope_active = safety_info[
            "adaptive_envelope_active"
        ]
        self.last_policy_adaptive_steer_limit = safety_info["adaptive_steer_limit"]
        self.last_policy_adaptive_throttle_cap = safety_info[
            "adaptive_throttle_cap"
        ]
        self.last_policy_adaptive_route_error_pressure = safety_info[
            "adaptive_route_error_pressure"
        ]
        self.last_policy_start_accel_cap = safety_info["start_accel_cap"]
        self.last_policy_start_accel_floor = safety_info["start_accel_floor"]
        self.last_policy_start_accel_floor_raw = safety_info["start_accel_floor_raw"]
        self.last_policy_start_accel_floor_applied = safety_info[
            "start_accel_floor_applied"
        ]
        self.last_policy_low_progress_context = safety_info["low_progress_context"]
        self.last_scaled_policy_action = scaled_action
        return scaled_action

    @staticmethod
    def _assert_formal_collection_guards_disabled(info):
        active = []
        for name in (
            "route_guided_used",
            "collection_recovery_active",
            "collection_strict_route_active",
            "collection_low_speed_no_progress_active",
            "collection_low_speed_brake_suppressed",
        ):
            if bool(info.get(name, False)):
                active.append(name)
        if active:
            raise RuntimeError(
                "Formal RL collection guard triggered: %s. Formal RL must remain actor-only."
                % ", ".join(active)
            )

    def step(self, env, ob, t, is_random, writer=None):
        del writer
        
        t += 1

        formal_random = bool(getattr(self, "formal_random_exploration_active", False))
        guard_action_prior = bool(
            getattr(self, "formal_actor_health_guard_active", False)
        )
        if is_random:
            action = self._sample_collection_action(env)
            self.last_raw_policy_action = None
        elif formal_random:
            if hasattr(env, "set_collection_mode"):
                env.set_collection_mode(False)
            action = self._sample_formal_random_action(env)
        elif guard_action_prior:
            if hasattr(env, "set_collection_mode"):
                env.set_collection_mode(False)
            action = self.explore(ob)
        else:
            if hasattr(env, "set_collection_mode"):
                env.set_collection_mode(False)
            action = self.explore(ob)

        state, reward, done, _, info = env.step(action)
        if is_random and self.last_collection_curriculum_info:
            info.update(self.last_collection_curriculum_info)
        if not is_random:
            self._assert_formal_collection_guards_disabled(info)
        info["formal_initial_random_exploration_active"] = bool(formal_random)
        info["formal_actor_health_guard_action_prior_active"] = bool(
            guard_action_prior
        )
        replay_action = self._executed_action_from_info(info, action)
        self._attach_action_info(info, action, replay_action)
        self.last_info = dict(info)
        self.last_episode_summary = None
        cost = info["cost"]
        self.lastcost = cost
        self.episode_costreturn += cost
        self.episode_rewardreturn += reward
        self.episode_length = int(t)
        self._record_cost_observation(cost)
        training_cost = cost if self.cost_training_enabled else 0.0
        mask = False if t >= env._max_episode_steps else done
        ob.append(state, replay_action)

        self.buffer.append(replay_action, reward, mask, state, done, training_cost)

        if done:
            if not is_random:
                self.last_costreturn = self.episode_costreturn
                episode_cost_rate = self._record_episode_cost_rate(t)
                
                self.epoch_costreturns.append(self.episode_costreturn)
                self.epoch_rewardreturns.append(self.episode_rewardreturn)
                self.last_episode_summary = {
                    "length": int(t),
                    "reward_return": float(self.episode_rewardreturn),
                    "cost_return": float(self.episode_costreturn),
                    "cost_rate": float(episode_cost_rate),
                    "terminal_reason": str(info.get("terminal_reason", "")),
                    "success": float(info.get("is_success", False)),
                    "collision": float(info.get("is_collision", False)),
                    "timeout": float(info.get("is_timeout", False)),
                    "offroad": float(info.get("is_offroad", False)),
                    "solid_or_offroad_wheel": float(
                        info.get(
                            "solid_or_offroad_wheel",
                            info.get("is_solid_or_offroad_wheel", False),
                        )
                    ),
                    "route_deviation": float(info.get("route_deviation", False)),
                    "stuck": float(info.get("is_stuck", False)),
                    "idle_no_action_stuck": float(
                        info.get("idle_no_action_stuck", False)
                    ),
                }

            self.episode_costreturn = 0
            self.episode_rewardreturn = 0
            self.episode_length = 0
            t = 0
            try:
                state, info = env.reset()
            except Exception as exc:
                if self.last_episode_summary is not None:
                    self.last_episode_summary["reset_failed"] = 1.0
                    self.last_episode_summary["reset_error"] = str(exc)
                self.last_info = dict(self.last_info)
                self.last_info["terminal_reason"] = "carla_reset_failed"
                self.last_info["reset_error"] = str(exc)
                raise RuntimeError(
                    "Formal RL reset failed after terminal episode; "
                    "diagnostics were attached to the last episode summary."
                ) from exc
            ob.reset_episode(state)
            self.buffer.reset_episode(state)
            self.z1 = None
            self.z2 = None
            self._reset_random_action()

        return t

    def update_actor(self, z, feature_action, writer, replay_action=None):
        del feature_action
        policy_action, log_pi = self.actor.sample(z)
        action = self._scale_action_tensor(policy_action)
        q1, q2 = self.critic(z, action)
        if self.cost_training_enabled:
            c1, c2 = self.safety_critic(z, action)
            cost_penalty = self._actor_cost_penalty(c1, c2)
        else:
            cost_penalty = 0.0
        
        loss_actor_base = -torch.mean(
            torch.min(q1, q2) - self.alpha * log_pi - cost_penalty,
            dim=0,
        )
        replay_prior_action = (
            replay_action if self.formal_online_replay_action_prior else None
        )
        loss_prior = self._formal_action_prior_loss(
            policy_action,
            replay_prior_action,
            include_replay_mse=self.formal_online_replay_action_prior,
        )
        loss_actor = self._formal_scaled_actor_q_loss(loss_actor_base) + loss_prior

        self.optim_actor.zero_grad()
        loss_actor.backward(retain_graph=False)
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.grad_clip_norm*2)
        self.optim_actor.step()

        with torch.no_grad():
            entropy = -log_pi.detach().mean()   
        loss_alpha = -self.log_alpha * (self.target_entropy - entropy)

        self.optim_alpha.zero_grad()
        loss_alpha.backward(retain_graph=False)
        torch.nn.utils.clip_grad_norm_(self.log_alpha, self.grad_clip_norm)
        self.optim_alpha.step()
        with torch.no_grad():
            self.alpha = self.log_alpha.exp()
            self.last_loss_actor = float(loss_actor.detach().cpu().item())
            self.last_loss_actor_base = float(loss_actor_base.detach().cpu().item())
            self.last_loss_actor_prior = float(loss_prior.detach().cpu().item())
            self.last_loss_alpha = float(loss_alpha.detach().cpu().item())
            self.last_stats_alpha = float(self.alpha.detach().cpu().item())
            self.last_stats_entropy = float(entropy.detach().cpu().item())
        
        if self.learning_steps_sac % self.record_interval == 0:
            writer.add_scalar(LOSS_ACTOR, loss_actor.item(), self.learning_steps_sac)
            writer.add_scalar("loss/actor_base", loss_actor_base.item(), self.learning_steps_sac)
            writer.add_scalar("loss/actor_action_prior", loss_prior.item(), self.learning_steps_sac)
            writer.add_scalar(
                "loss/actor_q_loss_scale",
                float(getattr(self, "last_formal_actor_q_loss_scale", 1.0)),
                self.learning_steps_sac,
            )
            writer.add_scalar(LOSS_ALPHA, loss_alpha.item(), self.learning_steps_sac)
            writer.add_scalar(STATS_ALPHA, self.alpha.item(), self.learning_steps_sac)
            writer.add_scalar(STATS_ENTROPY, entropy.item(), self.learning_steps_sac)

    def update_actor_bc(self, writer):
        state_, action_, reward, _, cost = self.buffer.sample_sac(self.batch_size_sac)
        z, _, replay_action, _, _ = self.prepare_batch(state_, action_)
        target_raw = self._unscale_action_tensor(replay_action.detach())
        actor_output = self.actor.net(z)
        mean, log_std = torch.chunk(actor_output, 2, dim=-1)
        policy_action = torch.tanh(mean)
        bc_diff = (policy_action - target_raw).pow(2)
        if bc_diff.size(-1) >= 1:
            bc_diff[:, 0] = bc_diff[:, 0] * float(
                getattr(self, "formal_bc_accel_loss_weight", 1.0)
            )
        if bc_diff.size(-1) >= 2:
            bc_diff[:, 1] = bc_diff[:, 1] * float(
                getattr(self, "formal_bc_steer_loss_weight", 1.0)
            )
        loss_per_sample = bc_diff.mean(dim=-1)
        if bool(getattr(self, "formal_bc_quality_weight_enabled", False)):
            reward_score = torch.clamp(
                torch.relu(reward.detach().view(-1))
                / float(getattr(self, "formal_bc_quality_reward_scale", 400.0)),
                0.0,
                1.0,
            )
            cost_score = torch.exp(
                -torch.relu(cost.detach().view(-1))
                / float(getattr(self, "formal_bc_quality_cost_scale", 80.0))
            )
            weights = (
                1.0
                + float(getattr(self, "formal_bc_quality_reward_bonus", 0.0))
                * reward_score
            ) * cost_score
            weights = torch.clamp(
                weights,
                min=float(getattr(self, "formal_bc_quality_min_weight", 0.1)),
                max=float(getattr(self, "formal_bc_quality_max_weight", 5.0)),
            )
            loss_bc = (loss_per_sample * weights).sum() / weights.sum().clamp_min(1e-6)
        else:
            loss_bc = loss_per_sample.mean()
        loss_std = torch.nn.functional.relu(log_std + 3.0).pow(2).mean()
        loss_prior = self._formal_action_prior_loss(
            policy_action,
            replay_action,
            online_schedule=False,
        )
        loss = self.formal_bc_loss_weight * loss_bc + 0.01 * loss_std + loss_prior

        self.optim_actor.zero_grad()
        loss.backward(retain_graph=False)
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.grad_clip_norm*2)
        self.optim_actor.step()

        if writer is not None:
            writer.add_scalar("loss/formal_actor_bc", loss_bc.item(), self.learning_steps_sac)
            writer.add_scalar(
                "loss/formal_actor_bc_log_std",
                loss_std.item(),
                self.learning_steps_sac,
            )
            writer.add_scalar("loss/formal_actor_bc_prior", loss_prior.item(), self.learning_steps_sac)
        return float(loss.detach().cpu().item())

    def update_latent(self, writer):
        self.learning_steps_latent += 1
        state_, action_, reward_, done_, cost_ = self.buffer.sample_latent(self.batch_size_latent)
        loss_kld, loss_image, loss_reward, loss_cost = self.latent.calculate_loss(state_, action_, reward_, done_, cost_)
        if not self.cost_training_enabled:
            loss_cost = torch.zeros((), device=self.device, dtype=loss_reward.dtype)

        self.optim_latent.zero_grad()
        (loss_kld + loss_image + loss_reward + loss_cost).backward()
        torch.nn.utils.clip_grad_norm_(self.latent.parameters(), self.grad_clip_norm)
        self.optim_latent.step()
        with torch.no_grad():
            self.last_loss_latent_kld = float(loss_kld.detach().cpu().item())
            self.last_loss_latent_reward = float(loss_reward.detach().cpu().item())
            self.last_loss_latent_image = float(loss_image.detach().cpu().item())
            self.last_loss_latent_cost = float(loss_cost.detach().cpu().item())

        if self.learning_steps_latent % self.record_interval == 0:
            x_concat = self.latent.sample_latent(state_, action_)
            sample_dir = getattr(self, "sample_dir", SAMPLE_DIR)
            os.makedirs(sample_dir, exist_ok=True)
            img_grid = make_grid(x_concat, nrow=self.num_sequences+1)
            save_image(img_grid, os.path.join(sample_dir, SAMPLE_LATENT_TEMPLATE.format(self.learning_steps_latent)))
            writer.add_image("sample_image", img_grid, global_step = self.learning_steps_latent)

        if self.learning_steps_latent % self.record_interval == 0:
            writer.add_scalar(LOSS_KLD, loss_kld.item(), self.learning_steps_latent)
            writer.add_scalar(LOSS_REWARD, loss_reward.item(), self.learning_steps_latent)
            if self.cost_training_enabled:
                writer.add_scalar("loss/cost", loss_cost.item(), self.learning_steps_latent)
            writer.add_scalar(LOSS_IMAGE, loss_image.item(), self.learning_steps_latent)

    def update_lag(self, t, writer):
        del t
        if not self.cost_training_enabled:
            return
        try:
            observed_cost_rate = float(self.lagrange_observed_cost_rate)
        except (AttributeError, TypeError, ValueError):
            return
        if not np.isfinite(observed_cost_rate):
            return
        target_cost_rate = float(self.target_cost_rate)
        loss_lag = (
            torch.nn.functional.softplus(self.raw_lag)
            / torch.nn.functional.softplus(self.raw_lag).detach()
            * (target_cost_rate - observed_cost_rate)
        ).mean()

        self.optim_lagrange.zero_grad()
        loss_lag.backward(retain_graph=False)
        torch.nn.utils.clip_grad_norm_(self.raw_lag, self.grad_clip_norm*50)
        self.optim_lagrange.step()
        
        self._clamp_lagrange()
        
        if self.learning_steps_sac % self.record_interval == 0:
            writer.add_scalar("stats/lag", self.lagrange.item(), self.learning_steps_sac)
            writer.add_scalar("train/lagrange", self.lagrange.item(), self.learning_steps_sac)
            writer.add_scalar("train/lag_observed_cost_rate", observed_cost_rate, self.learning_steps_sac)
            writer.add_scalar("train/target_cost_rate", target_cost_rate, self.learning_steps_sac)

    def update_sac(self, writer):
        self.learning_steps_sac += 1
        self.formal_online_sac_updates = int(
            getattr(self, "formal_online_sac_updates", 0)
        ) + 1
        self.last_actor_update_applied = False
        self.last_critic_update_applied = False
        if not self._should_update_critic():
            return
        state_, action_, reward, done, cost = self.buffer.sample_sac(self.batch_size_sac)
        z, next_z, action, feature_action, next_feature_action = self.prepare_batch(state_, action_)

        self.update_critic(z, next_z, action, next_feature_action, reward, done, writer)
        if self.cost_training_enabled:
            self.update_safety_critic(z, next_z, action, next_feature_action, cost, done, writer)
        self.last_critic_update_applied = True
        if self._should_update_actor():
            self.update_actor(z, feature_action, writer, replay_action=action)
            self.last_actor_update_applied = True
        soft_update(self.critic_target, self.critic, self.tau)
        if self.cost_training_enabled:
            soft_update(self.safety_critic_target, self.safety_critic, self.tau)

    def update_critics_only(self, writer):
        self.learning_steps_sac += 1
        self.last_actor_update_applied = False
        self.last_critic_update_applied = False
        if not self._should_update_critic():
            return
        state_, action_, reward, done, cost = self.buffer.sample_sac(self.batch_size_sac)
        z, next_z, action, _, next_feature_action = self.prepare_batch(state_, action_)

        self.update_critic(z, next_z, action, next_feature_action, reward, done, writer)
        if self.cost_training_enabled:
            self.update_safety_critic(z, next_z, action, next_feature_action, cost, done, writer)
        self.last_critic_update_applied = True
        soft_update(self.critic_target, self.critic, self.tau)
        if self.cost_training_enabled:
            soft_update(self.safety_critic_target, self.safety_critic, self.tau)
    
    def prepare_batch(self, state_, action_):
        with torch.no_grad():
            # f(1:t+1)
            feature_ = self.latent.get_features(state_)
            # z(1:t+1)
            z_ = torch.cat(self.latent.sample_posterior(feature_, action_)[2:4], dim=-1)

        # z(t), z(t+1)
        z, next_z = z_[:, -2], z_[:, -1]
        # a(t)
        action = action_[:, -1]
        # fa(t)=(x(1:t), a(1:t-1)), fa(t+1)=(x(2:t+1), a(2:t))
        feature_action, next_feature_action = self.create_feature_actions(feature_, action_)

        return z, next_z, action, feature_action, next_feature_action
   
    def update_critic(self, z, next_z, action, next_feature_action, reward, done, writer):
        del next_feature_action
        curr_q1, curr_q2 = self.critic(z, action)
        with torch.no_grad():
            next_policy_action, log_pi = self.actor.sample(next_z)
            next_action = self._scale_action_tensor(next_policy_action)
            next_q1, next_q2 = self.critic_target(next_z, next_action)
            next_q = torch.min(next_q1, next_q2) - self.alpha * log_pi
        target_q = reward + (1.0 - done) * self.gamma * next_q
        loss_critic = (curr_q1 - target_q).pow_(2).mean() + (curr_q2 - target_q).pow_(2).mean()

        self.optim_critic.zero_grad()
        loss_critic.backward(retain_graph=False)
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self.grad_clip_norm)
        self.optim_critic.step()
        with torch.no_grad():
            self.last_loss_critic = float(loss_critic.detach().cpu().item())

        if self.learning_steps_sac % self.record_interval== 0:
            writer.add_scalar(LOSS_CRITIC, loss_critic.item(), self.learning_steps_sac)
    
    def update_safety_critic(self, z, next_z, action, next_feature_action, cost, done, writer):
        if not self.cost_training_enabled:
            return
        del next_feature_action

        curr_c1, curr_c2 = self.safety_critic(z, action)
        with torch.no_grad():
            next_policy_action, _ = self.actor.sample(next_z)
            next_action = self._scale_action_tensor(next_policy_action)
            next_c1, next_c2 = self.safety_critic_target(next_z, next_action)
            next_c = torch.min(next_c1, next_c2)
            target_c = cost + (1.0 - done) * self.gamma_c * next_c
        loss_safety_critic = (curr_c1 - target_c).pow_(2).mean() + (
            curr_c2 - target_c
        ).pow_(2).mean()

        self.optim_safety_critic.zero_grad()
        loss_safety_critic.backward(retain_graph=False)
        torch.nn.utils.clip_grad_norm_(self.safety_critic.parameters(), self.grad_clip_norm)
        self.optim_safety_critic.step()

        if self.learning_steps_sac % self.record_interval == 0:
            writer.add_scalar("loss/safety_critic", loss_safety_critic.item(), self.learning_steps_sac)
