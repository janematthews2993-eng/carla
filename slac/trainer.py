import cv2
import json
import os
import shutil
import torch
from collections import deque
from datetime import timedelta
from time import sleep, time

import numpy as np
import pandas as pd
from tensorboardX import SummaryWriter
from tqdm import tqdm
from slac.utils import sample_reproduction_sensors


class SlacObservation:
    """
    Observation for SLAC.
    """

    def __init__(self, state_shape, action_shape, num_sequences):
        self.state_shape = state_shape
        self.action_shape = action_shape
        self.num_sequences = num_sequences
        self._state = {}

    def reset_episode(self, state):
        self._state.clear()
        self._state['camera'] = deque(maxlen=self.num_sequences)
        self._state['lidar'] = deque(maxlen=self.num_sequences)
        self._state['birdeye'] = deque(maxlen=self.num_sequences)
        self._action = deque(maxlen=self.num_sequences - 1)
        for _ in range(self.num_sequences - 1):
            self._state['camera'].append(np.zeros(self.state_shape, dtype=np.uint8))
            self._state['lidar'].append(np.zeros(self.state_shape, dtype=np.uint8))
            self._state['birdeye'].append(np.zeros(self.state_shape, dtype=np.uint8))
            self._action.append(np.zeros(self.action_shape, dtype=np.float32))
        self._state['camera'].append(state['camera'])
        self._state['lidar'].append(state['lidar'])
        self._state['birdeye'].append(state['birdeye'])

    def append(self, state, action):
        self._state['camera'].append(state['camera'])
        self._state['lidar'].append(state['lidar'])
        self._state['birdeye'].append(state['birdeye'])
        self._action.append(action)

    @property
    def state(self):
        s = {
            'camera': np.array(self._state['camera'])[None, ...],
            'lidar': np.array(self._state['lidar'])[None, ...],
            'birdeye': np.array(self._state['birdeye'])[None, ...]}
        return s
    
    @property
    def last_state(self):
        s = {
            'camera': np.array(self._state['camera'][-1])[None, ...],
            'lidar': np.array(self._state['lidar'][-1])[None, ...],
            'birdeye': np.array(self._state['birdeye'][-1])[None, ...]}
        return s

    @property
    def action(self):
        return np.array(self._action).reshape(1, -1)

    @property
    def last_action(self):
        return np.array(self._action[-1])


class Trainer:
    """
    Trainer for SLAC.
    """

    def __init__(
        self,
        env,
        env_test,
        algo,
        log_dir,
        seed=0,
        num_steps=3 * 10 ** 6,
        initial_collection_steps=2* 10 ** 4,
        initial_learning_steps=10 ** 4,
        collect_with_policy=False,
        num_sequences=8,
        eval_interval=1*10 ** 3,
        num_eval_episodes=3,
        env_steps_per_train_step=1,
        action_repeat=1,
        train_steps_per_iter=1,
        show_opencv_display=False,
        resume_training=True,
        checkpoint_interval=0,
        checkpoint_keep=5,
    ):
        # Env to collect samples.
        self.env = env
        #self.env.seed(seed)
        self.train_steps_per_iter = train_steps_per_iter
        # Env for evaluation.
        self.env_test = env_test
        #self.env_test.seed(2 ** 31 - seed)

        np.random.seed(seed)

        # Observations for training and evaluation.
        self.ob = SlacObservation(env.observation_space.shape, env.action_space.shape, num_sequences)
        self.ob_test = SlacObservation(env.observation_space.shape, env.action_space.shape, num_sequences)

        # Algorithm to learn.
        self.algo = algo

        # Log setting.
        self.log = {"step": [], "return": [], "cost": []}
        self.log_dir = log_dir
        self.summary_dir = os.path.join(log_dir, "summary")
        self.results_dir = os.path.join(log_dir, "results")
        self.model_root_dir = os.path.join(log_dir, "models")
        self.model_dir = os.path.join(self.model_root_dir, "latest")
        self.checkpoint_dir = os.path.join(log_dir, "checkpoints")
        for path in (
            self.log_dir,
            self.summary_dir,
            self.results_dir,
            self.model_dir,
            self.checkpoint_dir,
        ):
            os.makedirs(path, exist_ok=True)
        self.csv_path = os.path.join(self.results_dir, "log.csv")
        self.progress_path = os.path.join(self.results_dir, "progress.json")
        self.checkpoint_path = os.path.join(self.checkpoint_dir, "latest.pt")
        self.writer = SummaryWriter(log_dir=self.summary_dir, flush_secs=60)
        self.algo.sample_dir = os.path.join(self.results_dir, "latent_samples")
        self._load_existing_log()

        # Other parameters.
        self.action_repeat = action_repeat
        self.num_steps = num_steps
        self.initial_collection_steps = initial_collection_steps
        self.initial_learning_steps = initial_learning_steps
        self.eval_interval = eval_interval
        self.num_eval_episodes = num_eval_episodes
        self.env_steps_per_train_step=env_steps_per_train_step
        self.collect_with_policy = collect_with_policy
        self.show_opencv_display = show_opencv_display
        self.resume_training = resume_training
        self.checkpoint_interval = checkpoint_interval
        self.checkpoint_keep = max(1, checkpoint_keep)

        # Time to start training.
        self.start_time = time()

    def _load_existing_log(self):
        if not os.path.exists(self.csv_path):
            return
        try:
            data = pd.read_csv(self.csv_path)
            for key in self.log:
                if key in data:
                    self.log[key] = data[key].tolist()
        except Exception as exc:
            print(f"Skip existing log.csv because it cannot be read: {exc}")

    def _torch_load(self, path):
        try:
            return torch.load(path, map_location=self.algo.device, weights_only=False)
        except TypeError:
            return torch.load(path, map_location=self.algo.device)

    def _atomic_torch_save(self, payload, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp_path = f"{path}.tmp"
        torch.save(payload, tmp_path)
        os.replace(tmp_path, path)

    def _atomic_json_save(self, payload, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp_path = f"{path}.tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        os.replace(tmp_path, path)

    def _optimizer_to_device(self, optimizer):
        for state in optimizer.state.values():
            for key, value in state.items():
                if torch.is_tensor(value):
                    state[key] = value.to(self.algo.device)

    def _move_buffer_to_device(self):
        buffer = self.algo.buffer
        buffer.device = self.algo.device
        for name in ("action_", "reward_", "done_", "cost_"):
            value = getattr(buffer, name, None)
            if torch.is_tensor(value):
                setattr(buffer, name, value.to(self.algo.device))

    def _algo_checkpoint_state(self):
        model_names = (
            "latent",
            "actor",
            "critic",
            "critic_target",
            "safety_critic",
            "safety_critic_target",
        )
        optimizer_names = (
            "optim_actor",
            "optim_critic",
            "optim_safety_critic",
            "optim_alpha",
            "optim_lagrange",
            "optim_latent",
        )
        scheduler_names = (
            "sched_actor",
            "sched_critic",
            "sched_safety_critic",
            "sched_alpha",
            "sched_lagrange",
            "sched_latent",
        )
        state = {
            "models": {
                name: getattr(self.algo, name).state_dict()
                for name in model_names
                if hasattr(self.algo, name)
            },
            "optimizers": {
                name: getattr(self.algo, name).state_dict()
                for name in optimizer_names
                if hasattr(self.algo, name)
            },
            "schedulers": {
                name: getattr(self.algo, name).state_dict()
                for name in scheduler_names
                if hasattr(self.algo, name)
            },
            "buffer": self.algo.buffer,
            "learning_steps_sac": self.algo.learning_steps_sac,
            "learning_steps_latent": self.algo.learning_steps_latent,
            "random_action": np.array(self.algo.random_action, copy=True),
            "epoch_costreturns": list(self.algo.epoch_costreturns),
            "epoch_rewardreturns": list(self.algo.epoch_rewardreturns),
            "episode_costreturn": self.algo.episode_costreturn,
            "episode_rewardreturn": self.algo.episode_rewardreturn,
            "lastcost": getattr(self.algo, "lastcost", None),
        }
        if hasattr(self.algo, "log_alpha"):
            state["log_alpha"] = self.algo.log_alpha.detach().clone()
        if hasattr(self.algo, "raw_lag"):
            state["raw_lag"] = self.algo.raw_lag.detach().clone()
        return state

    def _restore_algo_state(self, state):
        for name, model_state in state.get("models", {}).items():
            if hasattr(self.algo, name):
                getattr(self.algo, name).load_state_dict(model_state)

        if "log_alpha" in state and hasattr(self.algo, "log_alpha"):
            self.algo.log_alpha.data.copy_(state["log_alpha"].to(self.algo.device))
        if "raw_lag" in state and hasattr(self.algo, "raw_lag"):
            self.algo.raw_lag.data.copy_(state["raw_lag"].to(self.algo.device))
        with torch.no_grad():
            if hasattr(self.algo, "log_alpha"):
                self.algo.alpha = self.algo.log_alpha.exp()
            if hasattr(self.algo, "raw_lag"):
                self.algo.lagrange = torch.nn.functional.softplus(self.algo.raw_lag)

        for name, optimizer_state in state.get("optimizers", {}).items():
            if hasattr(self.algo, name):
                optimizer = getattr(self.algo, name)
                optimizer.load_state_dict(optimizer_state)
                self._optimizer_to_device(optimizer)

        for name, scheduler_state in state.get("schedulers", {}).items():
            if hasattr(self.algo, name):
                getattr(self.algo, name).load_state_dict(scheduler_state)

        if "buffer" in state:
            self.algo.buffer = state["buffer"]
            self._move_buffer_to_device()

        self.algo.learning_steps_sac = state.get("learning_steps_sac", self.algo.learning_steps_sac)
        self.algo.learning_steps_latent = state.get("learning_steps_latent", self.algo.learning_steps_latent)
        self.algo.random_action = state.get("random_action", self.algo.random_action)
        self.algo.epoch_costreturns = state.get("epoch_costreturns", self.algo.epoch_costreturns)
        self.algo.epoch_rewardreturns = state.get("epoch_rewardreturns", self.algo.epoch_rewardreturns)
        self.algo.episode_costreturn = state.get("episode_costreturn", self.algo.episode_costreturn)
        self.algo.episode_rewardreturn = state.get("episode_rewardreturn", self.algo.episode_rewardreturn)
        if state.get("lastcost") is not None:
            self.algo.lastcost = state["lastcost"]
        if hasattr(self.algo, "z1"):
            self.algo.z1 = None
        if hasattr(self.algo, "z2"):
            self.algo.z2 = None

    def _restore_random_state(self, payload):
        if "np_random_state" in payload:
            np.random.set_state(payload["np_random_state"])
        if "torch_random_state" in payload:
            torch.set_rng_state(payload["torch_random_state"].cpu())
        cuda_states = payload.get("torch_cuda_random_state_all")
        if torch.cuda.is_available() and cuda_states:
            torch.cuda.set_rng_state_all([state.cpu() for state in cuda_states])

    def _load_checkpoint_if_available(self):
        if not self.resume_training or not os.path.exists(self.checkpoint_path):
            return None
        payload = self._torch_load(self.checkpoint_path)
        self._restore_algo_state(payload["algo"])
        self._restore_random_state(payload)
        self.log = payload.get("log", self.log)
        print(
            "Resume checkpoint: "
            f"phase={payload.get('phase')} "
            f"collection={payload.get('collection_step', 0)} "
            f"latent={payload.get('latent_pretrain_step', 0)} "
            f"train={payload.get('train_step', 0)}"
        )
        return payload

    def _phase_progress_value(self, phase, collection_step, latent_pretrain_step, train_step):
        if "latent" in phase:
            return latent_pretrain_step
        if "formal" in phase or "rl" in phase:
            return train_step * self.action_repeat
        return collection_step

    def _phase_folder(self, phase):
        for suffix in ("_complete", "_exception"):
            phase = phase.replace(suffix, "")
        return phase

    def _checkpoint_every(self, total_steps):
        if self.checkpoint_interval and self.checkpoint_interval > 0:
            return self.checkpoint_interval
        total_steps = max(1, int(total_steps))
        return max(1, min(5000, total_steps // 20 or 1))

    def _checkpoint_due(self, progress, total_steps):
        return progress >= total_steps or progress % self._checkpoint_every(total_steps) == 0

    def _write_progress(self, phase, collection_step, latent_pretrain_step, train_step, episode_t):
        progress = {
            "phase": phase,
            "collection_step": int(collection_step),
            "initial_collection_steps": int(self.initial_collection_steps),
            "latent_pretrain_step": int(latent_pretrain_step),
            "initial_learning_steps": int(self.initial_learning_steps),
            "train_step": int(train_step),
            "train_env_step": int(train_step * self.action_repeat),
            "num_steps": int(self.num_steps),
            "episode_t": int(episode_t),
            "action_repeat": int(self.action_repeat),
            "latest_checkpoint": self.checkpoint_path,
            "latest_model_dir": self.model_dir,
            "result_log": self.csv_path,
        }
        self._atomic_json_save(progress, self.progress_path)
        return progress

    def _prune_model_snapshots(self, phase):
        phase_dir = os.path.join(self.model_root_dir, self._phase_folder(phase))
        if not os.path.isdir(phase_dir):
            return
        dirs = [
            os.path.join(phase_dir, name)
            for name in os.listdir(phase_dir)
            if os.path.isdir(os.path.join(phase_dir, name))
        ]
        dirs.sort(key=os.path.getmtime)
        for path in dirs[:-self.checkpoint_keep]:
            shutil.rmtree(path, ignore_errors=True)

    def _save_checkpoint(self, phase, collection_step, latent_pretrain_step, train_step, episode_t):
        progress = self._write_progress(phase, collection_step, latent_pretrain_step, train_step, episode_t)
        payload = {
            "version": 1,
            "phase": phase,
            "collection_step": int(collection_step),
            "latent_pretrain_step": int(latent_pretrain_step),
            "train_step": int(train_step),
            "episode_t": int(episode_t),
            "log": self.log,
            "progress": progress,
            "algo": self._algo_checkpoint_state(),
            "np_random_state": np.random.get_state(),
            "torch_random_state": torch.get_rng_state(),
            "torch_cuda_random_state_all": torch.cuda.get_rng_state_all()
            if torch.cuda.is_available()
            else None,
        }
        self._atomic_torch_save(payload, self.checkpoint_path)
        self.algo.save_model(self.model_dir)

        progress_value = self._phase_progress_value(
            phase, collection_step, latent_pretrain_step, train_step
        )
        snapshot_dir = os.path.join(
            self.model_root_dir,
            self._phase_folder(phase),
            f"step_{int(progress_value):08d}",
        )
        self.algo.save_model(snapshot_dir)
        self._prune_model_snapshots(phase)

    def _reset_training_episode(self):
        state, info = self.env.reset()
        self.ob.reset_episode(state)
        if hasattr(self.algo.buffer, "buff"):
            self.algo.buffer.buff.reset()
        self.algo.buffer.reset_episode(state)
        if hasattr(self.algo, "z1"):
            self.algo.z1 = None
        if hasattr(self.algo, "z2"):
            self.algo.z2 = None
        if hasattr(self.algo, "_reset_random_action"):
            self.algo._reset_random_action()
        return 0

    def train(self):
        self.start_time = time()
        checkpoint = self._load_checkpoint_if_available()
        final_train_step = self.num_steps // self.action_repeat
        if checkpoint is None:
            collection_step = 0
            latent_pretrain_step = 0
            train_step = self.initial_collection_steps
        else:
            collection_step = min(
                int(checkpoint.get("collection_step", 0)),
                self.initial_collection_steps,
            )
            latent_pretrain_step = min(
                int(checkpoint.get("latent_pretrain_step", 0)),
                self.initial_learning_steps,
            )
            train_step = min(
                max(int(checkpoint.get("train_step", self.initial_collection_steps)), self.initial_collection_steps),
                final_train_step,
            )
        t = self._reset_training_episode()
        phase = "environment_collection"
        collection_policy = "policy" if self.collect_with_policy else "route-guided policy"
        if not self.collect_with_policy and not getattr(self.env, "route_guided_collection", False):
            collection_policy = "random policy"

        try:
            if collection_step < self.initial_collection_steps:
                print(f"# Collect trajectories using {collection_policy}.")
                bar = tqdm(
                    range(collection_step + 1, self.initial_collection_steps + 1),
                    desc=f"Collect trajectories using {collection_policy}.",
                    initial=collection_step,
                    total=self.initial_collection_steps,
                )
                for step in bar:
                    phase = "environment_collection"
                    collection_step = step
                    t = self.algo.step(
                        self.env,
                        self.ob,
                        t,
                        (not self.collect_with_policy) and step <= self.initial_collection_steps,
                        self.writer,
                    )
                    if self._checkpoint_due(collection_step, self.initial_collection_steps):
                        self._save_checkpoint(phase, collection_step, latent_pretrain_step, train_step, t)
                self._save_checkpoint(
                    "environment_collection_complete",
                    collection_step,
                    latent_pretrain_step,
                    train_step,
                    t,
                )

            if latent_pretrain_step < self.initial_learning_steps:
                print("# Updating latent variable model.")
                bar = tqdm(
                    range(latent_pretrain_step + 1, self.initial_learning_steps + 1),
                    desc="Updating latent variable model.",
                    initial=latent_pretrain_step,
                    total=self.initial_learning_steps,
                )
                for step in bar:
                    phase = "latent_pretraining"
                    latent_pretrain_step = step
                    self.algo.update_latent(self.writer)
                    if self._checkpoint_due(latent_pretrain_step, self.initial_learning_steps):
                        self._save_checkpoint(phase, collection_step, latent_pretrain_step, train_step, t)
                self._save_checkpoint(
                    "latent_pretraining_complete",
                    collection_step,
                    latent_pretrain_step,
                    train_step,
                    t,
                )

            if train_step < final_train_step:
                print("# Updating latent, actor, critic, safe critic, model.")
                train_total = max(1, final_train_step * self.action_repeat)
                for step in range(train_step + 1, final_train_step + 1):
                    phase = "formal_rl_training"
                    train_step = step
                    t = self.algo.step(self.env, self.ob, t, False, self.writer)
                    self.algo.update_lag(t, self.writer)

                    self.algo.update_latent(self.writer)
                    self.algo.update_sac(self.writer)

                    step_env = step * self.action_repeat
                    if step_env % self.eval_interval == 0:
                        self.evaluate(step_env)
                        self.algo.save_model(self.model_dir)

                    if step_env % 1000 == 0:
                        for sched in self.algo.scheds:
                            sched.step()

                    if step_env % self.algo.record_interval == 0:
                        self.writer.add_scalar("cost/train", np.mean(self.algo.epoch_costreturns), global_step=step_env)
                        self.writer.add_scalar(
                            "return/train",
                            np.mean(self.algo.epoch_rewardreturns),
                            global_step=step_env,
                        )
                        self.algo.epoch_costreturns = [0]
                        self.algo.epoch_rewardreturns = [0]

                    if self._checkpoint_due(step_env, train_total):
                        self._save_checkpoint(phase, collection_step, latent_pretrain_step, train_step, t)
                self._save_checkpoint(
                    "formal_rl_training_complete",
                    collection_step,
                    latent_pretrain_step,
                    train_step,
                    t,
                )
        except BaseException:
            try:
                self._save_checkpoint(
                    f"{phase}_exception",
                    collection_step,
                    latent_pretrain_step,
                    train_step,
                    t,
                )
            except BaseException as save_exc:
                print(f"Failed to save emergency checkpoint: {save_exc}")
            raise
        finally:
            self.writer.flush()
            sleep(1)
    
    def debug_save_obs(self, state, name, step=0):
        self.writer.add_image(f"observation_{name}", state.astype(np.uint8), global_step=step)

    def evaluate(self, step_env):
        reward_returns = []
        cost_returns = []
        steps_until_dump_obs = 20
        def coord_to_im_(coord):
            coord = (coord+1.5)*100
            return coord.astype(int)
        
        obs_list = []
        recons_list = []
        video_spf = 4//self.action_repeat
        video_fps = 25/video_spf

        for i in range(self.num_eval_episodes):
            self.algo.z1 = None
            self.algo.z2 = None

            state, info  = self.env_test.reset()
            self.ob_test.reset_episode(state)

            episode_return = 0.0
            cost_return = 0.0
            eval_step = 0
            while True:
    
                action = self.algo.exploit(self.ob_test)
                
                if i == 0 and eval_step % video_spf == 0:

                    im_camera = self.ob_test.state["camera"][0][-1]
                    im_lidar  = self.ob_test.state["lidar"][0][-1]
                    im_birdeye = self.ob_test.state["birdeye"][0][-1]
                    im = np.concatenate([im_camera, im_lidar, im_birdeye],axis=2).astype("uint8")
                    obs_list.append(im)

                    rec_camera, rec_lidar, rec_birdeye = sample_reproduction_sensors(
                        self.algo.latent, 
                        self.algo.device,
                        self.ob_test.state, 
                        np.array([self.ob_test._action]))
                    rec_camera = rec_camera[0][-1]
                    rec_lidar = rec_lidar[0][-1]
                    rec_birdeye = rec_birdeye[0][-1]
                    reconstruction = np.concatenate([rec_camera, rec_lidar, rec_birdeye],axis=2)
                    reconstruction *= 255
                    reconstruction = reconstruction.astype("uint8")
                    
                    recons_list.append(reconstruction)
                   
                if steps_until_dump_obs == 0:
                    im_camera = self.ob_test.state["camera"][0][-1]
                    im_lidar  = self.ob_test.state["lidar"][0][-1]
                    im_birdeye = self.ob_test.state["birdeye"][0][-1]
                    im = np.concatenate([im_camera, im_lidar, im_birdeye],axis=2).astype("uint8")
                    
                    rec_camera, rec_lidar, rec_birdeye = sample_reproduction_sensors(
                        self.algo.latent, 
                        self.algo.device,
                        self.ob_test.state, 
                        np.array([self.ob_test._action]))
                    rec_camera = rec_camera[0][-1]
                    rec_lidar = rec_lidar[0][-1]
                    rec_birdeye = rec_birdeye[0][-1]
                    reconstruction = np.concatenate([rec_camera, rec_lidar, rec_birdeye],axis=2)
                    reconstruction *= 255
                    reconstruction = reconstruction.astype("uint8")

                    eval_img = np.concatenate([im, reconstruction],axis=1)
                    self.debug_save_obs(eval_img, "original_vs_reconstruction", step_env)
                steps_until_dump_obs -= 1

                state, reward, done, trunc, info = self.env_test.step(action)
                cost = info["cost"]
                
                self.ob_test.append(state, action)
                episode_return += reward
                cost_return += cost
                eval_step += 1                
                
                row_segment = np.ones((3, 64, 2)) * 255
                
                img = np.concatenate([
                    state['camera'],
                    row_segment,
                    state['lidar'],
                    row_segment,
                    state['birdeye']],axis=2) / 255.0
                rec_camera, rec_lidar, rec_birdeye = sample_reproduction_sensors(
                        self.algo.latent, 
                        self.algo.device,
                        self.ob_test.state, 
                        np.array([self.ob_test._action]))
                rec_camera = rec_camera[0][-1]
                rec_lidar = rec_lidar[0][-1]
                rec_birdeye = rec_birdeye[0][-1]
                rec = np.concatenate([
                    rec_camera,
                    row_segment,
                    rec_lidar,
                    row_segment, 
                    rec_birdeye],axis=2)

                img_size = 128
                col_segment = np.ones((3, 2, 64*3+2*2)) * 255
                img_concat = np.concatenate([img, col_segment, rec], axis=1)

                if self.show_opencv_display:
                    img_concat = img_concat.transpose((1,2,0))[:,:,::-1]
                    cv2.imshow('Playback',cv2.resize(img_concat,(img_size*3+4, img_size*2+2)))
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
                if done or trunc or eval_step > self.env._max_episode_steps:
                    break

            if i==0:
                self.writer.add_video(f"video/eval", [np.concatenate([obs_list,recons_list], axis=2)], global_step=step_env, fps=video_fps)
            reward_returns.append(episode_return)
            cost_returns.append(cost_return)

        if self.show_opencv_display:
            cv2.destroyAllWindows()

        self.algo.z1 = None
        self.algo.z2 = None

        # Log to CSV.
        self.log["step"].append(step_env)
        mean_reward_return = np.mean(reward_returns)
        mean_cost_return = np.mean(cost_returns)
        median_reward_return = np.median(reward_returns)
        median_cost_return = np.median(cost_return)
        self.log["return"].append(mean_reward_return)
        self.log["cost"].append(mean_cost_return)
        pd.DataFrame(self.log).to_csv(self.csv_path, index=False)

        # Log to TensorBoard.
        self.writer.add_scalar("return/test", mean_reward_return, step_env)
        self.writer.add_scalar("return/test_median", median_reward_return, step_env)
        self.writer.add_histogram("return/test_hist", np.array(reward_returns), step_env)
        self.writer.add_scalar("cost/test", mean_cost_return, step_env)
        self.writer.add_scalar("cost/test_median", median_cost_return, step_env)
        self.writer.add_histogram("cost/test_hist", np.array(cost_returns), step_env)
        
        print(f"Steps: {step_env:<6}   " f"Return: {mean_reward_return:<5.1f} " f"CostRet: {mean_cost_return:<5.1f}   " f"Time: {self.time}")

    def play(self, num_play_episodes=1):

        for i in range(num_play_episodes):

            self.algo.z1 = None
            self.algo.z2 = None

            state, info  = self.env_test.reset()
            self.ob_test.reset_episode(state)

            while True:
                
                action = self.algo.exploit(self.ob_test) #exploit
                state, reward, done, trunc, info = self.env_test.step(action)
                self.ob_test.append(state, action)

                row_segment = np.ones((3, 64, 2)) * 255
                img = np.concatenate([
                    state['camera'],
                    row_segment,
                    state['lidar'],
                    row_segment,
                    state['birdeye']],axis=2) / 255.0
                rec_camera, rec_lidar, rec_birdeye = sample_reproduction_sensors(
                        self.algo.latent, 
                        self.algo.device,
                        self.ob_test.state, 
                        np.array([self.ob_test._action]))
                rec_camera = rec_camera[0][-1]
                rec_lidar = rec_lidar[0][-1]
                rec_birdeye = rec_birdeye[0][-1]
                rec = np.concatenate([
                    rec_camera,
                    row_segment,
                    rec_lidar,
                    row_segment, 
                    rec_birdeye],axis=2)

                img_size = 128
                col_segment = np.ones((3, 2, 64*3+2*2)) * 255
                img_concat = np.concatenate([img, col_segment, rec ], axis=1)

                if self.show_opencv_display:
                    img_concat = img_concat.transpose((1,2,0))[:,:,::-1]
                    cv2.imshow('Playback',cv2.resize(img_concat,(img_size*3+4, img_size*2+2)))
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
                if done or trunc:
                    break

        if self.show_opencv_display:
            cv2.destroyAllWindows()

    @property
    def time(self):
        return str(timedelta(seconds=int(time() - self.start_time)))
