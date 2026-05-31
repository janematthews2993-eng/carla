import envparameter as envcfg


def get_default_config():
    shared = envcfg.make_formal_rl_runtime_config()
    cfg = {
        "domain_name": envcfg.USER_DOMAIN_NAME,
        "task_name": envcfg.USER_TASK_NAME,
        "action_repeat": envcfg.USER_ACTION_REPEAT,
        "image_size": envcfg.USER_IMAGE_SIZE,
        "image_noise": envcfg.USER_IMAGE_NOISE,
        "seed": shared["seed"],
        "num_sequences": shared["num_sequences"],
        "gamma_c": shared["gamma_c"],
        "buffer_size": shared["buffer_size"],
        "feature_dim": shared["feature_dim"],
        "z1_dim": shared["z1_dim"],
        "z2_dim": shared["z2_dim"],
        "hidden_units": shared["hidden_units"],
        "batch_size_latent": shared["batch_size_latent"],
        "batch_size_sac": shared["batch_size_sac"],
        "lr_sac": shared["lr_sac"],
        "formal_actor_lr_scale": shared["formal_actor_lr_scale"],
        "lr_latent": shared["lr_latent"],
        "start_alpha": shared["start_alpha"],
        "start_lagrange": shared["start_lagrange"],
        "lr_lagrange": shared["lr_lagrange"],
        "budget": shared["budget"],
        "cost_training_enabled": envcfg.USER_COST_TRAINING_ENABLED,
        "total_reward_ema_window": envcfg.USER_TOTAL_REWARD_EMA_WINDOW,
        "num_steps": shared["num_steps"],
        "initial_learning_steps": envcfg.USER_ENV_MODEL_INITIAL_LEARNING_STEPS,
        "initial_collection_steps": envcfg.USER_ENV_MODEL_INITIAL_COLLECTION_STEPS,
        "collect_with_policy": False,
        "eval_interval": shared["eval_interval"],
        "record_interval": shared["record_interval"],
        "num_eval_episodes": shared["num_eval_episodes"],
        "grad_clip_norm": shared["grad_clip_norm"],
        "tau": shared["tau"],
        "train_steps_per_iter": shared["train_steps_per_iter"],
        "env_steps_per_train_step": shared["env_steps_per_train_step"],
        "formal_actor_update_start_steps": shared["formal_actor_update_start_steps"],
        "formal_actor_update_interval": shared["formal_actor_update_interval"],
        "formal_policy_log_std_reset": shared["formal_policy_log_std_reset"],
        "formal_policy_mean_reset": shared["formal_policy_mean_reset"],
    }

    return cfg
