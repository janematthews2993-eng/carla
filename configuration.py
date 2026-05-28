import envparameter as envcfg


def get_default_config():
    cfg = {
        "domain_name": envcfg.USER_DOMAIN_NAME,
        "task_name": envcfg.USER_TASK_NAME,
        "action_repeat": envcfg.USER_ACTION_REPEAT,
        "image_size": envcfg.USER_IMAGE_SIZE,
        "image_noise": envcfg.USER_IMAGE_NOISE,
        "seed": 0,
        "num_sequences": 10,
        "gamma_c": 0.995,
        "buffer_size": 2 * 10**5,
        "feature_dim": 256,
        "z1_dim": 32,
        "z2_dim": 256,
        "hidden_units": (256, 256),
        "batch_size_latent": 32,
        "batch_size_sac": 256,
        "lr_sac": 1e-4,
        "lr_latent": 1e-4,
        "start_alpha": 2e-3,
        "start_lagrange": 0.2,
        "lr_lagrange": 1e-3,
        "budget": 75,
        "num_steps": 300000,
        "initial_learning_steps": 10000,
        "initial_collection_steps": 5000,
        "collect_with_policy": False,
        "eval_interval": 25 * 10**3,
        "record_interval": 10**3,
        "num_eval_episodes": 10,
        "grad_clip_norm": 40.0,
        "tau": 5e-3,
        "train_steps_per_iter": 100,
        "env_steps_per_train_step": 100,
    }

    return cfg
