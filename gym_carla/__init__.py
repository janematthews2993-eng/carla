from gym_compat import register

register(
    id='carla-bev',
    entry_point='gym_carla.envs:CarlaEnv',
)
