# AGENTS.md

- 输出必须简短精炼，直接指出问题的最核心的本质。
- 禁止依赖 `/goal` 或 VS Code 面板“设为目标”按钮；用户直接提出的任务即视为当前目标，必须直接执行。
- 若 Codex 面板出现“无法设置目标”，视为前一任务中断后的 UI 状态残留，不属于项目代码错误；继续按最新用户消息处理。
- 本项目必须保持永久 git 仓库。
- 每次 Codex 修改代码或配置后，必须提交到 git，确保可以正确回溯。
- 训练环境固定为 `/home/li/桌面/safe_e2e_env`。
- CARLA 固定为 `/home/li/桌面/CARLA_0.9.16`，版本固定为 `0.9.16`。
- 本项目所有训练、评估、播放和 CARLA 运行必须固定使用 GPU 0；禁止 CPU 回退。
- `train_ego_rl.py` 与 `train_env_model.py` 禁止直接配置奖励函数、环境参数、RL/SLAC 参数；所有相关参数只能从外部唯一契约 `envparameter.py` 修改并共同读取。
- 修改正式 RL、envmodel、奖励函数、环境、SLAC/actor/critic/latent 更新频率等训练契约时，必须同时检查并修改 `train_ego_rl.py` 与 `train_env_model.py` 的读取/校验逻辑，禁止单独只改一个入口。
- 正式 RL 启动前必须校验当前 `train_ego_rl.py` 使用的环境、奖励函数、RL/SLAC 契约与 `train_env_model.py` 产出的 envmodel 契约一致；不一致必须停止训练并抛错。
