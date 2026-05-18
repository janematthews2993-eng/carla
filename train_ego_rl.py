import sys

from train_safe_common import cli


# 用户可在这里直接指定第一阶段训练好的环境模型目录。
# None 表示使用命令行 --env-model-dir；如果命令行也未传入，则使用项目默认 envmodel。
USER_INPUT_ENV_MODEL_DIR = None


if __name__ == "__main__":
    # 中文说明：正式ego强化学习只从 --env-model-dir 指定目录加载环境模型。
    # 该目录必须包含第一阶段生成的 latent.pth、replay_buffer.pt 和 metadata.json。
    argv = sys.argv[1:]
    if USER_INPUT_ENV_MODEL_DIR:
        argv = ["--env-model-dir", USER_INPUT_ENV_MODEL_DIR, *argv]
    cli(argv=argv, training_phase="formal_rl")
