import torch
import argparse
import os
from torchvision.utils import save_image

from src.unet import UNet
from src.ddpm import DDPM
from src.score_sde import ScoreSDE
from src.flow_matching import FlowMatching
from src.utils import load_config, merge_cli_over_config, build_unet_from_config


def denormalize(images):
    """
    将图像的像素值范围从 [-1, 1] 反归一化到 [0, 1]。
    这是保存图像前的必要步骤。
    """
    return (images + 1) * 0.5


def build_unet(cfg=None):
    if cfg is not None:
        return build_unet_from_config(cfg)
    return UNet(
        T=1000, ch=128, ch_mult=[1, 2, 3, 4], attn=[2], num_res_blocks=2, dropout=0.15
    )


def sample(args):
    # 设置设备
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # 1. 初始化 U-Net 模型架构
    cfg = None
    if args.config:
        raw_cfg = load_config(args.config)
        raw_cfg = merge_cli_over_config(raw_cfg, args)
        cfg = raw_cfg
    model = build_unet(cfg=cfg).to(device)

    # 2. 从指定的路径加载训练好的模型权重
    try:
        model.load_state_dict(torch.load(args.checkpoint_path, map_location=device))
        model.eval()  # 将模型设置为评估模式，这会关闭 dropout 等层
        print(f"Successfully loaded checkpoint from {args.checkpoint_path}")
    except FileNotFoundError:
        print(f"Error: Checkpoint file not found at {args.checkpoint_path}")
        return
    except Exception as e:
        print(f"An error occurred while loading the checkpoint: {e}")
        return

    # 3. 根据模型类型，初始化相应的扩散/SDE 逻辑，并执行采样循环
    shape = (args.num_images, 3, 32, 32)  # 目标图像形状: (批量大小, 通道数, 高, 宽)

    if args.model_type == "ddpm":
        diff_process = DDPM(timesteps=args.timesteps)
        print("Starting sampling with DDPM...")
        generated_images_np = diff_process.p_sample_loop(model, shape)
        generated_images = torch.from_numpy(generated_images_np).to(device)
    elif args.model_type == "score_sde":
        diff_process = ScoreSDE(time_steps=args.timesteps)
        print("Starting sampling with Score-SDE (PC Sampler)...")
        generated_images = diff_process.pc_sampler(model, shape)
    elif args.model_type == "fm":
        diff_process = FlowMatching(time_steps=args.timesteps)
        print("Starting sampling with Flow Matching ODE...")
        generated_images = diff_process.sample(model, shape, num_steps=args.timesteps)
    else:
        raise ValueError(f"Unknown model type: {args.model_type}")

    # 4. 反归一化图像并保存
    generated_images = denormalize(generated_images)

    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)

    # 定义输出文件名
    output_filename = f"{args.model_type}_generated_images_t{args.timesteps}.png"
    output_path = os.path.join(args.output_dir, output_filename)

    # 使用 save_image 将多张图片保存为一个网格图，方便查看
    # nrow 定义了网格图中每行的图片数量
    save_image(generated_images, output_path, nrow=int(args.num_images**0.5))
    print(f"Generated images saved as a grid to: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Generate images using a trained diffusion model."
    )

    parser.add_argument(
        "--config", type=str, default=None, help="Path to YAML config file (optional)."
    )
    parser.add_argument(
        "--model_type",
        type=str,
        required=False,
        choices=["ddpm", "score_sde", "fm"],
        help="要使用的模型类型 (ddpm 或 score_sde)。",
    )

    parser.add_argument(
        "--checkpoint_path",
        type=str,
        required=True,
        help="训练好的模型权重文件路径 (.pth file)。",
    )

    parser.add_argument("--num_images", type=int, default=16, help="要生成的图像数量。")

    parser.add_argument(
        "--output_dir",
        type=str,
        default="./generated_images",
        help="保存生成图像的目录。",
    )

    parser.add_argument(
        "--timesteps",
        type=int,
        default=1000,
        help="扩散过程的时间步数 (必须与训练时使用的值一致)。",
    )

    args = parser.parse_args()
    sample(args)


if __name__ == "__main__":
    main()
