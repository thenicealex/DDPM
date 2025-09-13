import torch
import argparse
import os
import glob
from tqdm.auto import tqdm
from torchvision.utils import save_image
from torch_fidelity import calculate_metrics

from src.unet import UNet
from src.ddpm import DDPM
from src.score_sde import ScoreSDE
from src.flow_matching import FlowMatching
from src.utils import load_config, merge_cli_over_config, build_unet_from_config


def denormalize(images):
    """将图像的像素值范围从 [-1, 1] 反归一化到 [0, 1]。"""
    return (images + 1) * 0.5


def build_unet(default=True, cfg=None):
    if cfg is not None:
        return build_unet_from_config(cfg)
    if default:
        return UNet(
            T=1000,
            ch=128,
            ch_mult=[1, 2, 3, 4],
            attn=[2],
            num_res_blocks=2,
            dropout=0.15,
        )
    raise ValueError("Need either cfg or default=True")


def evaluate(args):
    """
    主评估函数。
    它会遍历一个目录下的所有模型检查点，为每个检查点生成大量图像，
    并计算它们与真实 CIFAR-10 测试集之间的 FID 分数。
    """
    # 设置设备
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # 1. 查找所有符合条件的模型检查点
    checkpoint_pattern = os.path.join(args.checkpoints_dir, f"{args.model_type}_*.pth")
    checkpoint_paths = sorted(glob.glob(checkpoint_pattern))

    if not checkpoint_paths:
        print(f"Error: No checkpoints found matching pattern: {checkpoint_pattern}")
        return

    best_fid = float("inf")
    best_checkpoint = None
    results = {}

    # 创建一个用于存放所有生成图像的总目录
    base_output_dir = os.path.join(
        args.output_dir, f"eval_{args.model_type}_{args.run_name}"
    )
    os.makedirs(base_output_dir, exist_ok=True)

    # 2. 遍历每一个检查点进行评估
    for ckpt_path in checkpoint_paths:
        print(f"\n===== Evaluating checkpoint: {os.path.basename(ckpt_path)} =====")

        # 为当前检查点创建一个独立的图像存放目录
        gen_images_dir = os.path.join(
            base_output_dir, os.path.basename(ckpt_path).replace(".pth", "")
        )
        os.makedirs(gen_images_dir, exist_ok=True)

        # --- 图像生成 ---
        num_existing_images = len(os.listdir(gen_images_dir))
        if num_existing_images >= args.num_images:
            print(f"Found {num_existing_images} existing images. Skipping generation.")
        else:
            print(f"Generating {args.num_images - num_existing_images} images...")

            # 加载模型权重
            cfg = None
            if args.config:
                raw_cfg = load_config(args.config)
                raw_cfg = merge_cli_over_config(raw_cfg, args)
                cfg = raw_cfg
            model = build_unet(cfg=cfg).to(device)
            model.load_state_dict(torch.load(ckpt_path, map_location=device))
            model.eval()

            # 初始化扩散过程处理器
            if args.model_type == "ddpm":
                diff_process = DDPM(timesteps=args.timesteps)
            elif args.model_type == "score_sde":
                diff_process = ScoreSDE(time_steps=args.timesteps)
            else:  # fm
                diff_process = FlowMatching(time_steps=args.timesteps)

            num_generated = num_existing_images
            with torch.no_grad():
                pbar = tqdm(
                    initial=num_generated,
                    total=args.num_images,
                    desc="Generating images",
                )
                while num_generated < args.num_images:
                    current_batch_size = min(
                        args.batch_size, args.num_images - num_generated
                    )
                    shape = (current_batch_size, 3, 32, 32)

                    if args.model_type == "ddpm":
                        images_np = diff_process.p_sample_loop(model, shape)
                        images = torch.from_numpy(images_np).to(device)
                    elif args.model_type == "score_sde":
                        images = diff_process.pc_sampler(model, shape)
                    else:  # fm
                        images = diff_process.sample(
                            model, shape, num_steps=args.timesteps
                        )

                    images = denormalize(images)

                    for i in range(images.shape[0]):
                        save_image(
                            images[i],
                            os.path.join(gen_images_dir, f"{num_generated + i}.png"),
                        )

                    num_generated += current_batch_size
                    pbar.update(current_batch_size)
                pbar.close()

        # --- FID 计算 ---
        print("Calculating FID score...")
        # `torch-fidelity` 库可以自动处理数据集的下载和预处理
        metrics_dict = calculate_metrics(
            input1=gen_images_dir,
            input2="cifar10-test",  # `torch-fidelity` 能够识别这个关键字
            cuda=torch.cuda.is_available(),
            isc=False,  # 我们只关心 FID
            fid=True,
            kid=False,
            verbose=False,
            input2_download=True,
        )
        fid_score = metrics_dict["frechet_inception_distance"]
        print(f"FID Score: {fid_score:.4f}")
        results[ckpt_path] = fid_score

        if fid_score < best_fid:
            best_fid = fid_score
            best_checkpoint = ckpt_path

    # 3. 打印最终的评估总结
    print("\n\n========== EVALUATION SUMMARY ==========")
    # 按 FID 分数从低到高排序
    for ckpt, fid in sorted(results.items(), key=lambda item: item[1]):
        print(f"Checkpoint: {os.path.basename(ckpt):<45} FID: {fid:.4f}")

    print("\n--------------------------------------")
    print(f"🏆 Best Checkpoint: {os.path.basename(best_checkpoint)}")
    print(f"🏆 Best FID Score: {best_fid:.4f}")
    print("--------------------------------------")


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate trained diffusion models using FID score."
    )

    parser.add_argument(
        "--config", type=str, default=None, help="Path to YAML config file (optional)."
    )
    parser.add_argument(
        "--model_type",
        type=str,
        required=False,
        choices=["ddpm", "score_sde", "fm"],
        help="The model type to evaluate (overrides config).",
    )
    parser.add_argument(
        "--checkpoints_dir",
        type=str,
        default="./checkpoints",
        help="Directory containing model checkpoints.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./evaluation",
        help="Directory to save generated images and results.",
    )
    parser.add_argument(
        "--run_name",
        type=str,
        required=True,
        help="The specific run name used during training to identify checkpoints.",
    )
    parser.add_argument(
        "--num_images",
        type=int,
        default=10000,
        help="Number of images to generate for FID calculation.",
    )
    parser.add_argument(
        "--batch_size", type=int, default=64, help="Batch size for image generation."
    )
    parser.add_argument(
        "--timesteps",
        type=int,
        default=1000,
        help="Number of timesteps for the diffusion process.",
    )

    args = parser.parse_args()
    evaluate(args)


if __name__ == "__main__":
    main()
