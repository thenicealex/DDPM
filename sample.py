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
    Denormalize the image's pixel values from the range [-1, 1] back to [0, 1].
    """
    return (images + 1) * 0.5


def build_unet(cfg=None):
    if cfg is not None:
        return build_unet_from_config(cfg)
    return UNet(
        T=1000, ch=128, ch_mult=[1, 2, 3, 4], attn=[2], num_res_blocks=2, dropout=0.15
    )


def sample(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    cfg = None
    if args.config:
        raw_cfg = load_config(args.config)
        raw_cfg = merge_cli_over_config(raw_cfg, args)
        cfg = raw_cfg
    model = build_unet(cfg=cfg).to(device)

    try:
        model.load_state_dict(torch.load(args.checkpoint_path, map_location=device))
        model.eval()
        print(f"Successfully loaded checkpoint from {args.checkpoint_path}")
    except FileNotFoundError:
        print(f"Error: Checkpoint file not found at {args.checkpoint_path}")
        return
    except Exception as e:
        print(f"An error occurred while loading the checkpoint: {e}")
        return

    shape = (args.num_images, 3, 32, 32)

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

    generated_images = denormalize(generated_images)

    os.makedirs(args.output_dir, exist_ok=True)

    output_filename = f"{args.model_type}_generated_images_t{args.timesteps}.png"
    output_path = os.path.join(args.output_dir, output_filename)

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
        help="Type of model to use (ddpm, score_sde, or fm).",
    )

    parser.add_argument(
        "--checkpoint_path",
        type=str,
        required=True,
        help="Path to the trained model weights file (.pth file).",
    )

    parser.add_argument("--num_images", type=int, default=16, help="Number of images to generate.")

    parser.add_argument(
        "--output_dir",
        type=str,
        default="./generated_images",
        help="Directory to save generated images.",
    )

    parser.add_argument(
        "--timesteps",
        type=int,
        default=1000,
        help="Number of timesteps for the diffusion process (must match the value used during training).",
    )

    args = parser.parse_args()
    sample(args)


if __name__ == "__main__":
    main()
