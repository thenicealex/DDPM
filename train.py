# train.py

import torch
import argparse
from torch.optim import Adam
from tqdm.auto import tqdm
import os
import swanlab
from src.utils import (
    load_config,
    merge_cli_over_config,
    build_unet_from_config,
    extract_train_args,
)

from src.unet import UNet
from src.ddpm import DDPM
from src.score_sde import ScoreSDE
from src.flow_matching import FlowMatching
from src.datasets import get_cifar10_dataloader


def denormalize(images):
    """
    Denormalize the pixel values of the image from [-1, 1] back to [0, 1]
    """
    return (images + 1) * 0.5


@torch.no_grad()
def log_images(model, diff_process, epoch, device, args):
    print(f"\nLogging images for epoch {epoch}...")
    model.eval()

    shape = (args.num_log_images, 3, 32, 32)

    if args.model_type == "ddpm":
        generated_images_np = diff_process.p_sample_loop(model, shape)
        generated_images = torch.from_numpy(generated_images_np).to(device)
    elif args.model_type == "score_sde":
        generated_images = diff_process.pc_sampler(model, shape)
    else:  # flow matching
        generated_images = diff_process.sample(model, shape, num_steps=args.timesteps)

    generated_images = denormalize(generated_images)
    swanlab.log(
        {"Generated Samples": swanlab.Image(generated_images, caption=f"Epoch {epoch}")}
    )

    model.train()
    print("Image logging complete.")


def train(args):
    # Load & merge config before initializing experiment
    if args.config:
        cfg = load_config(args.config)
        cfg = merge_cli_over_config(cfg, args)
        merged = extract_train_args(cfg)
        for k, v in merged.items():
            setattr(args, k, v)
        # Build model from config
        model = build_unet_from_config(cfg)
    else:
        model = UNet(
            T=1000,
            ch=128,
            ch_mult=[1, 2, 3, 4],
            attn=[2],
            num_res_blocks=2,
            dropout=0.15,
        )

    device = "cuda:4" if torch.cuda.is_available() else "cpu"
    model = model.to(device)

    swanlab.init(
        project=args.project_name,
        experiment_name=f"{args.model_type}-{args.run_name}",
        config=vars(args),
    )

    device = "cuda:4" if torch.cuda.is_available() else "cpu"
    model = UNet(
        T=1000, ch=128, ch_mult=[1, 2, 3, 4], attn=[2], num_res_blocks=2, dropout=0.15
    ).to(device)
    optimizer = Adam(model.parameters(), lr=args.lr)
    dataloader = get_cifar10_dataloader(batch_size=args.batch_size)

    if args.model_type == "ddpm":
        diff_process = DDPM(time_steps=args.timesteps)
    elif args.model_type == "score_sde":
        diff_process = ScoreSDE(time_steps=args.timesteps)
    elif args.model_type == "fm":
        diff_process = FlowMatching(time_steps=args.timesteps)
    else:
        raise ValueError(f"Unknown model type: {args.model_type}")

    os.makedirs(args.checkpoint_dir, exist_ok=True)

    print(f"Starting {args.model_type.upper()} training on {device}...")
    global_step = 0
    for epoch in range(args.epochs):
        epoch_loss = 0.0  # Used to accumulate the loss for each epoch
        progress_bar = tqdm(dataloader, desc=f"Epoch {epoch + 1}/{args.epochs}")
        for step, (images, _) in enumerate(progress_bar):
            optimizer.zero_grad()

            images = images.to(device)

            if args.model_type == "ddpm":
                t = torch.randint(
                    0, diff_process.time_steps, (images.shape[0],), device=device
                ).long()
                loss = diff_process.training_loss(model, images, t)
            elif args.model_type == "score_sde":
                loss = diff_process.training_loss(model, images)
            else:  # flow matching
                loss = diff_process.training_loss(model, images)

            loss.backward()
            optimizer.step()

            swanlab.log({"loss": loss.item()}, step=global_step)
            epoch_loss += loss.item()
            global_step += 1

            progress_bar.set_postfix(loss=loss.item())

        avg_epoch_loss = epoch_loss / len(dataloader)
        swanlab.log({"epoch_loss": avg_epoch_loss}, step=epoch)

        # At the end of each epoch, record image samples according to frequency
        if (epoch + 1) % args.log_image_freq == 0:
            log_images(model, diff_process, epoch + 1, device, args)

        # Save the model after each epoch
        checkpoint_path = os.path.join(
            args.checkpoint_dir,
            f"{args.model_type}_{args.run_name}_epoch_{epoch + 1}.pth",
        )
        torch.save(model.state_dict(), checkpoint_path)


def main():
    parser = argparse.ArgumentParser(description="Train a diffusion model")

    parser.add_argument(
        "--model_type",
        type=str,
        required=False,
        choices=["ddpm", "score_sde", "fm"],
        help="Type of model to train (overrides config).",
    )
    parser.add_argument(
        "--epochs", type=int, default=30, help="Number of training epochs."
    )
    parser.add_argument(
        "--batch_size", type=int, default=128, help="Batch size for training."
    )
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate.")
    parser.add_argument(
        "--timesteps",
        type=int,
        default=1000,
        help="Number of timesteps for the diffusion process.",
    )
    parser.add_argument(
        "--checkpoint_dir",
        type=str,
        default="./checkpoints",
        help="Directory to save model checkpoints.",
    )
    parser.add_argument(
        "--config", type=str, default=None, help="Path to YAML config file."
    )
    # config arg defined earlier

    # SwanLab
    parser.add_argument(
        "--project_name",
        type=str,
        default="DiffusionModels-CIFAR10",
        help="SwanLab project name.",
    )
    parser.add_argument(
        "--run_name", type=str, default="run", help="A specific name for this run."
    )
    parser.add_argument(
        "--log_image_freq",
        type=int,
        default=5,
        help="Frequency (in epochs) to log generated images.",
    )
    parser.add_argument(
        "--num_log_images",
        type=int,
        default=16,
        help="Number of images to generate for logging.",
    )

    args = parser.parse_args()
    # If model_type not provided via CLI, attempt to infer from config
    if not getattr(args, "model_type", None):
        if args.config:
            cfg = load_config(args.config)
            args.model_type = cfg["model"]["type"]
        else:
            raise ValueError(
                "model_type must be specified via --model_type or in the config file."
            )
    train(args)


if __name__ == "__main__":
    main()
