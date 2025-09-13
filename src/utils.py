import yaml
from pathlib import Path
from typing import Any, Dict


def load_config(path: str | Path) -> Dict[str, Any]:
    """Load a YAML config file and return a dict.

    Args:
            path: Path to YAML file.
    Returns:
            Parsed dictionary.
    """
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg


def merge_cli_over_config(cfg: Dict[str, Any], args_namespace) -> Dict[str, Any]:
    """Merge argparse Namespace values (if not None) over config file dict.

    The hierarchy: CLI > config defaults.
    Only merges top-level keys present in CLI (model_type, epochs, etc.).
    """
    result = cfg.copy()
    args_dict = vars(args_namespace)
    for k, v in args_dict.items():
        if v is not None:
            # Map flat CLI keys into nested sections when obvious
            if k in ["epochs", "batch_size", "lr", "timesteps"]:
                result.setdefault("training", {})[k] = v
            elif k in ["project_name", "run_name", "log_image_freq", "num_log_images"]:
                result.setdefault("logging", {})[k] = v
            elif k in ["checkpoint_dir"]:
                result.setdefault("paths", {})["checkpoint_dir"] = v
            elif k in ["model_type"]:
                result.setdefault("model", {})["type"] = v
            else:
                # store at top-level if not mapped
                result[k] = v
    return result


def build_unet_from_config(cfg):
    from .unet import UNet

    mcfg = cfg["model"]
    ucfg = mcfg["unet"]
    return UNet(
        T=mcfg.get("T", 1000),
        ch=ucfg["ch"],
        ch_mult=ucfg["ch_mult"],
        attn=ucfg["attn"],
        num_res_blocks=ucfg["num_res_blocks"],
        dropout=ucfg["dropout"],
    )


def extract_train_args(cfg):
    t = cfg["training"]
    log_cfg = cfg["logging"]
    p = cfg.get("paths", {})
    return {
        "model_type": cfg["model"]["type"],
        "epochs": t["epochs"],
        "batch_size": t["batch_size"],
        "lr": t["lr"],
        "timesteps": t["timesteps"],
        "project_name": log_cfg["project_name"],
        "run_name": log_cfg["run_name"],
        "log_image_freq": log_cfg["log_image_freq"],
        "num_log_images": log_cfg["num_log_images"],
        "checkpoint_dir": p.get("checkpoint_dir", "./checkpoints"),
    }
