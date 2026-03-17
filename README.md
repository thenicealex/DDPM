# Diffusion Models for CIFAR-10

This repository implements three popular diffusion model approaches for image generation on the CIFAR-10 dataset:

1. **DDPM** (Denoising Diffusion Probabilistic Models)
2. **Score SDE** (Stochastic Differential Equations)
3. **Flow Matching** (Continuous Normalizing Flows)

All models share a common UNet architecture and support training, sampling, and evaluation with FID score calculation.

## Features

- **Multiple Diffusion Approaches**: Implementations of DDPM, Score SDE, and Flow Matching
- **UNet Architecture**: Shared backbone for all models with configurable parameters
- **CIFAR-10 Support**: Built-in data loading and preprocessing
- **Training & Evaluation**: Complete pipeline with FID score calculation
- **Configurable**: YAML-based configuration system
- **Visualization**: Image logging during training

## Installation

1. Clone the repository:

```bash
git clone https://github.com/thenicealex/DDPM.git
cd ddpm
```

2. Install required dependencies:

```bash
pip install torch torchvision tqdm swanlab torch-fidelity
```

## Usage

### Training

Train a model using the command line:

```bash
# Train a DDPM model
python train.py --model_type ddpm --config configs/ddpm.yaml

# Train a Score SDE model
python train.py --model_type score_sde --config configs/score.yaml

# Train a Flow Matching model
python train.py --model_type fm --config configs/fm.yaml
```

Or use the demo script:

```bash
bash train_demo.sh
```

### Sampling

Generate images from a trained model:

```bash
# Generate images using a trained DDPM model
python sample.py --model_type ddpm --checkpoint_path checkpoints/ddpm_model.pth --num_images 16

# Generate images using a trained Score SDE model
python sample.py --model_type score_sde --checkpoint_path checkpoints/score_model.pth --num_images 16

# Generate images using a trained Flow Matching model
python sample.py --model_type fm --checkpoint_path checkpoints/fm_model.pth --num_images 16
```

### Evaluation

Evaluate trained models using FID score:

```bash
# Evaluate a DDPM model
python evaluate.py --model_type ddpm --run_name ddpm-run --checkpoints_dir checkpoints

# Evaluate a Score SDE model
python evaluate.py --model_type score_sde --run_name score-run --checkpoints_dir checkpoints

# Evaluate a Flow Matching model
python evaluate.py --model_type fm --run_name fm-run --checkpoints_dir checkpoints
```

## Configuration

Each model type has a corresponding YAML configuration file in the `configs/` directory:
- `ddpm.yaml`: Configuration for DDPM model
- `score.yaml`: Configuration for Score SDE model
- `fm.yaml`: Configuration for Flow Matching model

## Results

During training, the models will:

- Save checkpoints to the `checkpoints/` directory
- Log training progress and generated samples to `swanlog/`
- Generate sample images at regular intervals

After evaluation, FID scores will be calculated and the best performing checkpoint will be identified.

## Model Details

### DDPM (Denoising Diffusion Probabilistic Models)

- Implements the standard DDPM forward and reverse processes
- Uses discrete timesteps for both training and sampling
- Model predicts noise at each timestep

### Score SDE (Stochastic Differential Equations)

- Implements Variance Exploding (VE) SDE
- Uses continuous time formulation
- Model predicts scaled scores (score * sigma(t))

### Flow Matching

- Implements continuous normalizing flows with linear interpolants
- Deterministic ODE formulation
- Model predicts velocity field

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
