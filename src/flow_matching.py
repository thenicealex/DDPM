import torch
import torch.nn.functional as F
from tqdm import tqdm

"""
Simple Flow Matching implementation (continuous-time rectified flow style) for images.
Reference: "Flow Matching for Generative Modeling" (Lipman et al. 2023) and Rectified Flow variants.
We implement an unconditional data-to-noise linear interpolant and train the network to predict the velocity field v_t(x_t, t).

Interpolant:
  x_t = (1 - t) * x_0 + t * x_1, where x_1 ~ N(0, I)
Velocity target:
  v_t = d x_t / d t = x_1 - x_0 (independent of t)
Training objective (MSE): E_t,x0,x1 || v_theta(x_t, t) - (x_1 - x_0) ||^2
We optionally weight by sigma(t)^2 if using other interpolants; here we keep uniform.

Sampling:
  We integrate ODE dx/dt = v_theta(x_t, t) from t=1 -> 0 (reverse) using simple Euler steps.
  Start from x_1 ~ N(0, I).
"""


class FlowMatching:
    def __init__(self, time_steps=1000):
        self.time_steps = time_steps
        self.ts = torch.linspace(0.0, 1.0, time_steps)

    def sample_t(self, batch_size, device):
        return torch.rand(batch_size, device=device)

    def training_loss(self, model, x0):
        device = x0.device
        b = x0.shape[0]
        # noise endpoint
        x1 = torch.randn_like(x0)
        t = self.sample_t(b, device)
        # interpolant
        x_t = (1 - t)[:, None, None, None] * x0 + t[:, None, None, None] * x1
        target_v = x1 - x0
        pred_v = model(x_t, t)
        loss = F.mse_loss(pred_v, target_v)
        return loss

    @torch.no_grad()
    def sample(self, model, shape, num_steps=100):
        device = next(model.parameters()).device
        x = torch.randn(shape, device=device)  # start from noise (t=1)
        # integrate backwards from t=1 to 0
        ts = torch.linspace(1.0, 0.0, num_steps, device=device)
        dt = -1.0 / (num_steps - 1)
        for t in tqdm(ts, desc="Flow ODE Sampling"):
            vec_t = torch.full((shape[0],), t, device=device)
            v = model(x, vec_t)
            x = x + v * dt  # Euler step
        return x
