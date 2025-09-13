import torch
import torch.nn.functional as F
from tqdm import tqdm
import numpy as np


def extract(v, t, x_shape):
    """
    Extract some coefficients at specified timesteps, then reshape to
    [batch_size, 1, 1, 1, 1, ...] for broadcasting purposes.
    """
    device = t.device
    out = torch.gather(v, index=t, dim=0).float().to(device)
    return out.view([t.shape[0]] + [1] * (len(x_shape) - 1))


class ScoreSDE:
    """
    VE-SDE
    """

    def __init__(self, time_steps=1000, sigma_min=0.01, sigma_max=50, min_t=1e-2):
        self.time_steps = time_steps
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max
        self.min_t = min_t

        # Discretized time steps for the sampler
        self.ts = torch.linspace(min_t, 1.0, time_steps)
        # Discretized noise scales, corresponding to each timestep
        self.sigmas = self.sigma(self.ts)

    def sigma(self, t):
        """
        Noise scale function sigma(t).
        For VE-SDE, we use an exponential form.
        """
        return self.sigma_min * (self.sigma_max / self.sigma_min) ** t

    def marginal_prob(self, x_0, t):
        """
        Compute the mean and standard deviation of the marginal probability distribution p(x_t|x_0) at time t.
        For VE-SDE, p(x_t|x_0) = N(x_t; x_0, sigma(t)^2 * I)。
        """
        log_mean_coeff = torch.tensor(0.0)
        mean = x_0 * torch.exp(log_mean_coeff)
        std = self.sigma(t)
        return mean, std

    def training_loss(self, model, x_start, eps=1e-5):
        # 1. Random sampling time t
        random_t = torch.rand(x_start.shape[0], device=x_start.device) * (1 - eps) + eps

        # 2. Calculate the mean and standard deviation at this time point, and add noise
        mean, std = self.marginal_prob(x_start, random_t)
        noise = torch.randn_like(x_start)
        x_noisy = mean + std[:, None, None, None] * noise

        # 3. Input the noisy image and timestep into the model to predict scores
        # The model's output is interpreted as score * std, making the target -noise for stable training
        predicted_score_times_std = model(x_noisy, random_t)

        # 4. Calculate weighted loss
        # The goal is -noise
        target = -noise
        loss = F.mse_loss(predicted_score_times_std, target)
        return loss

    @torch.no_grad()
    def pc_sampler(self, model, shape, num_corrector_steps=1, snr=0.16):
        """
        Predictor-Corrector Sampler
        Algorithm 2 in `Score-Based Generative Modeling through Stochastic Differential Equations`
        """
        device = next(model.parameters()).device

        # Starting from a pure noise image x_T, its distribution is N(0, sigma_max^2 * I)
        x_t = torch.randn(shape, device=device) * self.sigma_max

        # time step size
        dt = -1.0 / self.time_steps

        # from N-1 down to 0
        for i in tqdm(
            reversed(range(self.time_steps)), desc="PC Sampling", total=self.time_steps
        ):
            t = self.ts[i]
            vec_t = torch.ones(shape[0], device=device) * t

            # --- Corrector ---
            # Using Langevin MCMC to correct samples at the current time step t
            for _ in range(num_corrector_steps):
                score = model(x_t, vec_t) / self.sigma(vec_t)[:, None, None, None]
                grad_norm = torch.norm(score.reshape(score.shape[0], -1), dim=-1).mean()
                noise_norm = np.sqrt(np.prod(x_t.shape[1:]))
                langevin_step_size = 2 * (snr * noise_norm / grad_norm) ** 2

                x_t = (
                    x_t
                    + langevin_step_size * score
                    + torch.sqrt(2 * langevin_step_size) * torch.randn_like(x_t)
                )

            # --- Predictor ---
            # Estimating x_{t-dt} using reverse SDE
            score = model(x_t, vec_t) / self.sigma(vec_t)[:, None, None, None]

            # The drift term of the reverse process in VE-SDE is -g(t)^2 * score
            # g(t)^2 = d(sigma(t)^2)/dt
            # For sigma(t) = sigma_min * (sigma_max/sigma_min)^t, we can compute g(t)
            # TODO: What does it mean?
            g_t_sq = (self.sigma(t) ** 2) * 2 * np.log(self.sigma_max / self.sigma_min)
            drift = -g_t_sq * score

            # Diffusion term
            diffusion = torch.sqrt(g_t_sq) * torch.randn_like(x_t)

            # Perform one step of Euler-Maruyama
            x_t = x_t + drift * dt + diffusion * torch.sqrt(-dt)

        return x_t
