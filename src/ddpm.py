import torch
import torch.nn.functional as F
from tqdm.auto import tqdm


def extract(v, t, x_shape):
    """
    Extract some coefficients at specified time_steps, then reshape to
    [batch_size, 1, 1, 1, 1, ...] for broadcasting purposes.
    """
    device = t.device
    out = torch.gather(v, index=t.cpu(), dim=0).float().to(device)
    return out.view([t.shape[0]] + [1] * (len(x_shape) - 1))


class DDPM:
    def __init__(self, time_steps=1000, beta_start=0.0001, beta_end=0.02):
        self.time_steps = time_steps

        # 1. beta schedule
        self.betas = torch.linspace(beta_start, beta_end, time_steps)

        # alphas = 1. - betas
        # alphas_cumprod corresponds to alpha_bar in the paper
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, axis=0)

        # alphas_cumprod_prev represents alpha_bar_{t-1}
        # # At t=0, we define it as 1.0
        # TODO: why we need alphas_cumprod_prev?
        self.alphas_cumprod_prev = F.pad(self.alphas_cumprod[:-1], (1, 0), value=1.0)

        # sqrt(alpha_bar_t)
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        # sqrt(1 - alpha_bar_t)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)

        # Formula (7)
        # This is the variance of the posterior distribution q(x_{t-1} | x_t, x_0)
        self.posterior_variance = (
            self.betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        )

        # Formula (11)
        # 1 / sqrt(alpha_t)
        self.sqrt_recip_alphas = torch.sqrt(1.0 / self.alphas)
        # beta_t / sqrt(1 - alpha_bar_t)
        self.sqrt_alphas_cumprod_div_sqrt_one_minus_alphas_cumprod = (
            self.betas / torch.sqrt(1.0 - self.alphas_cumprod)
        )

    def q_sample(self, x_start, t, noise=None):
        """
        Forward noise addition process (q_sample).
        Based on x_0 and time step t, directly compute x_t at any given moment.
        x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * epsilon
        """
        if noise is None:
            noise = torch.randn_like(x_start)

        # Extract the coefficient corresponding to time step t
        sqrt_alphas_cumprod_t = extract(self.sqrt_alphas_cumprod, t, x_start.shape)
        sqrt_one_minus_alphas_cumprod_t = extract(
            self.sqrt_one_minus_alphas_cumprod, t, x_start.shape
        )

        # Apply the formula to calculate x_t
        noisy_image = (
            sqrt_alphas_cumprod_t * x_start + sqrt_one_minus_alphas_cumprod_t * noise
        )
        return noisy_image

    @torch.no_grad()
    def p_sample(self, model, x_t, t):
        """
        Reverse sampling step (p_sample).
        Compute x_{t-1} from x_t and the model-predicted noise.
        """
        # model_output is the predicted noise epsilon_theta
        model_output = model(x_t, t)

        # Extract the coefficient corresponding to time step t
        sqrt_recip_alphas_t = extract(self.sqrt_recip_alphas, t, x_t.shape)
        sqrt_alphas_cumprod_div_sqrt_one_minus_alphas_cumprod_t = extract(
            self.sqrt_alphas_cumprod_div_sqrt_one_minus_alphas_cumprod, t, x_t.shape
        )

        # Formula (11)
        # mu_theta(x_t, t) = 1/sqrt(alpha_t) * (x_t - beta_t/sqrt(1-alpha_bar_t) * epsilon_theta)
        pred_mean = sqrt_recip_alphas_t * (
            x_t - sqrt_alphas_cumprod_div_sqrt_one_minus_alphas_cumprod_t * model_output
        )

        if t.min() == 0:
            return pred_mean
        else:
            posterior_variance_t = extract(self.posterior_variance, t, x_t.shape)
            noise = torch.randn_like(x_t)
            return pred_mean + torch.sqrt(posterior_variance_t) * noise

    @torch.no_grad()
    def p_sample_loop(self, model, shape):
        """
        The complete sampling cycle, denoising step by step from T-1 to 0.
        """
        device = next(model.parameters()).device

        # Starting from a pure noise image x_T
        img = torch.randn(shape, device=device)

        imgs = []
        # from T-1 iterate to 0
        for i in tqdm(
            reversed(range(0, self.time_steps)),
            desc="Sampling loop",
            total=self.time_steps,
        ):
            t = torch.full((shape[0],), i, device=device, dtype=torch.long)
            img = self.p_sample(model, img, t)
            imgs.append(img.cpu().numpy())

        return imgs[-1]

    def training_loss(self, model, x_start, t):
        noise = torch.randn_like(x_start)

        x_noisy = self.q_sample(x_start, t, noise=noise)

        predicted_noise = model(x_noisy, t)

        loss = F.mse_loss(noise, predicted_noise)

        return loss
