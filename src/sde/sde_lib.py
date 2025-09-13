"""Unified SDE / ODE abstraction layer.

Exposes a minimal common interface:
        - drift(x, t): deterministic component f(x,t)
        - diffusion(t): scalar (broadcast) diffusion coefficient g(t) (0 for ODE / flow)
        - training_loss(model, x0): task-specific supervised objective
        - sample(model, shape, **kwargs): generic reverse-time sampler

Supported processes:
        DDPM (as continuous VP-SDE approximation)
        VE-SDE (variance exploding)
        Flow Matching (deterministic ODE, diffusion=0)

Conventions:
        Model outputs:
                - VP / DDPM: model predicts epsilon (noise)
                - VE-SDE: model predicts score * sigma(t) (following existing code) -> target -noise
                - Flow Matching: model predicts velocity v_t

        Score definitions:
                - VP/DDPM score(x,t) = -epsilon / sigma_t where sigma_t^2 = 1 - alpha_bar(t)
                - VE score(x,t) = (model_out / sigma(t)^2) * sigma(t) ??? We adopt: model_out = score * sigma(t) => score = model_out / sigma(t)

Sampling:
        Reverse SDE: dx = [drift(x,t) - g(t)^2 * score(x,t)] dt + g(t) dW_bar (Euler-Maruyama)
        ODE (flow matching): dx = v_theta(x,t) dt (Euler)
"""

import abc
import torch
import torch.nn.functional as F
import math
from typing import Tuple


class SDE(abc.ABC):
    def __init__(self, name, N, is_sde=True):
        self.name: str = name
        self.N = N
        self.is_sde: bool = is_sde  # False => deterministic ODE

    @property
    @abc.abstractmethod
    def T(self):
        """End time of the SDE."""
        pass

    @abc.abstractmethod
    def sde(self, x, t):
        pass

    @abc.abstractmethod
    def marginal_prob(self, x, t):
        """Parameters to determine the marginal distribution of the SDE, $p_t(x)$."""
        pass

    @abc.abstractmethod
    def prior_sampling(self, shape):
        """Generate one sample from the prior distribution, $p_T(x)$."""
        pass

    @abc.abstractmethod
    def prior_logp(self, z):
        """Compute log-density of the prior distribution.

        Useful for computing the log-likelihood via probability flow ODE.

        Args:
        z: latent code
        Returns:
        log probability density
        """
        pass

    def discretize(self, x, t):
        """Discretize the SDE in the form: x_{i+1} = x_i + f_i(x_i) + G_i z_i.

        Useful for reverse diffusion sampling and probabiliy flow sampling.
        Defaults to Euler-Maruyama discretization.

        Args:
        x: a torch tensor
        t: a torch float representing the time step (from 0 to `self.T`)

        Returns:
        f, G
        """
        dt = 1 / self.N
        drift, diffusion = self.sde(x, t)
        f = drift * dt
        G = diffusion * torch.sqrt(torch.tensor(dt, device=t.device))
        return f, G

    def reverse(self, score_fn, probability_flow=False):
        """Create the reverse-time SDE/ODE.

        Args:
        score_fn: A time-dependent score-based model that takes x and t and returns the score.
        probability_flow: If `True`, create the reverse-time ODE used for probability flow sampling.
        """
        N = self.N
        T = self.T
        sde_fn = self.sde
        discretize_fn = self.discretize

        # Build the class for reverse-time SDE.
        class RSDE(self.__class__):
            def __init__(self):
                self.N = N
                self.probability_flow = probability_flow

            @property
            def T(self):
                return T

            def sde(self, x, t):
                """Create the drift and diffusion functions for the reverse SDE/ODE."""
                drift, diffusion = sde_fn(x, t)
                score = score_fn(x, t)
                drift = drift - diffusion[:, None, None, None] ** 2 * score * (
                    0.5 if self.probability_flow else 1.0
                )
                # Set the diffusion function to zero for ODEs.
                diffusion = 0.0 if self.probability_flow else diffusion
                return drift, diffusion

            def discretize(self, x, t):
                """Create discretized iteration rules for the reverse diffusion sampler."""
                f, G = discretize_fn(x, t)
                rev_f = f - G[:, None, None, None] ** 2 * score_fn(x, t) * (
                    0.5 if self.probability_flow else 1.0
                )
                rev_G = torch.zeros_like(G) if self.probability_flow else G
                return rev_f, rev_G

        return RSDE()


#############################################
# 以下为新增的三种过程: DDPM(VP-SDE), VE-SDE(score matching), Flow Matching(确定性ODE)
# 统一放在本文件中并继承上面的 SDE 抽象基类。
#############################################


class VPDDPM(SDE):
    """Variance Preserving (VP) SDE 对应连续化的 DDPM 版本。

    Forward SDE: d x = -1/2 * beta(t) * x dt + sqrt(beta(t)) dW
    beta(t) 线性调度: beta(t) = beta_min + (beta_max - beta_min) * t,  t∈[0,1]

    Marginal: x_t = sqrt(alpha_bar(t)) x_0 + sqrt(1 - alpha_bar(t)) * eps
      其中 alpha_bar(t) = exp( - ∫_0^t beta(s) ds ) = exp( - (beta_max-beta_min)/2 * t^2 - beta_min * t )

    模型输出假定为 预测噪声 epsilon_theta(x_t, t)。
    训练目标: MSE(eps, eps_theta)
    采样: 采用标准离散 DDPM 反向过程 (与原离散实现一致)。
    """

    def __init__(self, N: int = 1000, beta_min: float = 1e-4, beta_max: float = 2e-2):
        super().__init__(name="vp_ddpm", N=N, is_sde=True)
        self.beta_min = beta_min
        self.beta_max = beta_max
        # 预计算离散调度(与传统 DDPM 一致) 便于复用原离散采样逻辑
        self.timesteps = N
        self.discrete_betas = torch.linspace(beta_min, beta_max, N)
        self.alphas = 1.0 - self.discrete_betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.alphas_cumprod_prev = torch.cat([
            torch.ones(1), self.alphas_cumprod[:-1]
        ])  # alpha_bar_{t-1}
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)
        self.sqrt_recip_alphas = torch.sqrt(1.0 / self.alphas)
        self.sqrt_alphas_cumprod_div_sqrt_one_minus = (
            self.discrete_betas / torch.sqrt(1.0 - self.alphas_cumprod)
        )
        self.posterior_variance = (
            self.discrete_betas
            * (1.0 - self.alphas_cumprod_prev)
            / (1.0 - self.alphas_cumprod)
        )

    # ===== 连续形式 =====
    @property
    def T(self):  # noqa: D401
        return 1.0

    def beta(self, t: torch.Tensor):
        return self.beta_min + (self.beta_max - self.beta_min) * t

    def alpha_bar(self, t: torch.Tensor):
        # exp( - (b_max-b_min)/2 * t^2 - b_min * t )
        c = self.beta_max - self.beta_min
        return torch.exp(-0.5 * c * t**2 - self.beta_min * t)

    def sde(self, x: torch.Tensor, t: torch.Tensor):
        beta_t = self.beta(t).to(x.device)
        drift = -0.5 * beta_t[:, None, None, None] * x
        diffusion = torch.sqrt(beta_t)
        return drift, diffusion

    def marginal_prob(self, x0: torch.Tensor, t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        a_bar = self.alpha_bar(t).to(x0.device)
        mean = a_bar.sqrt()[:, None, None, None] * x0
        std = torch.sqrt(1.0 - a_bar)  # (batch,)
        return mean, std

    def prior_sampling(self, shape):
        return torch.randn(shape)

    def prior_logp(self, z: torch.Tensor):
    # 标准正态 logp
        return -0.5 * (z.view(z.shape[0], -1) ** 2 + math.log(2 * math.pi)).sum(dim=1)

    # ===== 训练与采样 =====
    def training_loss(self, model, x0: torch.Tensor):
        b = x0.shape[0]
        device = x0.device
        # 连续 t ~ U(0,1)
        t = torch.rand(b, device=device)
        mean, std = self.marginal_prob(x0, t)
        noise = torch.randn_like(x0)
        xt = mean + std[:, None, None, None] * noise
        pred_noise = model(xt, t)
        return F.mse_loss(pred_noise, noise)

    @torch.no_grad()
    def sample(self, model, shape):
        # 复用离散 DDPM 反向过程，索引从 T-1 -> 0
        device = next(model.parameters()).device
        img = torch.randn(shape, device=device)
        for i in reversed(range(self.timesteps)):
            # gather 系数
            sqrt_recip_alpha_t = self.sqrt_recip_alphas[i].to(device)
            coef = self.sqrt_alphas_cumprod_div_sqrt_one_minus[i].to(device)
            # 模型输入需要归一化时间 (i / (T-1)) 以匹配连续训练接口；如果模型期望整数索引，可自行调整
            t_cont = torch.full((shape[0],), i / (self.timesteps - 1), device=device)
            eps_theta = model(img, t_cont)
            pred_mean = sqrt_recip_alpha_t * (img - coef * eps_theta)
            if i == 0:
                img = pred_mean
            else:
                var = self.posterior_variance[i].to(device)
                img = pred_mean + torch.sqrt(var) * torch.randn_like(img)
        return img


class VESDE(SDE):
    """Variance Exploding (VE) SDE (Score Matching).

    Forward SDE: d x = 0 * dt + g(t) dW,  g(t) = sigma(t) * sqrt(2 log(sigma_max/sigma_min))
    sigma(t) = sigma_min * (sigma_max / sigma_min)^t
    Marginal: x_t = x_0 + sigma(t) * z

    模型输出: score(x,t) * sigma(t)  (即论文中常见 re-scaled 输出) => 训练目标 -noise
    """

    def __init__(self, N: int = 1000, sigma_min: float = 0.01, sigma_max: float = 50.0, eps: float = 1e-5):
        super().__init__(name="ve_sde", N=N, is_sde=True)
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max
        self.eps = eps
        self.log_ratio = math.log(sigma_max / sigma_min)

    @property
    def T(self):
        return 1.0

    def sigma(self, t: torch.Tensor):
        return self.sigma_min * torch.exp(self.log_ratio * t)

    def g(self, t: torch.Tensor):
        # g(t) = sigma(t) * sqrt(2 log(sigma_max/sigma_min))
        return self.sigma(t) * math.sqrt(2.0 * self.log_ratio)

    def sde(self, x: torch.Tensor, t: torch.Tensor):
        drift = torch.zeros_like(x)
        diffusion = self.g(t).to(x.device)
        return drift, diffusion

    def marginal_prob(self, x0: torch.Tensor, t: torch.Tensor):
        std = self.sigma(t).to(x0.device)
        mean = x0
        return mean, std

    def prior_sampling(self, shape):
        # 在 t=1 时 sigma(1)=sigma_max, 理论上分布 ~ N(x0, sigma_max^2 I), 采样时常直接用 N(0, sigma_max^2 I)
        return torch.randn(shape) * self.sigma_max

    def prior_logp(self, z: torch.Tensor):
    # 近似假设先验 ~ N(0, sigma_max^2 I)
        var = self.sigma_max ** 2
        return -0.5 * (z.view(z.shape[0], -1) ** 2 / var + math.log(2 * math.pi * var)).sum(dim=1)

    def training_loss(self, model, x0: torch.Tensor):
        b = x0.shape[0]
        device = x0.device
        t = torch.rand(b, device=device) * (1 - self.eps) + self.eps
        mean, std = self.marginal_prob(x0, t)
        noise = torch.randn_like(x0)
        xt = mean + std[:, None, None, None] * noise
        out = model(xt, t)  # 期望 out ≈ score * sigma(t) = -(noise / std) * std = -noise
        target = -noise
        return F.mse_loss(out, target)

    @torch.no_grad()
    def sample(self, model, shape, num_corrector_steps: int = 1, snr: float = 0.16):
        # Predictor-Corrector 采样 (简化自原实现)
        device = next(model.parameters()).device
        x = torch.randn(shape, device=device) * self.sigma_max
        ts = torch.linspace(1.0, 0.0, self.N, device=device)
        for i in range(self.N):
            t = ts[i]
            vec_t = torch.full((shape[0],), t, device=device)
            # Corrector: Langevin MCMC
            for _ in range(num_corrector_steps):
                sigma_t = self.sigma(vec_t)[:, None, None, None]
                score = model(x, vec_t) / sigma_t  # 还原 score
                grad_norm = torch.norm(score.reshape(score.shape[0], -1), dim=-1).mean()
                noise_norm = math.sqrt(torch.prod(torch.tensor(x.shape[1:], device=device)).item())
                step_size = 2 * (snr * noise_norm / (grad_norm + 1e-8)) ** 2
                x = x + step_size * score + torch.sqrt(2 * step_size) * torch.randn_like(x)
            # Predictor: 反向 SDE (Euler-Maruyama)
            g_t = self.g(vec_t)
            sigma_t = self.sigma(vec_t)
            score = model(x, vec_t) / sigma_t[:, None, None, None]
            drift = - (g_t ** 2)[:, None, None, None] * score
            # 时间步长 (均匀)
            if i < self.N - 1:
                dt = ts[i + 1] - t  # 负数
            else:
                dt = ts[i] - ts[i]  # 0
            diffusion = g_t[:, None, None, None] * torch.sqrt(-dt) * torch.randn_like(x) if i < self.N - 1 else 0.0
            x = x + drift * dt + diffusion
        return x


class FlowMatchingSDE(SDE):
    """Flow Matching (确定性 ODE, diffusion=0)。

    使用简单的线性插值 x_t = (1 - t) x0 + t x1, 其中 x1 ~ N(0,I)
    训练: 模型预测恒定速度 v = x1 - x0 (与 t 无关)。
    采样: 从 x1 噪声起点, 反向积分 t:1->0 (Euler), dt<0。
    注意: 该 forward 速度依赖 (x0,x1) 无法仅凭 x_t 重建, 因此我们不真正使用 forward sde() 进行建模；
    这里只为满足接口, sde() 返回零 drift/diffusion (占位)。采样使用自定义 ODE 积分。
    """

    def __init__(self, N: int = 1000):
        super().__init__(name="flow_matching", N=N, is_sde=False)

    @property
    def T(self):
        return 1.0

    def sde(self, x, t):
        batch = x.shape[0]
        diffusion = torch.zeros(batch, device=x.device)
        drift = torch.zeros_like(x)
        return drift, diffusion

    def marginal_prob(self, x, t):
        # 仅占位: 真实边缘分布依赖混合 (x0,x1)。返回当前 x 及 0 方差。
        std = torch.zeros_like(t)
        return x, std

    def prior_sampling(self, shape):
        # t=1 噪声端点 ~ N(0,I)
        return torch.randn(shape)

    def prior_logp(self, z):
        return -0.5 * (z.view(z.shape[0], -1) ** 2 + math.log(2 * math.pi)).sum(dim=1)

    def training_loss(self, model, x0: torch.Tensor):
        device = x0.device
        b = x0.shape[0]
        x1 = torch.randn_like(x0)
        t = torch.rand(b, device=device)
        xt = (1 - t)[:, None, None, None] * x0 + t[:, None, None, None] * x1
        target_v = x1 - x0
        pred_v = model(xt, t)
        return F.mse_loss(pred_v, target_v)

    @torch.no_grad()
    def sample(self, model, shape):
        device = next(model.parameters()).device
        x = torch.randn(shape, device=device)  # t=1 噪声
        ts = torch.linspace(1.0, 0.0, self.N, device=device)
        for i in range(self.N - 1):
            t = ts[i]
            dt = ts[i + 1] - ts[i]  # 负
            vec_t = torch.full((shape[0],), t, device=device)
            v = model(x, vec_t)
            x = x + v * dt  # dt<0 => 向数据方向更新
        return x


__all__ = [
    "SDE",
    "VPDDPM",
    "VESDE",
    "FlowMatchingSDE",
]
