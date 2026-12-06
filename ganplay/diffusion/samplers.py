"""Samplers + noise schedules for the three diffusion flavours in the playground.

  edm_sampler   EDM / EDM2 2nd-order Heun ODE solver in sigma space, with optional guidance by a second
                network (autoguidance: a smaller/less-trained model; or an unconditional one = CFG).
  GaussianDDPM  DiT's discrete 1000-step linear-beta DDPM with learned variance ("learned range"),
                timestep respacing, ancestral DDPM and deterministic DDIM sampling, plus the training loss.
  flow_sampler  SiT's linear interpolant x_t = t*x + (1-t)*noise, velocity field, Euler/Heun ODE.
"""
from __future__ import annotations

import numpy as np
import torch

# ---------------------------------------------------------------------------- EDM / EDM2


@torch.no_grad()
def edm_sampler(denoise, noise, num_steps=32, sigma_min=0.002, sigma_max=80, rho=7, S_churn=0, S_min=0,
                S_max=float("inf"), S_noise=1, randn_like=torch.randn_like, callback=None):
    """denoise(x, sigma) -> D(x; sigma). Returns x_0 (float32)."""
    dtype = torch.float32
    step_indices = torch.arange(num_steps, dtype=torch.float64, device=noise.device)
    t_steps = (sigma_max ** (1 / rho) + step_indices / (num_steps - 1)
               * (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))) ** rho
    t_steps = torch.cat([t_steps, torch.zeros_like(t_steps[:1])])

    x_next = noise.to(torch.float64) * t_steps[0]
    for i, (t_cur, t_next) in enumerate(zip(t_steps[:-1], t_steps[1:])):
        x_cur = x_next
        if S_churn > 0 and S_min <= t_cur <= S_max:
            gamma = min(S_churn / num_steps, np.sqrt(2) - 1)
            t_hat = t_cur + gamma * t_cur
            x_hat = x_cur + (t_hat ** 2 - t_cur ** 2).sqrt() * S_noise * randn_like(x_cur)
        else:
            t_hat, x_hat = t_cur, x_cur
        d_cur = (x_hat - denoise(x_hat.to(dtype), t_hat.to(dtype)).to(torch.float64)) / t_hat
        x_next = x_hat + (t_next - t_hat) * d_cur
        if i < num_steps - 1:  # 2nd-order correction
            d_prime = (x_next - denoise(x_next.to(dtype), t_next.to(dtype)).to(torch.float64)) / t_next
            x_next = x_hat + (t_next - t_hat) * (0.5 * d_cur + 0.5 * d_prime)
        if callback is not None:
            callback(i, x_next)
    return x_next.to(dtype)


def edm2_guided(net, labels, gnet=None, guidance=1.0):
    """EDM2 denoiser with guidance: D = gnet(x) + w * (net(x) - gnet(x))."""
    def denoise(x, sigma):
        sigma = sigma.expand(x.shape[0]) if sigma.ndim == 0 else sigma
        Dx = net(x, sigma, labels)
        if guidance == 1 or gnet is None:
            return Dx
        return gnet(x, sigma, labels if gnet.label_dim else None).lerp(Dx, guidance)
    return denoise


# ---------------------------------------------------------------------------- DDPM (DiT)


def _space_timesteps(num_timesteps, count):
    if count >= num_timesteps:
        return list(range(num_timesteps))
    stride = (num_timesteps - 1) / (count - 1)
    return sorted({int(round(i * stride)) for i in range(count)})


def _normal_kl(mean1, logvar1, mean2, logvar2):
    return 0.5 * (-1.0 + logvar2 - logvar1 + torch.exp(logvar1 - logvar2) + (mean1 - mean2) ** 2 * torch.exp(-logvar2))


def _approx_std_normal_cdf(x):
    return 0.5 * (1.0 + torch.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * torch.pow(x, 3))))


def _discretized_gaussian_loglik(x, means, log_scales):
    centered = x - means
    inv_stdv = torch.exp(-log_scales)
    cdf_plus = _approx_std_normal_cdf(inv_stdv * (centered + 1.0 / 255.0))
    cdf_min = _approx_std_normal_cdf(inv_stdv * (centered - 1.0 / 255.0))
    log_cdf_plus = torch.log(cdf_plus.clamp(min=1e-12))
    log_one_minus_cdf_min = torch.log((1.0 - cdf_min).clamp(min=1e-12))
    cdf_delta = cdf_plus - cdf_min
    return torch.where(x < -0.999, log_cdf_plus,
                       torch.where(x > 0.999, log_one_minus_cdf_min, torch.log(cdf_delta.clamp(min=1e-12))))


class GaussianDDPM:
    """Linear-beta DDPM (beta 1e-4 .. 0.02, T=1000), epsilon prediction + learned-range variance."""

    def __init__(self, num_timesteps=1000, use_timesteps=None):
        betas = np.linspace(1e-4 * 1000 / num_timesteps, 0.02 * 1000 / num_timesteps, num_timesteps,
                            dtype=np.float64)
        self.timestep_map = list(range(num_timesteps))
        if use_timesteps is not None:  # respacing: keep a subset, recompute betas from alpha_bar
            ac = np.cumprod(1.0 - betas)
            last, new_betas, self.timestep_map = 1.0, [], []
            for i, a in enumerate(ac):
                if i in use_timesteps:
                    new_betas.append(1 - a / last)
                    last = a
                    self.timestep_map.append(i)
            betas = np.array(new_betas)
        self.betas = betas
        self.num_timesteps = len(betas)
        alphas = 1.0 - betas
        self.ac = np.cumprod(alphas)
        self.ac_prev = np.append(1.0, self.ac[:-1])
        self.sqrt_ac = np.sqrt(self.ac)
        self.sqrt_1m_ac = np.sqrt(1.0 - self.ac)
        self.sqrt_recip_ac = np.sqrt(1.0 / self.ac)
        self.sqrt_recipm1_ac = np.sqrt(1.0 / self.ac - 1)
        self.post_var = betas * (1.0 - self.ac_prev) / (1.0 - self.ac)
        self.post_logvar = np.log(np.append(self.post_var[1], self.post_var[1:]))
        self.post_c1 = betas * np.sqrt(self.ac_prev) / (1.0 - self.ac)
        self.post_c2 = (1.0 - self.ac_prev) * np.sqrt(alphas) / (1.0 - self.ac)

    @classmethod
    def respaced(cls, steps, num_timesteps=1000):
        return cls(num_timesteps, set(_space_timesteps(num_timesteps, steps)))

    @staticmethod
    def _g(arr, t, x):
        return torch.as_tensor(arr, device=x.device, dtype=torch.float32)[t].view(-1, *([1] * (x.ndim - 1)))

    def q_sample(self, x0, t, noise):
        return self._g(self.sqrt_ac, t, x0) * x0 + self._g(self.sqrt_1m_ac, t, x0) * noise

    def p_mean_variance(self, out, x, t):
        """out = model output [eps, v] (learned range) or [eps]; t = index into this (maybe respaced) schedule."""
        C = x.shape[1]
        if out.shape[1] == 2 * C:
            eps, v = out[:, :C], out[:, C:]
            min_log = self._g(self.post_logvar, t, x)
            max_log = self._g(np.log(self.betas), t, x)
            frac = (v + 1) / 2
            logvar = frac * max_log + (1 - frac) * min_log
        else:
            eps = out
            logvar = self._g(np.log(np.append(self.post_var[1], self.betas[1:])), t, x)  # fixed-large
        x0 = self._g(self.sqrt_recip_ac, t, x) * x - self._g(self.sqrt_recipm1_ac, t, x) * eps
        mean = self._g(self.post_c1, t, x) * x0 + self._g(self.post_c2, t, x) * x
        return mean, logvar, x0, eps

    def model_t(self, t):
        return torch.as_tensor(self.timestep_map, device=t.device)[t]

    @torch.no_grad()
    def sample(self, model_fn, noise, method="ddpm", randn_like=torch.randn_like, callback=None):
        """model_fn(x, t_model) -> output. method: 'ddpm' (ancestral, learned var) or 'ddim' (eta=0)."""
        x = noise
        for i in reversed(range(self.num_timesteps)):
            t = torch.full([x.shape[0]], i, device=x.device, dtype=torch.long)
            out = model_fn(x, self.model_t(t)).float()
            mean, logvar, x0, eps = self.p_mean_variance(out, x, t)
            if method == "ddim":
                x = self._g(np.sqrt(self.ac_prev), t, x) * x0 + self._g(np.sqrt(1 - self.ac_prev), t, x) * eps
            else:
                x = mean + (torch.exp(0.5 * logvar) * randn_like(x) if i > 0 else 0)
            if callback is not None:
                callback(self.num_timesteps - 1 - i, x)
        return x

    def training_loss(self, model_fn, x0, labels):
        """DiT's hybrid objective: MSE on epsilon + VLB term that trains only the variance head."""
        t = torch.randint(0, self.num_timesteps, (x0.shape[0],), device=x0.device)
        noise = torch.randn_like(x0)
        xt = self.q_sample(x0, t, noise)
        out = model_fn(xt, self.model_t(t), labels).float()
        C = x0.shape[1]
        mse = ((out[:, :C] - noise) ** 2).mean(dim=(1, 2, 3))
        if out.shape[1] != 2 * C:
            return mse
        frozen = torch.cat([out[:, :C].detach(), out[:, C:]], dim=1)
        mean, logvar, _, _ = self.p_mean_variance(frozen, xt, t)
        true_mean = self._g(self.post_c1, t, xt) * x0 + self._g(self.post_c2, t, xt) * xt
        true_logvar = self._g(self.post_logvar, t, xt)
        kl = _normal_kl(true_mean, true_logvar, mean, logvar).mean(dim=(1, 2, 3)) / np.log(2.0)
        nll = -_discretized_gaussian_loglik(x0, mean, 0.5 * logvar).mean(dim=(1, 2, 3)) / np.log(2.0)
        return mse + torch.where(t == 0, nll, kl)


# ---------------------------------------------------------------------------- flow matching (SiT)


@torch.no_grad()
def flow_sampler(velocity, noise, num_steps=50, method="heun", t_end=1.0, callback=None):
    """Integrate dx/dt = v(x, t) from t=0 (noise) to t=1 (data). SiT linear path: x_t = t*x + (1-t)*eps."""
    ts = torch.linspace(0.0, t_end, num_steps + 1, device=noise.device, dtype=torch.float64)
    x = noise.to(torch.float64)
    for i in range(num_steps):
        t0, t1 = ts[i], ts[i + 1]
        v0 = velocity(x.float(), t0.float().expand(x.shape[0])).double()
        if method == "heun" and i < num_steps - 1:
            x_e = x + (t1 - t0) * v0
            v1 = velocity(x_e.float(), t1.float().expand(x.shape[0])).double()
            x = x + (t1 - t0) * 0.5 * (v0 + v1)
        else:
            x = x + (t1 - t0) * v0
        if callback is not None:
            callback(i, x)
    return x.float()


def flow_loss(model_fn, x1, labels):
    """Velocity matching: v_theta(x_t, t) ~ x1 - x0 along x_t = t*x1 + (1-t)*x0, t ~ U[0, 1]."""
    t = torch.rand(x1.shape[0], device=x1.device)
    x0 = torch.randn_like(x1)
    tt = t.view(-1, 1, 1, 1)
    xt = tt * x1 + (1 - tt) * x0
    v = model_fn(xt, t, labels).float()[:, :x1.shape[1]]
    return ((v - (x1 - x0)) ** 2).mean(dim=(1, 2, 3))


# ---------------------------------------------------------------------------- EDM2 loss


def edm2_loss(net, x, labels, P_mean=-0.4, P_std=1.0, sigma_data=0.5):
    """EDM2: lognormal sigma, EDM weighting, learned uncertainty logvar(sigma). Returns per-sample loss
    *summed over pixels* (as in the official code - the optimizer is Adam, so scale only sets the effective lr)."""
    sigma = (torch.randn([x.shape[0], 1, 1, 1], device=x.device) * P_std + P_mean).exp()
    weight = (sigma ** 2 + sigma_data ** 2) / (sigma * sigma_data) ** 2
    noise = torch.randn_like(x) * sigma
    denoised, logvar = net(x + noise, sigma, labels, return_logvar=True)
    loss = (weight / logvar.exp()) * ((denoised - x) ** 2) + logvar
    return loss.sum(dim=(1, 2, 3))
