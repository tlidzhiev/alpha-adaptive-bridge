"""Spatially-varying Alpha-Adaptive Schrödinger Bridge built on top of I2SB.

For overlay/watermark formation ``J = (1 - alpha) * X + alpha * W``, this bridge adapts
both the endpoint prior and the diagonal diffusion variance pixel-wise from continuous
opacity ``alpha in [0, 1]``:

- Per-pixel variance scaling: ``beta_t(p) = c(alpha(p)) * beta_t``, with
  ``c(alpha) = c_min + (1 - c_min) * alpha**variance_gamma``.
  Mean interpolation weights ``(mu_x0, mu_x1)`` are invariant to ``c(p)``, while bridge
  and posterior variances scale linearly with ``c(p)`` (exact OT-ODE as ``c -> 0``,
  full stochastic SDE as ``c -> 1``).
- Continuous endpoint prior: ``x1(p) = (1 - phi(alpha(p))) * J(p) + phi(alpha(p)) * eps``,
  where ``phi(alpha) = clamp((alpha - tau) / (1 - tau), 0, 1)**endpoint_power`` preserves
  surviving clean signal for semi-transparent regions and smoothly transitions to Gaussian
  noise as ``alpha -> 1`` (opaque regions).
"""

from __future__ import annotations

import copy
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch
from diffusers.models.unets.unet_2d import UNet2DModel
from peft import LoraConfig, PeftModel, get_peft_model
from torch import nn

from .model import (
    I2SBBridge,
    _expand_to,
    adapt_unet_in_channels,
    build_i2sb_model,
    compute_gaussian_product_coef,
)


class AlphaAdaptiveBridge(I2SBBridge):
    """Per-pixel alpha-adaptive Schrödinger Bridge sampler and forward process."""

    def __init__(
        self,
        num_timesteps: int,
        beta_max: float,
        t0: float,
        t1: float,
        device: torch.device,
        adaptive_variance: bool = True,
        variance_gamma: float = 2.0,
        c_min: float = 0.0,
        adaptive_endpoint: bool = True,
        endpoint_tau: float = 0.6,
        endpoint_power: float = 2.0,
        ot_ode: bool = True,
    ) -> None:
        super().__init__(
            num_timesteps=num_timesteps,
            beta_max=beta_max,
            t0=t0,
            t1=t1,
            ot_ode=ot_ode,
            device=device,
        )
        if not 0.0 <= c_min <= 1.0:
            raise ValueError(f'c_min must be in [0, 1], got {c_min}.')
        if variance_gamma <= 0.0:
            raise ValueError(f'variance_gamma must be positive, got {variance_gamma}.')
        if not 0.0 <= endpoint_tau < 1.0:
            raise ValueError(f'endpoint_tau must be in [0, 1), got {endpoint_tau}.')
        if endpoint_power <= 0.0:
            raise ValueError(f'endpoint_power must be positive, got {endpoint_power}.')

        self.adaptive_variance = adaptive_variance
        self.variance_gamma = variance_gamma
        self.c_min = c_min
        self.adaptive_endpoint = adaptive_endpoint
        self.endpoint_tau = endpoint_tau
        self.endpoint_power = endpoint_power

    @classmethod
    def from_config(  # type: ignore[override]
        cls,
        i2sb_cfg: dict[str, Any],
        device: torch.device,
        *,
        adaptive_variance: bool | None = None,
        variance_gamma: float | None = None,
        c_min: float | None = None,
        adaptive_endpoint: bool | None = None,
        endpoint_tau: float | None = None,
        endpoint_power: float | None = None,
        ot_ode: bool | None = None,
    ) -> AlphaAdaptiveBridge:
        """Construct an `AlphaAdaptiveBridge` from `i2sb_config.json` with optional overrides."""
        return cls(
            num_timesteps=int(i2sb_cfg.get('interval', 1000)),
            beta_max=float(i2sb_cfg.get('beta_max', 0.3)),
            t0=float(i2sb_cfg.get('t0', 1e-4)),
            t1=float(i2sb_cfg.get('T', 1.0)),
            device=device,
            adaptive_variance=(
                bool(i2sb_cfg.get('adaptive_variance', True))
                if adaptive_variance is None
                else bool(adaptive_variance)
            ),
            variance_gamma=(
                float(i2sb_cfg.get('variance_gamma', 2.0))
                if variance_gamma is None
                else float(variance_gamma)
            ),
            c_min=float(i2sb_cfg.get('c_min', 0.0)) if c_min is None else float(c_min),
            adaptive_endpoint=(
                bool(i2sb_cfg.get('adaptive_endpoint', True))
                if adaptive_endpoint is None
                else bool(adaptive_endpoint)
            ),
            endpoint_tau=(
                float(i2sb_cfg.get('endpoint_tau', 0.6))
                if endpoint_tau is None
                else float(endpoint_tau)
            ),
            endpoint_power=(
                float(i2sb_cfg.get('endpoint_power', 2.0))
                if endpoint_power is None
                else float(endpoint_power)
            ),
            ot_ode=bool(i2sb_cfg.get('ot_ode', True)) if ot_ode is None else bool(ot_ode),
        )

    def variance_scale(self, alpha: torch.Tensor) -> torch.Tensor:
        """Per-pixel bridge diffusion variance scale `c(alpha)` in `[0, 1]`."""
        alpha_clamped = alpha.float().clamp(0.0, 1.0)
        if not self.adaptive_variance:
            val = 0.0 if self.ot_ode else 1.0
            return torch.full_like(alpha_clamped, val)
        return self.c_min + (1.0 - self.c_min) * alpha_clamped.pow(self.variance_gamma)

    def endpoint_mix(self, alpha: torch.Tensor) -> torch.Tensor:
        """Per-pixel endpoint noise weight `phi(alpha)` in `[0, 1]`."""
        alpha_clamped = alpha.float().clamp(0.0, 1.0)
        if not self.adaptive_endpoint:
            return torch.zeros_like(alpha_clamped)
        ramp = ((alpha_clamped - self.endpoint_tau) / (1.0 - self.endpoint_tau)).clamp(0.0, 1.0)
        return ramp.pow(self.endpoint_power)

    def prepare_endpoint(self, corrupted: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
        """Construct continuous alpha-adaptive endpoint `x1 = (1 - phi) * J + phi * eps`."""
        phi = self.endpoint_mix(alpha).to(dtype=corrupted.dtype)
        if not self.adaptive_endpoint:
            return corrupted
        return (1.0 - phi) * corrupted + phi * torch.randn_like(corrupted)

    def q_sample_adaptive(
        self,
        step: torch.Tensor,
        x0: torch.Tensor,
        x1: torch.Tensor,
        alpha: torch.Tensor,
    ) -> torch.Tensor:
        """Sample `xt` from the per-pixel diagonal bridge `q(xt | x0, x1, alpha)`."""
        std_fwd = _expand_to(self.std_fwd[step], x0)
        std_bwd = _expand_to(self.std_bwd[step], x0)
        mu_x0, mu_x1, var = compute_gaussian_product_coef(std_fwd, std_bwd)
        xt = mu_x0 * x0 + mu_x1 * x1
        c_map = self.variance_scale(alpha).to(dtype=xt.dtype)
        if self.adaptive_variance or not self.ot_ode:
            xt = xt + torch.sqrt((c_map * var).clamp_min(0.0)) * torch.randn_like(xt)
        return xt

    def p_posterior_adaptive(
        self,
        prev_step: int,
        step: int,
        x_n: torch.Tensor,
        pred_x0: torch.Tensor,
        alpha: torch.Tensor,
    ) -> torch.Tensor:
        """Sample `x_{prev_step}` from the per-pixel posterior `p(x_prev | x_step, pred_x0, alpha)`."""
        std_n = self.std_fwd[step]
        std_prev = self.std_fwd[prev_step]
        std_delta = torch.sqrt(torch.clamp(std_n**2 - std_prev**2, min=1e-12))
        mu_x0, mu_xn, var = compute_gaussian_product_coef(std_prev, std_delta)
        xt_prev = mu_x0 * pred_x0 + mu_xn * x_n
        if prev_step > 0 and (self.adaptive_variance or not self.ot_ode):
            c_map = self.variance_scale(alpha).to(dtype=xt_prev.dtype)
            xt_prev = xt_prev + torch.sqrt((c_map * var).clamp_min(0.0)) * torch.randn_like(xt_prev)
        return xt_prev

    @staticmethod
    def build_model_input(
        xt: torch.Tensor,
        corrupted: torch.Tensor,
        alpha: torch.Tensor,
        cond_x1: bool = True,
        cond_alpha: bool = True,
    ) -> torch.Tensor:
        """Concatenate `[xt, (corrupted), (2*alpha - 1)]` along the channel dimension."""
        parts = [xt]
        if cond_x1:
            parts.append(corrupted)
        if cond_alpha:
            parts.append(alpha.float().clamp(0.0, 1.0) * 2.0 - 1.0)
        return torch.cat(parts, dim=1) if len(parts) > 1 else xt

    @torch.no_grad()
    def sample_adaptive(
        self,
        unet: nn.Module,
        corrupted: torch.Tensor,
        alpha: torch.Tensor,
        nfe: int = 8,
        cond_x1: bool = True,
        cond_alpha: bool = True,
        clip_denoised: bool = True,
        autocast_fn: Any = nullcontext,
    ) -> torch.Tensor:
        """Run reverse Alpha-Adaptive Bridge sampling from `corrupted` and `alpha`."""
        steps = np.linspace(0, self.num_timesteps - 1, nfe + 1, dtype=int).tolist()
        xt = self.prepare_endpoint(corrupted, alpha)
        batch_size = corrupted.shape[0]
        model_dtype = next((p.dtype for p in unet.parameters()), corrupted.dtype)
        for prev_step, step in zip(reversed(steps[:-1]), reversed(steps[1:]), strict=True):
            step_t = torch.full((batch_size,), step, device=self.device, dtype=torch.long)
            timesteps = self.noise_levels[step_t]
            model_in = self.build_model_input(
                xt, corrupted, alpha, cond_x1=cond_x1, cond_alpha=cond_alpha
            ).to(dtype=model_dtype)
            with autocast_fn():
                pred = unet(model_in, timesteps).sample
            pred_x0 = self.predict_x0(step_t, xt, pred.float(), clip_denoised=clip_denoised)
            xt = self.p_posterior_adaptive(prev_step, step, xt, pred_x0, alpha)
        return xt.clamp(-1.0, 1.0)


def build_alpha_adaptive_for_training(
    checkpoint_path: str | Path,
    device: torch.device,
    *,
    cond_x1: bool = True,
    cond_alpha: bool = True,
    adaptive_variance: bool = True,
    variance_gamma: float = 2.0,
    c_min: float = 0.0,
    adaptive_endpoint: bool = True,
    endpoint_tau: float = 0.6,
    endpoint_power: float = 2.0,
    ot_ode: bool | None = None,
    gradient_checkpointing: bool = False,
    lora_config: LoraConfig | None = None,
) -> tuple[UNet2DModel | PeftModel, AlphaAdaptiveBridge, dict[str, Any]]:
    """Build a UNet + `AlphaAdaptiveBridge` for full or LoRA fine-tuning."""
    unet, _base_bridge, i2sb_cfg = build_i2sb_model(
        checkpoint_path, device=device, dtype=torch.float32
    )
    bridge = AlphaAdaptiveBridge.from_config(
        i2sb_cfg,
        device=device,
        adaptive_variance=adaptive_variance,
        variance_gamma=variance_gamma,
        c_min=c_min,
        adaptive_endpoint=adaptive_endpoint,
        endpoint_tau=endpoint_tau,
        endpoint_power=endpoint_power,
        ot_ode=ot_ode,
    )

    i2sb_cfg.update(
        {
            'bridge_type': 'alpha_adaptive',
            'cond_x1': bool(cond_x1),
            'cond_alpha': bool(cond_alpha),
            'adaptive_variance': bridge.adaptive_variance,
            'variance_gamma': bridge.variance_gamma,
            'c_min': bridge.c_min,
            'adaptive_endpoint': bridge.adaptive_endpoint,
            'endpoint_tau': bridge.endpoint_tau,
            'endpoint_power': bridge.endpoint_power,
            'ot_ode': bridge.ot_ode,
        }
    )

    orig_in_channels = int(unet.config['in_channels'])
    target_in_channels = 3 + (3 if cond_x1 else 0) + (1 if cond_alpha else 0)
    if orig_in_channels != target_in_channels:
        adapt_unet_in_channels(unet, target_in_channels)

    if gradient_checkpointing:
        unet.enable_gradient_checkpointing()

    if lora_config is None:
        return unet, bridge, i2sb_cfg

    lora_cfg = copy.copy(lora_config)
    modules_to_save = list(lora_cfg.modules_to_save) if lora_cfg.modules_to_save else []
    if orig_in_channels != target_in_channels and 'conv_in' not in modules_to_save:
        modules_to_save.append('conv_in')
    lora_cfg.modules_to_save = modules_to_save or None

    model = get_peft_model(unet, lora_cfg)
    if gradient_checkpointing and 'conv_in' not in modules_to_save:
        unet.conv_in.register_forward_hook(lambda _m, _inp, out: out.requires_grad_(True))
    return model, bridge, i2sb_cfg
