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
from typing import Any, Literal

import numpy as np
import torch
import torch.nn.functional as F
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

BG_GATE_MODES = ('none', 'mask', 'alpha')
BgGateMode = Literal['none', 'mask', 'alpha']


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
        mask_cond_x1: bool = False,
        bg_gate: BgGateMode = 'none',
        gate_eps: float = 0.02,
        gate_dilate: int = 0,
        opaque_dilate: int = 0,
        opaque_dilate_tau: float = 0.5,
        gate_min: float = 0.0,
        sample_ot_ode: bool = False,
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
        if bg_gate not in BG_GATE_MODES:
            raise ValueError(f'bg_gate must be one of {BG_GATE_MODES}, got {bg_gate!r}.')
        if not 0.0 <= gate_eps < 1.0:
            raise ValueError(f'gate_eps must be in [0, 1), got {gate_eps}.')
        if gate_dilate < 0:
            raise ValueError(f'gate_dilate must be non-negative, got {gate_dilate}.')
        if opaque_dilate < 0:
            raise ValueError(f'opaque_dilate must be non-negative, got {opaque_dilate}.')
        if not 0.0 <= opaque_dilate_tau < 1.0:
            raise ValueError(f'opaque_dilate_tau must be in [0, 1), got {opaque_dilate_tau}.')
        if not 0.0 <= gate_min <= 1.0:
            raise ValueError(f'gate_min must be in [0, 1], got {gate_min}.')

        self.adaptive_variance = adaptive_variance
        self.variance_gamma = variance_gamma
        self.c_min = c_min
        self.adaptive_endpoint = adaptive_endpoint
        self.endpoint_tau = endpoint_tau
        self.endpoint_power = endpoint_power
        self.mask_cond_x1 = bool(mask_cond_x1)
        self.bg_gate: BgGateMode = bg_gate
        self.gate_eps = float(gate_eps)
        self.gate_dilate = int(gate_dilate)
        self.opaque_dilate = int(opaque_dilate)
        self.opaque_dilate_tau = float(opaque_dilate_tau)
        self.gate_min = float(gate_min)
        self.sample_ot_ode = bool(sample_ot_ode)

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
        mask_cond_x1: bool | None = None,
        bg_gate: BgGateMode | None = None,
        gate_eps: float | None = None,
        gate_dilate: int | None = None,
        opaque_dilate: int | None = None,
        opaque_dilate_tau: float | None = None,
        gate_min: float | None = None,
        sample_ot_ode: bool | None = None,
        ot_ode: bool | None = None,
    ) -> AlphaAdaptiveBridge:
        """Construct an `AlphaAdaptiveBridge` from `i2sb_config.json` with optional overrides."""
        resolved_bg_gate = i2sb_cfg.get('bg_gate', 'none') if bg_gate is None else bg_gate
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
            mask_cond_x1=(
                bool(i2sb_cfg.get('mask_cond_x1', False))
                if mask_cond_x1 is None
                else bool(mask_cond_x1)
            ),
            bg_gate=resolved_bg_gate,
            gate_eps=(
                float(i2sb_cfg.get('gate_eps', 0.02)) if gate_eps is None else float(gate_eps)
            ),
            gate_dilate=(
                int(i2sb_cfg.get('gate_dilate', 0)) if gate_dilate is None else int(gate_dilate)
            ),
            opaque_dilate=(
                int(i2sb_cfg.get('opaque_dilate', 0))
                if opaque_dilate is None
                else int(opaque_dilate)
            ),
            opaque_dilate_tau=(
                float(i2sb_cfg.get('opaque_dilate_tau', 0.5))
                if opaque_dilate_tau is None
                else float(opaque_dilate_tau)
            ),
            gate_min=(
                float(i2sb_cfg.get('gate_min', 0.0)) if gate_min is None else float(gate_min)
            ),
            sample_ot_ode=(
                bool(i2sb_cfg.get('sample_ot_ode', False))
                if sample_ot_ode is None
                else bool(sample_ot_ode)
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

    def _effective_alpha(self, alpha: torch.Tensor) -> torch.Tensor:
        """Clamp `alpha` to `[0, 1]` and optionally apply morphological max-dilation."""
        alpha_eff = alpha.float().clamp(0.0, 1.0)
        if self.gate_dilate > 0:
            alpha_eff = F.max_pool2d(
                alpha_eff,
                kernel_size=2 * self.gate_dilate + 1,
                stride=1,
                padding=self.gate_dilate,
            )
        return alpha_eff

    def output_gate(self, alpha: torch.Tensor) -> torch.Tensor | None:
        """Per-pixel gate `g(alpha) in [0, 1]` scaling UNet output to preserve clean background.

        - `'none'`: returns `None` (no gating).
        - `'mask'`: binary support `1[alpha_eff > gate_eps]` (clamped below by `gate_min`).
        - `'alpha'`: continuous physics-consistent gate `max(alpha_eff, sqrt(c(alpha_eff)))`
          clamped to `[gate_min, 1]`, matching both the `alpha * (W - X)` signal scale and
          the `sqrt(c(alpha))` bridge noise scale while vanishing at clean background pixels.
        """
        if self.bg_gate == 'none':
            return None
        alpha_eff = self._effective_alpha(alpha)
        if self.bg_gate == 'mask':
            gate = (alpha_eff > self.gate_eps).float()
            if self.opaque_dilate > 0:
                opaque = (alpha.float().clamp(0.0, 1.0) > self.opaque_dilate_tau).float()
                opaque_d = F.max_pool2d(
                    opaque,
                    kernel_size=2 * self.opaque_dilate + 1,
                    stride=1,
                    padding=self.opaque_dilate,
                )
                gate = torch.maximum(gate, opaque_d)
        else:
            c_eff = self.variance_scale(alpha_eff)
            gate = torch.maximum(alpha_eff, c_eff.clamp_min(0.0).sqrt())
        if self.gate_min > 0.0:
            gate = gate.clamp(min=self.gate_min)
        return gate.clamp(0.0, 1.0)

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
        if self.bg_gate != 'none' and self.gate_min == 0.0:
            gate = self.output_gate(alpha)
            assert gate is not None
            xt = torch.where(gate > 0.0, xt, x1.to(dtype=xt.dtype))
        return xt

    def p_posterior_adaptive(
        self,
        prev_step: int,
        step: int,
        x_n: torch.Tensor,
        pred_x0: torch.Tensor,
        alpha: torch.Tensor,
        ot_ode: bool | None = None,
    ) -> torch.Tensor:
        """Sample `x_{prev_step}` from the per-pixel posterior `p(x_prev | x_step, pred_x0, alpha)`."""
        std_n = self.std_fwd[step]
        std_prev = self.std_fwd[prev_step]
        std_delta = torch.sqrt(torch.clamp(std_n**2 - std_prev**2, min=1e-12))
        mu_x0, mu_xn, var = compute_gaussian_product_coef(std_prev, std_delta)
        xt_prev = mu_x0 * pred_x0 + mu_xn * x_n
        use_ot_ode = self.sample_ot_ode if ot_ode is None else ot_ode
        if prev_step > 0 and not use_ot_ode and (self.adaptive_variance or not self.ot_ode):
            c_map = self.variance_scale(alpha).to(dtype=xt_prev.dtype)
            xt_prev = xt_prev + torch.sqrt((c_map * var).clamp_min(0.0)) * torch.randn_like(xt_prev)
        return xt_prev

    def build_model_input(
        self,
        xt: torch.Tensor,
        corrupted: torch.Tensor,
        alpha: torch.Tensor,
        cond_x1: bool = True,
        cond_alpha: bool = True,
    ) -> torch.Tensor:
        """Concatenate `[xt, (cond_corrupted), (2*alpha - 1)]` along the channel dimension.

        When `self.mask_cond_x1` is enabled, `corrupted` is weighted by `1 - phi(alpha)` so
        opaque overlays (`alpha -> 1`) are attenuated to neutral `0` instead of leaking raw
        banner colors/text through `conv_in`.
        """
        parts = [xt]
        if cond_x1:
            if self.mask_cond_x1:
                phi = self.endpoint_mix(alpha).to(dtype=corrupted.dtype)
                parts.append((1.0 - phi) * corrupted)
            else:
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
        sample_ot_ode: bool | None = None,
        autocast_fn: Any = nullcontext,
    ) -> torch.Tensor:
        """Run reverse Alpha-Adaptive Bridge sampling from `corrupted` and `alpha`."""
        steps = np.linspace(0, self.num_timesteps - 1, nfe + 1, dtype=int).tolist()
        xt = self.prepare_endpoint(corrupted, alpha)
        gate = self.output_gate(alpha)
        if gate is not None and self.gate_min == 0.0:
            xt = torch.where(gate > 0.0, xt, corrupted.to(dtype=xt.dtype))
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
            pred_f = pred.float()
            if gate is not None:
                pred_f = pred_f * gate
            pred_x0 = self.predict_x0(step_t, xt, pred_f, clip_denoised=clip_denoised)
            xt = self.p_posterior_adaptive(
                prev_step, step, xt, pred_x0, alpha, ot_ode=sample_ot_ode
            )
            if gate is not None and self.gate_min == 0.0:
                xt = torch.where(gate > 0.0, xt, corrupted.to(dtype=xt.dtype))
        return xt.clamp(-1.0, 1.0)


def build_alpha_adaptive_model(
    checkpoint_path: str | Path,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
    *,
    adaptive_variance: bool | None = None,
    variance_gamma: float | None = None,
    c_min: float | None = None,
    adaptive_endpoint: bool | None = None,
    endpoint_tau: float | None = None,
    endpoint_power: float | None = None,
    mask_cond_x1: bool | None = None,
    bg_gate: BgGateMode | None = None,
    gate_eps: float | None = None,
    gate_dilate: int | None = None,
    opaque_dilate: int | None = None,
    opaque_dilate_tau: float | None = None,
    gate_min: float | None = None,
    sample_ot_ode: bool | None = None,
    ot_ode: bool | None = None,
) -> tuple[UNet2DModel, AlphaAdaptiveBridge, dict[str, Any]]:
    """Load converted diffusers `UNet2DModel`, `AlphaAdaptiveBridge`, and config from `checkpoint_path`."""
    unet, _base_bridge, i2sb_cfg = build_i2sb_model(checkpoint_path, device=device, dtype=dtype)
    bridge = AlphaAdaptiveBridge.from_config(
        i2sb_cfg,
        device=device,
        adaptive_variance=adaptive_variance,
        variance_gamma=variance_gamma,
        c_min=c_min,
        adaptive_endpoint=adaptive_endpoint,
        endpoint_tau=endpoint_tau,
        endpoint_power=endpoint_power,
        mask_cond_x1=mask_cond_x1,
        bg_gate=bg_gate,
        gate_eps=gate_eps,
        gate_dilate=gate_dilate,
        opaque_dilate=opaque_dilate,
        opaque_dilate_tau=opaque_dilate_tau,
        gate_min=gate_min,
        sample_ot_ode=sample_ot_ode,
        ot_ode=ot_ode,
    )
    return unet, bridge, i2sb_cfg


def build_alpha_adaptive_for_training(
    checkpoint_path: str | Path,
    device: torch.device,
    *,
    cond_x1: bool = True,
    cond_alpha: bool = True,
    mask_cond_x1: bool = False,
    adaptive_variance: bool = True,
    variance_gamma: float = 2.0,
    c_min: float = 0.0,
    adaptive_endpoint: bool = True,
    endpoint_tau: float = 0.6,
    endpoint_power: float = 2.0,
    bg_gate: BgGateMode = 'none',
    gate_eps: float = 0.02,
    gate_dilate: int = 0,
    opaque_dilate: int = 0,
    opaque_dilate_tau: float = 0.5,
    gate_min: float = 0.0,
    sample_ot_ode: bool = False,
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
        mask_cond_x1=mask_cond_x1,
        bg_gate=bg_gate,
        gate_eps=gate_eps,
        gate_dilate=gate_dilate,
        opaque_dilate=opaque_dilate,
        opaque_dilate_tau=opaque_dilate_tau,
        gate_min=gate_min,
        sample_ot_ode=sample_ot_ode,
        ot_ode=ot_ode,
    )

    i2sb_cfg.update(
        {
            'bridge_type': 'alpha_adaptive',
            'cond_x1': bool(cond_x1),
            'cond_alpha': bool(cond_alpha),
            'mask_cond_x1': bridge.mask_cond_x1,
            'adaptive_variance': bridge.adaptive_variance,
            'variance_gamma': bridge.variance_gamma,
            'c_min': bridge.c_min,
            'adaptive_endpoint': bridge.adaptive_endpoint,
            'endpoint_tau': bridge.endpoint_tau,
            'endpoint_power': bridge.endpoint_power,
            'bg_gate': bridge.bg_gate,
            'gate_eps': bridge.gate_eps,
            'gate_dilate': bridge.gate_dilate,
            'opaque_dilate': bridge.opaque_dilate,
            'opaque_dilate_tau': bridge.opaque_dilate_tau,
            'gate_min': bridge.gate_min,
            'sample_ot_ode': bridge.sample_ot_ode,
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
