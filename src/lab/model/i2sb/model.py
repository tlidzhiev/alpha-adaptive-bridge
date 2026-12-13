"""I2SB Schrödinger Bridge schedule and reverse inference sampler.

Adapted from the official NVlabs/I2SB implementation (https://github.com/NVlabs/I2SB)
to run inference with a converted diffusers `UNet2DModel`.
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

from lab.utils.io import get_root, read_json


def make_beta_schedule(
    n_timestep: int = 1000,
    linear_start: float = 1e-4,
    linear_end: float = 2e-2,
) -> np.ndarray:
    """Quadratic-spaced symmetric beta schedule adapted from NVlabs/I2SB."""
    half = n_timestep // 2
    betas = (
        torch.linspace(linear_start**0.5, linear_end**0.5, n_timestep, dtype=torch.float64) ** 2
    ).numpy()
    return np.concatenate([betas[:half], np.flip(betas[:half])])


def compute_gaussian_product_coef(
    sigma1: np.ndarray | torch.Tensor,
    sigma2: np.ndarray | torch.Tensor,
) -> tuple[Any, Any, Any]:
    """Compute analytical coefficients and variance for the product of two 1D Gaussians."""
    denom = sigma1**2 + sigma2**2
    coef1 = sigma2**2 / denom
    coef2 = sigma1**2 / denom
    var = (sigma1**2 * sigma2**2) / denom
    return coef1, coef2, var


def _expand_to(tensor: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Unsqueeze a 1D (B,) tensor to broadcast with `target` of shape (B, ...)."""
    return tensor.view(tensor.shape[0], *([1] * (target.ndim - 1)))


class I2SBBridge:
    """Reverse DDPM/ODE bridge sampler adapted from https://github.com/NVlabs/I2SB."""

    def __init__(
        self,
        num_timesteps: int,
        beta_max: float,
        t0: float,
        t1: float,
        ot_ode: bool,
        device: torch.device,
    ) -> None:
        self.num_timesteps = num_timesteps
        self.ot_ode = ot_ode
        self.device = device

        betas = make_beta_schedule(n_timestep=num_timesteps, linear_end=beta_max / num_timesteps)
        std_fwd = np.sqrt(np.cumsum(betas))
        self.std_fwd = torch.tensor(std_fwd, dtype=torch.float32, device=device)
        std_bwd = np.sqrt(np.flip(np.cumsum(np.flip(betas))).copy())
        self.std_bwd = torch.tensor(std_bwd, dtype=torch.float32, device=device)
        self.noise_levels = (
            torch.linspace(t0, t1, num_timesteps, dtype=torch.float32, device=device)
            * num_timesteps
        )

    @classmethod
    def from_config(cls, i2sb_cfg: dict[str, Any], device: torch.device) -> I2SBBridge:
        """Construct an `I2SBBridge` from a converted `i2sb_config.json` dict."""
        return cls(
            num_timesteps=int(i2sb_cfg.get('interval', 1000)),
            beta_max=float(i2sb_cfg.get('beta_max', 0.3)),
            t0=float(i2sb_cfg.get('t0', 1e-4)),
            t1=float(i2sb_cfg.get('T', 1.0)),
            ot_ode=bool(i2sb_cfg.get('ot_ode', False)),
            device=device,
        )

    def q_sample(self, step: torch.Tensor, x0: torch.Tensor, x1: torch.Tensor) -> torch.Tensor:
        """Sample xt from q(xt | x0, x1)."""
        std_fwd = _expand_to(self.std_fwd[step], x0)
        std_bwd = _expand_to(self.std_bwd[step], x0)
        mu_x0, mu_x1, var = compute_gaussian_product_coef(std_fwd, std_bwd)
        xt = mu_x0 * x0 + mu_x1 * x1
        if not self.ot_ode:
            xt = xt + torch.sqrt(var) * torch.randn_like(xt)
        return xt

    def compute_label(self, step: torch.Tensor, x0: torch.Tensor, xt: torch.Tensor) -> torch.Tensor:
        """Ground-truth target matching predict_x0: pred_x0 = xt - std_fwd * net_out."""
        std_fwd = _expand_to(self.std_fwd[step], xt)
        return (xt - x0) / std_fwd

    def predict_x0(
        self,
        step: torch.Tensor,
        xt: torch.Tensor,
        net_out: torch.Tensor,
        clip_denoised: bool = True,
    ) -> torch.Tensor:
        """Recover clean `x0` estimate from network output at `step`."""
        std_fwd = _expand_to(self.std_fwd[step], xt)
        pred_x0 = xt - std_fwd * net_out
        if clip_denoised:
            pred_x0 = pred_x0.clamp(-1.0, 1.0)
        return pred_x0

    def p_posterior(
        self,
        prev_step: int,
        step: int,
        x_n: torch.Tensor,
        pred_x0: torch.Tensor,
    ) -> torch.Tensor:
        """Sample `x_{prev_step}` from posterior `p(x_{prev_step} | x_{step}, pred_x0)`."""
        std_n = self.std_fwd[step]
        std_prev = self.std_fwd[prev_step]
        std_delta = torch.sqrt(torch.clamp(std_n**2 - std_prev**2, min=1e-12))
        mu_x0, mu_xn, var = compute_gaussian_product_coef(std_prev, std_delta)
        xt_prev = mu_x0 * pred_x0 + mu_xn * x_n
        if not self.ot_ode and prev_step > 0:
            xt_prev = xt_prev + torch.sqrt(var) * torch.randn_like(xt_prev)
        return xt_prev

    @torch.no_grad()
    def sample(
        self,
        unet: nn.Module,
        x1: torch.Tensor,
        nfe: int = 20,
        cond_x1: bool = False,
        clip_denoised: bool = True,
        mask: torch.Tensor | None = None,
        autocast_fn: Any = nullcontext,
    ) -> torch.Tensor:
        """Run reverse I2SB sampling from corrupted `x1` to clean `x0`.

        If `mask` is provided (`1` = region to inpaint, `0` = known background),
        known pixels are kept equal to `x1` at every reverse step (matching NVlabs/I2SB).
        """
        steps = np.linspace(0, self.num_timesteps - 1, nfe + 1, dtype=int).tolist()
        xt = x1
        batch_size = x1.shape[0]
        model_dtype = next((p.dtype for p in unet.parameters()), x1.dtype)
        for prev_step, step in zip(reversed(steps[:-1]), reversed(steps[1:]), strict=True):
            step_t = torch.full((batch_size,), step, device=self.device, dtype=torch.long)
            timesteps = self.noise_levels[step_t]
            model_in = torch.cat([xt, x1], dim=1) if cond_x1 else xt
            model_in = model_in.to(dtype=model_dtype)
            with autocast_fn():
                pred = unet(model_in, timesteps).sample
            pred_x0 = self.predict_x0(step_t, xt, pred.float(), clip_denoised=clip_denoised)
            xt = self.p_posterior(prev_step, step, xt, pred_x0)
            if mask is not None:
                xt = (1.0 - mask) * x1 + mask * xt
        return xt.clamp(-1.0, 1.0)


def adapt_unet_in_channels(unet: UNet2DModel, in_channels: int) -> None:
    """Adapt `unet.conv_in` to `in_channels`, preserving existing channel weights."""

    def _as_pair(val: tuple[int, ...] | int) -> tuple[int, int]:
        if isinstance(val, int):
            return (val, val)
        return (int(val[0]), int(val[1]))

    current = int(unet.config['in_channels'])
    if current == in_channels:
        return
    old_conv = unet.conv_in
    padding: str | tuple[int, int] = (
        old_conv.padding if isinstance(old_conv.padding, str) else _as_pair(old_conv.padding)
    )
    new_conv = nn.Conv2d(
        in_channels,
        old_conv.out_channels,
        kernel_size=_as_pair(old_conv.kernel_size),
        stride=_as_pair(old_conv.stride),
        padding=padding,
        dilation=_as_pair(old_conv.dilation),
        groups=old_conv.groups,
        bias=old_conv.bias is not None,
        padding_mode=old_conv.padding_mode,
        device=old_conv.weight.device,
        dtype=old_conv.weight.dtype,
    )
    copy_channels = min(current, in_channels)
    with torch.no_grad():
        new_conv.weight.zero_()
        new_conv.weight[:, :copy_channels].copy_(old_conv.weight[:, :copy_channels])
        if old_conv.bias is not None and new_conv.bias is not None:
            new_conv.bias.copy_(old_conv.bias)
    unet.conv_in = new_conv
    unet.register_to_config(in_channels=in_channels)


def build_i2sb_model(
    checkpoint_path: str | Path,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> tuple[UNet2DModel, I2SBBridge, dict[str, Any]]:
    """Load converted diffusers `UNet2DModel`, `I2SBBridge`, and config from `checkpoint_path`."""
    _checkpoint_path = get_root() / (checkpoint_path)
    i2sb_cfg = read_json(_checkpoint_path / 'i2sb_config.json')
    if not isinstance(i2sb_cfg, dict):
        raise TypeError(f'Expected dict in {_checkpoint_path / "i2sb_config.json"}')

    unet = UNet2DModel.from_pretrained(_checkpoint_path, subfolder='unet', dtype=dtype)
    unet.to(device)
    bridge = I2SBBridge.from_config(i2sb_cfg, device=device)
    return unet, bridge, i2sb_cfg


def build_i2sb_for_training(
    checkpoint_path: str | Path,
    device: torch.device,
    cond_x1: bool | None = None,
    ot_ode: bool | None = None,
    gradient_checkpointing: bool = False,
    lora_config: LoraConfig | None = None,
) -> tuple[UNet2DModel | PeftModel, I2SBBridge, dict[str, Any]]:
    """Build an I2SB UNet + bridge configured for full or LoRA fine-tuning."""
    unet, bridge, i2sb_cfg = build_i2sb_model(checkpoint_path, device=device, dtype=torch.float32)
    orig_in_channels = int(unet.config['in_channels'])
    effective_cond_x1 = (
        bool(cond_x1) if cond_x1 is not None else bool(i2sb_cfg.get('cond_x1', False))
    )
    i2sb_cfg['cond_x1'] = effective_cond_x1

    if ot_ode is not None:
        i2sb_cfg['ot_ode'] = bool(ot_ode)
        bridge.ot_ode = bool(ot_ode)

    target_in_channels = 6 if effective_cond_x1 else 3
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
        # Ensure checkpointed blocks still receive grad-enabled activations when conv_in is frozen.
        unet.conv_in.register_forward_hook(lambda _m, _inp, out: out.requires_grad_(True))
    return model, bridge, i2sb_cfg
