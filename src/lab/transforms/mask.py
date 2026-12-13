import torch
import torch.nn.functional as F
from torch import nn


class AlphaToFloat(nn.Module):
    """Convert an alpha tensor (`uint8 [0, 255]` or `float [0, 1]`) to `(B, 1, H, W)` float32 in `[0, 1]`."""

    def forward(self, alpha: torch.Tensor) -> torch.Tensor:
        if alpha.ndim == 3:
            alpha = alpha.unsqueeze(1)
        if not alpha.is_floating_point():
            return alpha.float().div(255.0).clamp(0.0, 1.0)
        return alpha.float().clamp(0.0, 1.0)


class AlphaToMask(nn.Module):
    """Convert an alpha tensor (`uint8 [0, 255]` or `float [0, 1]`) to `(B, 1, H, W)` binary mask."""

    def __init__(self, eps: float = 0.02, dilate: int = 0) -> None:
        super().__init__()
        self.eps = eps
        self.dilate = dilate

    def forward(self, alpha: torch.Tensor) -> torch.Tensor:
        if alpha.ndim == 3:
            alpha = alpha.unsqueeze(1)
        alpha_01 = alpha.float().div(255.0) if not alpha.is_floating_point() else alpha.float()
        mask = (alpha_01 > self.eps).float()
        if self.dilate > 0:
            mask = F.max_pool2d(
                mask,
                kernel_size=2 * self.dilate + 1,
                stride=1,
                padding=self.dilate,
            )
        return mask
