import torch
from torch import nn


class UInt8ToSigned(nn.Module):
    """Map a uint8 image in [0, 255] to float in [-1, 1]."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, C, H, W) uint8. Returns float32 of the same shape."""
        return x.float() / 127.5 - 1.0


class UInt8ToUnit(nn.Module):
    """Map a uint8 map in [0, 255] to float in [0, 1]."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, C, H, W) uint8. Returns float32 of the same shape."""
        return x.float() / 255.0


class UInt8ToMask(nn.Module):
    """Map a uint8 alpha in [0, 255] to a binary {0, 1} float mask: alpha / 255 > threshold."""

    def __init__(self, threshold: float = 0.02) -> None:
        super().__init__()
        self.threshold = threshold

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, C, H, W) uint8. Returns float32 of the same shape."""
        return (x.float() / 255.0 > self.threshold).float()
