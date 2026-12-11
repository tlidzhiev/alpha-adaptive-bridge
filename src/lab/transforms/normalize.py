import torch
from torch import nn


class NormalizeImage(nn.Module):
    """
    Normalize an RGB image from `input_range` with per-channel `mean` and `std`.

    The image is first mapped to [0, 1], then standardized.

    Parameters
    ----------
    mean : list[float] | tuple[float, ...]
        Per-channel mean of the RGB image, in [0, 1] scale.
    std : list[float] | tuple[float, ...]
        Per-channel std of the RGB image, in [0, 1] scale.
    input_range : tuple[float, float], optional
        Expected `(min, max)` range of the input tensor, e.g. `(0.0, 1.0)` or `(-1.0, 1.0)`.
        Default is `(0.0, 1.0)`.
    """

    def __init__(
        self,
        mean: list[float] | tuple[float, ...],
        std: list[float] | tuple[float, ...],
        input_range: tuple[float, float] = (0.0, 1.0),
    ) -> None:
        super().__init__()
        low, high = input_range
        if low >= high:
            raise ValueError(f'input_range must satisfy low < high, got {input_range}.')

        scale = high - low
        eff_mean = torch.tensor(list(mean), dtype=torch.float32) * scale + low
        eff_std = torch.tensor(list(std), dtype=torch.float32) * scale

        self.register_buffer('mean', eff_mean.view(1, 3, 1, 1), persistent=False)
        self.register_buffer('std', eff_std.view(1, 3, 1, 1), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, 3, H, W) in `input_range`. Returns the normalized tensor of the same shape."""
        return (x - self.mean) / self.std  # ty:ignore[unsupported-operator]
