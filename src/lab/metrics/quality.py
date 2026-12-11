"""Per-image qualitative image restoration metrics.

All metrics follow the `PerImageMetric` API (`per_image`, `update`, `compute`, `reset`, `__call__`),
compare `batch['restored']` with `batch['clean']` (RGB in `[0, 1]`):

- `ImagePSNR`  — PSNR (dB) over `'all'`, `'watermark'`, or `'background'` pixels
- `ImageMAE`   — MAE over `'all'`, `'watermark'`, or `'background'` pixels
- `ImageRMSE`  — RMSE over `'all'`, `'watermark'`, or `'background'` pixels
- `ImageSSIM`  — SSIM over `'all'`, `'watermark'`, or `'background'` pixels
- `ImageLPIPS` — full-image LPIPS (`'alex'`, `'vgg'`, or `'squeeze'`)
"""

from typing import Literal

import torch
import torch.nn.functional as F
from torchmetrics.functional.image import structural_similarity_index_measure
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

from .base import PerImageMetric


def _clamp_pair(restored: torch.Tensor, clean: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the restored and clean images in float32, clamped to [0, 1]."""
    return restored.float().clamp(0.0, 1.0), clean.float().clamp(0.0, 1.0)


class _ImageRegionMetric(PerImageMetric):
    """
    Base class for pixel-wise image restoration metrics computed over a region:

    region='all'        — every pixel;
    region='watermark'  — pixels with GT alpha > eps;
    region='background' — pixels outside the watermark dilated by `band` px.
    Images without pixels in the region are marked as NaN and skipped.
    """

    def __init__(
        self,
        region: Literal['all', 'watermark', 'background'] = 'all',
        eps: float = 0.02,
        band: int = 2,
        name: str | None = None,
    ) -> None:
        if region not in ('all', 'watermark', 'background'):
            raise ValueError(f'Unsupported region: {region!r}')
        self.region: Literal['all', 'watermark', 'background'] = region
        self.eps = eps
        self.band = band
        super().__init__(name=name)

    def _masked_mean(self, err: torch.Tensor, alpha: torch.Tensor | None) -> torch.Tensor:
        """Mean of the (B, C, H, W) map over the region, per image: (B,)."""
        if self.region == 'all':
            return err.flatten(1).mean(1)

        assert alpha is not None, f"region='{self.region}' needs 'alpha' in the batch"
        if alpha.ndim == 3:
            alpha = alpha.unsqueeze(1)
        mask = (alpha.float() > self.eps).float()  # (B, 1, H, W)
        if self.region == 'background':
            mask = 1.0 - F.max_pool2d(mask, 2 * self.band + 1, stride=1, padding=self.band)
        area = mask.flatten(1).sum(1)
        values = (err * mask).flatten(1).sum(1) / (area * err.shape[1]).clamp_min(1.0)
        return torch.where(area > 0, values, torch.nan)


class ImagePSNR(_ImageRegionMetric):
    """PSNR (dB) between the restored and clean images in `region`."""

    def per_image(
        self,
        restored: torch.Tensor,
        clean: torch.Tensor,
        alpha: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        pred, target = _clamp_pair(restored, clean)
        mse = self._masked_mean((pred - target).square(), alpha)
        return -10.0 * torch.log10(mse.clamp_min(1e-10))


class ImageMAE(_ImageRegionMetric):
    """MAE between the restored and clean images in `region`."""

    def per_image(
        self,
        restored: torch.Tensor,
        clean: torch.Tensor,
        alpha: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        pred, target = _clamp_pair(restored, clean)
        return self._masked_mean((pred - target).abs(), alpha)


class ImageRMSE(_ImageRegionMetric):
    """RMSE between the restored and clean images in `region`."""

    def per_image(
        self,
        restored: torch.Tensor,
        clean: torch.Tensor,
        alpha: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        pred, target = _clamp_pair(restored, clean)
        mse = self._masked_mean((pred - target).square(), alpha)
        return mse.sqrt()


class ImageSSIM(_ImageRegionMetric):
    """SSIM between the restored and clean images in `region`."""

    def per_image(
        self,
        restored: torch.Tensor,
        clean: torch.Tensor,
        alpha: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        pred, target = _clamp_pair(restored, clean)
        if self.region == 'all':
            ssim = structural_similarity_index_measure(
                pred, target, data_range=1.0, reduction='none'
            )
            assert isinstance(ssim, torch.Tensor)
            return ssim.reshape(-1)

        res = structural_similarity_index_measure(
            pred, target, data_range=1.0, reduction='none', return_full_image=True
        )
        assert isinstance(res, tuple)
        _, ssim_map = res
        return self._masked_mean(ssim_map, alpha)


class ImageLPIPS(PerImageMetric):
    """Full-image LPIPS perceptual distance between the restored and clean images."""

    def __init__(
        self,
        net_type: Literal['alex', 'vgg', 'squeeze'] = 'alex',
        device: str = 'auto',
        name: str | None = None,
    ) -> None:
        if net_type not in ('alex', 'vgg', 'squeeze'):
            raise ValueError(f'Unsupported LPIPS net_type: {net_type!r}')
        if device == 'auto':
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.net_type: Literal['alex', 'vgg', 'squeeze'] = net_type
        self.device = torch.device(device)
        self._lpips = (
            LearnedPerceptualImagePatchSimilarity(
                net_type=net_type, reduction='none', normalize=True
            )
            .to(self.device)
            .eval()
        )
        super().__init__(name=name)

    def per_image(self, restored: torch.Tensor, clean: torch.Tensor, **kwargs) -> torch.Tensor:
        pred, target = _clamp_pair(restored.to(self.device), clean.to(self.device))
        self._lpips.reset()
        self._lpips.update(pred, target)
        return self._lpips.compute().reshape(-1)
