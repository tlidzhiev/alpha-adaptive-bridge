from typing import Any

import segmentation_models_pytorch as smp
import torch
from torch import nn

from lab.transforms.normalize import NormalizeImage

from ..base import BaseModel


class AlphaHead(BaseModel):
    """
    U-Net that predicts the watermark opacity alpha and color W from a watermarked image.

    Input:  corrupted (B, 3, H, W) in [-1, 1].
    Output: alpha_hat (B, 1, H, W) in [0, 1],
            watermark_hat (B, 3, H, W) in [-1, 1].
    """

    def __init__(
        self,
        encoder_name: str = 'tu-convnext_tiny.dinov3_lvd1689m',
        pretrained: bool = True,
        alpha_bias_init: float = -2.0,
        encoder_lr_mult: float = 0.1,
        freeze_encoder: bool = False,
        input_mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
        input_std: tuple[float, float, float] = (0.229, 0.224, 0.225),
    ) -> None:
        super().__init__()
        self.encoder_lr_mult = encoder_lr_mult

        # The data comes in [-1, 1]; the pretrained encoder expects input normalized with the
        # statistics of its pretraining (ImageNet for DINOv3 ConvNeXt).
        self.normalize = NormalizeImage(mean=input_mean, std=input_std, input_range=(-1.0, 1.0))

        # timm encoders ('tu-...') enable weights with True, native smp encoders with the string 'imagenet'
        if encoder_name.startswith('tu-'):
            encoder_weights = True if pretrained else None
        else:
            encoder_weights = 'imagenet' if pretrained else None

        self.net = smp.Unet(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=3,
            classes=4,  # alpha (1) + W (3)
            decoder_channels=(256, 128, 64, 32, 16),
            decoder_attention_type='scse',
        )

        # Most pixels are background: start with alpha ≈ sigmoid(-2) ≈ 0.12.
        with torch.no_grad():
            self.net.segmentation_head[0].bias[0].fill_(alpha_bias_init)  # ty:ignore[not-subscriptable]

        if freeze_encoder:
            self.freeze_encoder()

    def encoder_parameters(self) -> list[nn.Parameter]:
        return list(self.net.encoder.parameters())

    def decoder_parameters(self) -> list[nn.Parameter]:
        enc = {id(p) for p in self.encoder_parameters()}
        return [p for p in self.parameters() if id(p) not in enc]

    def freeze_encoder(self) -> None:
        """Phase 1: only the decoder is trained, the encoder keeps its pretrained features."""
        for p in self.encoder_parameters():
            p.requires_grad_(False)

    def unfreeze_encoder(self) -> None:
        """Phase 2: fine-tune the whole network."""
        for p in self.encoder_parameters():
            p.requires_grad_(True)

    def param_groups(self, lr: float, weight_decay: float = 0.0) -> list[dict[str, Any]]:
        """
        Optimizer param groups: the encoder lr is `encoder_lr_mult` times lower.
        No weight decay for biases and norms. Frozen parameters are left out.
        """
        groups = []
        for params, group_lr in (
            (self.decoder_parameters(), lr),
            (self.encoder_parameters(), lr * self.encoder_lr_mult),
        ):
            params = [p for p in params if p.requires_grad]
            decay = [p for p in params if p.ndim > 1]
            no_decay = [p for p in params if p.ndim <= 1]
            for group_params, wd in ((decay, weight_decay), (no_decay, 0.0)):
                if group_params:
                    groups.append({'params': group_params, 'lr': group_lr, 'weight_decay': wd})
        return groups

    def forward(self, corrupted: torch.Tensor, **kwargs) -> dict[str, torch.Tensor]:
        out = self.net(self.normalize(corrupted))
        alpha = torch.sigmoid(out[:, 0:1])
        w = torch.tanh(out[:, 1:4])
        return {'alpha_hat': alpha, 'watermark_hat': w}
