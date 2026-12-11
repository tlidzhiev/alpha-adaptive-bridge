"""Big-LaMa Fast Fourier Convolution (FFC) ResNet generator (Suvorov et al., 2021).

Hardcoded to the official `big-lama` architecture (4 -> 3 channels, ngf=64, 3 downsampling stages,
18 FFC ResNet blocks with ratio_g=0.75, LFU disabled, sigmoid output). Module and parameter names
match `saicinpainting.training.modules.ffc.FFCResNetGenerator` in https://github.com/advimman/lama
so `checkpoints/big-lama/model.safetensors` loads with `strict=True`.
"""

import torch
from torch import nn

type OptionalTensor = torch.Tensor | None
type FFCTensor = tuple[OptionalTensor, OptionalTensor]


def _add_optional(a: OptionalTensor, b: OptionalTensor) -> OptionalTensor:
    if a is None:
        return b
    if b is None:
        return a
    return a + b


class FourierUnit(nn.Module):
    """2D real FFT -> 1x1 conv + BN + ReLU in frequency domain -> inverse real FFT."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv_layer = nn.Conv2d(channels * 2, channels * 2, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(channels * 2)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch = x.shape[0]
        orig_dtype = x.dtype

        # FFT ops do not support bfloat16 and lose precision in float16; run FFT in float32.
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            x_fp32 = x.float()
            ffted = torch.fft.rfftn(x_fp32, dim=(-2, -1), norm='ortho')
            ffted = torch.stack((ffted.real, ffted.imag), dim=-1)
            ffted = ffted.permute(0, 1, 4, 2, 3).contiguous()  # (B, C, 2, H, W//2+1)
            ffted = ffted.view((batch, -1) + ffted.size()[3:])

            ffted = self.conv_layer(ffted.to(self.conv_layer.weight.dtype))
            ffted = self.relu(self.bn(ffted)).float()

            ffted = (
                ffted.view((batch, -1, 2) + ffted.size()[2:]).permute(0, 1, 3, 4, 2).contiguous()
            )
            ffted_complex = torch.complex(ffted[..., 0], ffted[..., 1])
            output = torch.fft.irfftn(
                ffted_complex,
                s=x_fp32.shape[-2:],
                dim=(-2, -1),
                norm='ortho',
            )

        return output.to(orig_dtype)


class SpectralTransform(nn.Module):
    """Global-to-global FFC branch: channel squeeze -> FourierUnit -> residual -> expand."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        mid = out_channels // 2
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, mid, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid),
            nn.ReLU(inplace=True),
        )
        self.fu = FourierUnit(mid)
        self.conv2 = nn.Conv2d(mid, out_channels, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        return self.conv2(x + self.fu(x))


class FFC(nn.Module):
    """Fast Fourier Convolution layer splitting features into local and global branches."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        ratio_gin: float,
        ratio_gout: float,
        stride: int = 1,
        padding: int = 0,
    ) -> None:
        super().__init__()
        in_cg = int(in_channels * ratio_gin)
        in_cl = in_channels - in_cg
        out_cg = int(out_channels * ratio_gout)
        out_cl = out_channels - out_cg

        self.in_cl = in_cl
        self.in_cg = in_cg
        self.out_cl = out_cl
        self.out_cg = out_cg

        self.convl2l: nn.Module = (
            nn.Identity()
            if in_cl == 0 or out_cl == 0
            else nn.Conv2d(
                in_cl, out_cl, kernel_size, stride, padding, bias=False, padding_mode='reflect'
            )
        )
        self.convl2g: nn.Module = (
            nn.Identity()
            if in_cl == 0 or out_cg == 0
            else nn.Conv2d(
                in_cl, out_cg, kernel_size, stride, padding, bias=False, padding_mode='reflect'
            )
        )
        self.convg2l: nn.Module = (
            nn.Identity()
            if in_cg == 0 or out_cl == 0
            else nn.Conv2d(
                in_cg, out_cl, kernel_size, stride, padding, bias=False, padding_mode='reflect'
            )
        )
        self.convg2g: nn.Module = (
            nn.Identity() if in_cg == 0 or out_cg == 0 else SpectralTransform(in_cg, out_cg)
        )

    def forward(self, x: torch.Tensor | FFCTensor) -> FFCTensor:
        x_l, x_g = x if isinstance(x, tuple) else (x, None)

        out_xl: OptionalTensor = None
        if self.out_cl > 0:
            l2l = self.convl2l(x_l) if x_l is not None and self.in_cl > 0 else None
            g2l = self.convg2l(x_g) if x_g is not None and self.in_cg > 0 else None
            out_xl = _add_optional(l2l, g2l)

        out_xg: OptionalTensor = None
        if self.out_cg > 0:
            l2g = self.convl2g(x_l) if x_l is not None and self.in_cl > 0 else None
            g2g = self.convg2g(x_g) if x_g is not None and self.in_cg > 0 else None
            out_xg = _add_optional(l2g, g2g)

        return out_xl, out_xg


class FFC_BN_ACT(nn.Module):
    """FFC followed by per-branch BatchNorm2d and ReLU."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        ratio_gin: float,
        ratio_gout: float,
        stride: int = 1,
        padding: int = 0,
    ) -> None:
        super().__init__()
        self.ffc = FFC(
            in_channels,
            out_channels,
            kernel_size,
            ratio_gin,
            ratio_gout,
            stride=stride,
            padding=padding,
        )
        global_channels = int(out_channels * ratio_gout)
        local_channels = out_channels - global_channels

        self.bn_l: nn.Module = (
            nn.Identity() if local_channels == 0 else nn.BatchNorm2d(local_channels)
        )
        self.bn_g: nn.Module = (
            nn.Identity() if global_channels == 0 else nn.BatchNorm2d(global_channels)
        )
        self.act_l: nn.Module = nn.Identity() if local_channels == 0 else nn.ReLU(inplace=True)
        self.act_g: nn.Module = nn.Identity() if global_channels == 0 else nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor | FFCTensor) -> FFCTensor:
        x_l, x_g = self.ffc(x)
        if x_l is not None:
            x_l = self.act_l(self.bn_l(x_l))
        if x_g is not None:
            x_g = self.act_g(self.bn_g(x_g))
        return x_l, x_g


class FFCResnetBlock(nn.Module):
    """Residual block of two 3x3 FFC_BN_ACT layers with ratio_g=0.75."""

    def __init__(self, dim: int = 512, ratio_g: float = 0.75) -> None:
        super().__init__()
        self.conv1 = FFC_BN_ACT(
            dim, dim, kernel_size=3, ratio_gin=ratio_g, ratio_gout=ratio_g, padding=1
        )
        self.conv2 = FFC_BN_ACT(
            dim, dim, kernel_size=3, ratio_gin=ratio_g, ratio_gout=ratio_g, padding=1
        )

    def forward(self, x: FFCTensor) -> FFCTensor:
        id_l, id_g = x
        x_l, x_g = self.conv1(x)
        x_l, x_g = self.conv2((x_l, x_g))
        return _add_optional(id_l, x_l), _add_optional(id_g, x_g)


class ConcatTupleLayer(nn.Module):
    """Concatenate the local and global FFC branches back into a single tensor."""

    def forward(self, x: FFCTensor) -> torch.Tensor:
        x_l, x_g = x
        if x_l is None or x_g is None:
            raise RuntimeError('Expected both local and global tensors in ConcatTupleLayer.')
        return torch.cat((x_l, x_g), dim=1)


class FFCResNetGenerator(nn.Module):
    """
    Big-LaMa FFC-ResNet generator.

    Input:  (B, 4, H, W) — masked RGB image in [0, 1] concatenated with 1-channel mask;
            H and W must be divisible by 8.
    Output: (B, 3, H, W) in [0, 1].
    """

    def __init__(self) -> None:
        super().__init__()
        up_act = nn.ReLU(inplace=True)

        layers: list[nn.Module] = [
            nn.ReflectionPad2d(3),
            FFC_BN_ACT(4, 64, kernel_size=7, ratio_gin=0.0, ratio_gout=0.0),
            # Downsample (x8)
            FFC_BN_ACT(64, 128, kernel_size=3, ratio_gin=0.0, ratio_gout=0.0, stride=2, padding=1),
            FFC_BN_ACT(128, 256, kernel_size=3, ratio_gin=0.0, ratio_gout=0.0, stride=2, padding=1),
            FFC_BN_ACT(
                256, 512, kernel_size=3, ratio_gin=0.0, ratio_gout=0.75, stride=2, padding=1
            ),
            # 18 bottleneck FFC ResNet blocks
            *(FFCResnetBlock(512, ratio_g=0.75) for _ in range(18)),
            ConcatTupleLayer(),
            # Upsample (x8)
            nn.ConvTranspose2d(512, 256, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm2d(256),
            up_act,
            nn.ConvTranspose2d(256, 128, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm2d(128),
            up_act,
            nn.ConvTranspose2d(128, 64, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm2d(64),
            up_act,
            nn.ReflectionPad2d(3),
            nn.Conv2d(64, 3, kernel_size=7),
            nn.Sigmoid(),
        ]
        self.model = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)
