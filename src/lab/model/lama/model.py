from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from lab.utils.io import get_root

from ..base import BaseModel
from .ffc import FFCResNetGenerator


class LaMa(BaseModel):
    """
    Big-LaMa inpainting model adapted to the alpha-bridge tensor conventions.

    Forward contract:
        corrupted : (B, 3, H, W) in [0, 1] (H, W divisible by 8)
        mask      : (B, 1, H, W) binary {0, 1}, where 1 marks pixels to inpaint

    Output:
        restored : (B, 3, H, W) in [0, 1] — `mask * generator_output + (1 - mask) * corrupted`
    """

    def __init__(
        self,
        checkpoint_path: str | Path | None = None,
        mask_dilate: int = 0,
        freeze: bool = False,
    ) -> None:
        super().__init__()
        self.mask_dilate = mask_dilate
        self.generator = FFCResNetGenerator()

        if checkpoint_path is not None:
            self.load_pretrained(checkpoint_path)

        if freeze:
            for p in self.parameters():
                p.requires_grad_(False)

    def load_pretrained(self, path: str | Path) -> None:
        """Load generator weights from a `.safetensors` file."""
        resolved = get_root() / path
        if not resolved.is_file():
            raise FileNotFoundError(f'LaMa checkpoint not found: {resolved}')

        state_dict = load_file(str(resolved), device='cpu')
        self.generator.load_state_dict(state_dict, strict=True)

    def _prepare_mask(self, mask: torch.Tensor) -> torch.Tensor:
        if mask.ndim == 3:
            mask = mask.unsqueeze(1)
        mask = mask.float()
        if self.mask_dilate > 0:
            r = self.mask_dilate
            mask = F.max_pool2d(mask, kernel_size=2 * r + 1, stride=1, padding=r)
        return mask

    def inpaint(
        self,
        image: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Run Big-LaMa.

        The generated pixels are used only inside the mask, the rest is kept from `image`.

        Parameters
        ----------
        image : torch.Tensor
            RGB image tensor of shape (B, 3, H, W) in [0, 1] (H, W divisible by 8).
        mask : torch.Tensor
            Binary mask of shape (B, 1, H, W) or (B, H, W), where 1 marks pixels to inpaint.

        Returns
        -------
        torch.Tensor
            Inpainted image of shape (B, 3, H, W) in [0, 1].
        """
        mask_proc = self._prepare_mask(mask).to(device=image.device, dtype=image.dtype)
        masked_image = image * (1.0 - mask_proc)
        model_input = torch.cat((masked_image, mask_proc), dim=1)

        predicted = self.generator(model_input)
        return mask_proc * predicted + (1.0 - mask_proc) * image

    def forward(
        self,
        corrupted: torch.Tensor,
        mask: torch.Tensor,
        **kwargs,
    ) -> dict[str, torch.Tensor]:
        return {'restored': self.inpaint(corrupted, mask)}
