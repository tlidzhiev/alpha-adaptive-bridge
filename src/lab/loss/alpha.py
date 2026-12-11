import torch
import torch.nn.functional as F

from .base import BaseLoss


class AlphaHeadLoss(BaseLoss):
    """
    Loss for the alpha head.

        loss = weight_alpha * loss_alpha + weight_W * loss_W + weight_comp * loss_comp

    loss_alpha — weighted asymmetric L1 on alpha: the watermark and a band of edge_radius px
                 around it weigh edge_weight times more; underestimation costs under_weight times
                 more.
    loss_W     — L1 on the watermark color, only where alpha > w_alpha_min, weighted by alpha
                 (W is undefined where alpha == 0, and an error in W changes the image by
                 alpha * |dW|).
    loss_comp  — compositional L1 (as in Deep Image Matting): the clean image composited with the
                 predicted alpha and W vs. the same composite with GT ones, J = (1 - a) * X + a * W.
                 The error is (a_hat - a) * (W_hat - X) + a * (W_hat - W), so an alpha error costs
                 as much as it is visible: little on a watermark of the background color, a lot
                 on a contrasting one. Uses the GT composite instead of `corrupted`, because the
                 latter is degraded (JPEG, blur, noise) after compositing. Same spatial weights as
                 loss_alpha.
    """

    def __init__(
        self,
        weight_alpha: float = 1.0,
        weight_W: float = 0.5,
        edge_weight: float = 3.0,
        edge_radius: int = 2,
        under_weight: float = 1.5,
        eps: float = 0.02,
        w_alpha_min: float = 0.05,
        weight_comp: float = 1.0,
    ) -> None:
        super().__init__()
        self.loss_names = ['loss', 'loss_alpha', 'loss_W', 'loss_comp']
        self.weight_alpha, self.weight_W = weight_alpha, weight_W
        self.edge_weight, self.edge_radius = edge_weight, edge_radius
        self.under_weight, self.eps = under_weight, eps
        self.w_alpha_min = w_alpha_min
        self.weight_comp = weight_comp

    def forward(
        self,
        alpha: torch.Tensor,
        watermark: torch.Tensor,
        alpha_hat: torch.Tensor,
        watermark_hat: torch.Tensor,
        clean: torch.Tensor | None = None,
        **kwargs,
    ) -> dict[str, torch.Tensor]:
        """
        alpha, alpha_hat         : (B, 1, H, W) in [0, 1].
        watermark, watermark_hat : (B, 3, H, W) in [-1, 1].
        clean                    : (B, 3, H, W) in [-1, 1]; required if weight_comp > 0.
        """
        alpha, alpha_hat = alpha.float(), alpha_hat.float()
        W, W_hat = watermark.float(), watermark_hat.float()

        # 1) Weighted asymmetric L1 on alpha
        r = self.edge_radius
        near = F.max_pool2d((alpha > self.eps).float(), 2 * r + 1, stride=1, padding=r)
        weight = 1 + (self.edge_weight - 1) * near
        diff = alpha_hat - alpha
        l1 = torch.where(diff < 0, self.under_weight * diff.abs(), diff.abs())
        loss_alpha = (weight * l1).sum() / weight.sum()

        # 2) L1 on W: only on the watermark, weighted by alpha
        w_mask = alpha * (alpha > self.w_alpha_min).float()
        loss_W = (w_mask * (W_hat - W).abs().mean(1, keepdim=True)).sum() / (w_mask.sum() + 1e-6)

        # 3) Compositional L1: composite the clean image with predicted vs. GT alpha and W
        if self.weight_comp > 0:
            if clean is None:
                raise ValueError("weight_comp > 0 needs 'clean' in the batch (dataset columns).")
            X = clean.float()
            comp_hat = (1 - alpha_hat) * X + alpha_hat * W_hat
            comp = (1 - alpha) * X + alpha * W
            l1_comp = (comp_hat - comp).abs().mean(1, keepdim=True)
            loss_comp = (weight * l1_comp).sum() / weight.sum()
        else:
            loss_comp = torch.zeros((), device=alpha.device)

        loss = (
            self.weight_alpha * loss_alpha + self.weight_W * loss_W + self.weight_comp * loss_comp
        )
        return {'loss': loss, 'loss_alpha': loss_alpha, 'loss_W': loss_W, 'loss_comp': loss_comp}
