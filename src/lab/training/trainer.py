from typing import Any

import torch
from torchvision.utils import make_grid

from .base import BaseTrainer


class Trainer(BaseTrainer):
    """
    Trainer for the alpha head (watermark alpha and color prediction).
    """

    def process_batch(self, batch: dict[str, Any], part: str) -> dict[str, Any]:
        """
        Run a batch through the model, compute loss and metrics, and backpropagate the loss.
        """
        is_train = part == 'train'
        metric_tracker = self.train_metric_tracker if is_train else self.eval_metric_tracker

        batch = self.prepare_batch(batch, is_train=is_train)

        with self.autocast():
            outputs = self.model(**batch)
            batch.update(outputs)

            all_losses = self.criterion(**batch)
            batch.update(all_losses)

        if is_train:
            self.backward(batch['loss'])  # Sum of all losses is always called loss

        # Update metrics for each loss (in case of multiple losses)
        for loss_name in self.criterion.loss_names:
            metric_tracker.update(loss_name, batch[loss_name].detach())

        for met in self.metrics['train' if is_train else 'inference']:
            if is_train:
                metric_tracker.update(met.name, met(**batch))
            else:
                # Accumulated over the whole partition, computed in '_evaluate_part'
                met.update(**batch)

        return batch

    @torch.no_grad()
    def _log_batch(self, batch: dict[str, Any], part: str) -> None:
        """
        Log a grid with one row per image:
        corrupted | alpha | alpha_hat | alpha * W | alpha_hat * W_hat.

        W is shown premultiplied by alpha because it is undefined where alpha == 0.
        """
        n = min(self.cfg_trainer.log_images, len(batch['corrupted']))

        def to_unit(x: torch.Tensor) -> torch.Tensor:  # [-1, 1] -> [0, 1]
            return (x[:n].detach().float().cpu() + 1) / 2

        def gray(x: torch.Tensor) -> torch.Tensor:  # (n, 1, H, W) -> (n, 3, H, W)
            return x[:n].detach().float().cpu().expand(-1, 3, -1, -1)

        alpha_gt, alpha_hat = gray(batch['alpha']), gray(batch['alpha_hat'])
        columns = [
            to_unit(batch['corrupted']),
            alpha_gt,
            alpha_hat,
            alpha_gt * to_unit(batch['watermark']),
            alpha_hat * to_unit(batch['watermark_hat']),
        ]
        # (n, 5, 3, H, W) -> (n * 5, 3, H, W), row-major: one sample per row
        tiles = torch.stack(columns, dim=1).flatten(0, 1).clamp(0, 1)
        grid = make_grid(tiles, nrow=len(columns), padding=2, pad_value=1.0)
        image = (grid.permute(1, 2, 0) * 255).round().to(torch.uint8).numpy()
        self.writer.add_image('predictions', image)
