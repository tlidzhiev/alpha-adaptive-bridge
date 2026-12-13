from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from accelerate import Accelerator
from omegaconf import DictConfig
from torch import nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.data import DataLoader
from torchvision.utils import make_grid

from lab.logger.base import BaseWriter
from lab.logger.image import caption_image
from lab.metrics.base import BaseMetric, PerImageMetric
from lab.model.i2sb import I2SBBridge
from lab.utils.io import write_json

from .base import BaseTrainer


class I2SBTrainer(BaseTrainer):
    """Trainer for I2SB image-to-image Schrödinger Bridge models."""

    def __init__(
        self,
        config: DictConfig,
        accelerator: Accelerator,
        dataloaders: dict[str, DataLoader],
        model: nn.Module,
        bridge: I2SBBridge,
        i2sb_cfg: dict[str, Any],
        optimizer: Optimizer,
        lr_scheduler: LRScheduler,
        metrics: dict[str, list[BaseMetric]],
        batch_transforms: dict[str, dict[str, nn.Sequential]],
        writer: BaseWriter | None = None,
    ) -> None:
        super().__init__(
            config=config,
            accelerator=accelerator,
            dataloaders=dataloaders,
            model=model,
            optimizers={'default': optimizer},
            lr_schedulers={'default': lr_scheduler},
            metrics=dict(metrics),
            batch_transforms=batch_transforms,
            writer=writer,
        )
        self.bridge = bridge
        self.i2sb_cfg = i2sb_cfg

        self.cond_x1 = bool(i2sb_cfg['cond_x1'])
        self.clip_denoised = bool(config.model.get('clip_denoised', True))
        self.use_mask = bool(config.model.get('use_mask', False))

        self.t_min = int(self.cfg_trainer.t_min)
        self.val_nfe = int(self.cfg_trainer.val_nfe)

    def prepare_batch(self, batch: dict[str, Any], is_train: bool) -> dict[str, Any]:
        raw_alpha = batch.get('alpha')
        batch = super().prepare_batch(batch, is_train=is_train)
        if 'alpha' in batch and raw_alpha is not None:
            batch['mask'] = batch['alpha']
            batch['alpha'] = raw_alpha
        return batch

    def _prepare_corrupted(self, batch: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor | None]:
        x1 = batch['corrupted']
        if not self.use_mask:
            return x1, None
        mask = batch['mask']
        return x1 * (1.0 - mask) + mask * torch.randn_like(x1), mask

    def _train_forward(self, batch: dict[str, Any]) -> dict[str, Any]:
        x0 = batch['clean']
        x1, mask = self._prepare_corrupted(batch)
        step_t = torch.randint(
            low=self.t_min,
            high=self.bridge.num_timesteps,
            size=(x0.shape[0],),
            device=self.device,
        )
        xt = self.bridge.q_sample(step_t, x0, x1)
        if mask is not None:
            xt = (1.0 - mask) * x1 + mask * xt
        target = self.bridge.compute_label(step_t, x0, xt)
        model_in = torch.cat([xt, x1], dim=1) if self.cond_x1 else xt
        timesteps = self.bridge.noise_levels[step_t]
        with self.autocast():
            pred = self.model(model_in, timesteps).sample
            if mask is not None:
                sq_err = (pred.float() - target.float()).square() * mask
                denom = (mask.sum() * pred.shape[1]).clamp_min(1.0)
                loss = sq_err.sum() / denom
            else:
                loss = F.mse_loss(pred.float(), target.float())
        return {'loss': loss}

    def _eval_forward(self, batch: dict[str, Any]) -> dict[str, Any]:
        x0 = batch['clean']
        x1, mask = self._prepare_corrupted(batch)
        restored = self.bridge.sample(
            unet=self.unwrap_model(),
            x1=x1,
            nfe=self.val_nfe,
            cond_x1=self.cond_x1,
            clip_denoised=self.clip_denoised,
            mask=mask,
            autocast_fn=self.autocast,
        )
        return {'x0': x0, 'x1': x1, 'restored': restored}

    def process_batch(self, batch: dict[str, Any], part: str) -> dict[str, Any]:
        is_train = part == 'train'
        metric_tracker = self.train_metric_tracker if is_train else self.eval_metric_tracker
        batch = self.prepare_batch(batch, is_train=is_train)

        if is_train:
            batch.update(self._train_forward(batch))
            metric_tracker.update('loss', batch['loss'].detach())
        else:
            batch.update(self._eval_forward(batch))

        for met in self.metrics['train' if is_train else 'inference']:
            if isinstance(met, PerImageMetric):
                values = met.per_image(**batch)
                valid = values[~values.isnan()]
                if valid.numel() > 0:
                    metric_tracker.update(met.name, valid.mean().detach(), n=valid.numel())
            else:
                val = met(**batch)
                metric_tracker.update(
                    met.name,
                    val.detach() if isinstance(val, torch.Tensor) else val,
                )
        return batch

    @torch.no_grad()
    def _log_batch(self, batch: dict[str, Any], part: str) -> None:
        """Log a grid of `[corrupted, restored, clean]` triplets from the last eval batch."""
        if part == 'train' or self.writer is None or not self.accelerator.is_main_process:
            return
        x1, restored, x0 = batch['x1'], batch['restored'], batch['x0']
        num_images = min(int(self.cfg_trainer.log_images), x1.shape[0])
        if num_images <= 0:
            return

        names = batch.get('name')
        tiles = [
            caption_image(
                torch.cat([x1[idx], restored[idx], x0[idx]], dim=2),
                f'{Path(str(names[idx])).stem} | x1 / restored / x0'
                if names is not None
                else 'x1 | restored | x0',
            )
            for idx in range(num_images)
        ]
        grid = make_grid(tiles, nrow=2, padding=4, pad_value=255)
        self.writer.add_image('predictions', grid.permute(1, 2, 0).numpy())

    def _save_extra_checkpoint_files(self, save_dir: Path) -> None:
        write_json(self.i2sb_cfg, save_dir / 'i2sb_config.json')
