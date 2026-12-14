from pathlib import Path
from typing import Any

import torch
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
from lab.model.i2sb import AlphaAdaptiveBridge
from lab.utils.io import write_json

from .base import BaseTrainer


class AlphaAdaptiveTrainer(BaseTrainer):
    """Trainer for the spatially-varying Alpha-Adaptive Schrödinger Bridge."""

    def __init__(
        self,
        config: DictConfig,
        accelerator: Accelerator,
        dataloaders: dict[str, DataLoader],
        model: nn.Module,
        bridge: AlphaAdaptiveBridge,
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

        self.cond_x1 = bool(i2sb_cfg.get('cond_x1', True))
        self.cond_alpha = bool(i2sb_cfg.get('cond_alpha', True))
        self.clip_denoised = bool(config.model.get('clip_denoised', True))

        self.mask_eps = float(config.model.get('mask_eps', 0.02))
        self.loss_bg_weight = float(config.model.get('loss_bg_weight', 1.0))
        self.loss_wm_weight = float(config.model.get('loss_wm_weight', 4.0))
        self.loss_opaque_weight = float(config.model.get('loss_opaque_weight', 2.0))
        self.loss_x0_l1_weight = float(config.model.get('loss_x0_l1_weight', 0.0))
        self.alpha_jitter = float(config.model.get('alpha_jitter', 0.0))

        self.t_min = int(self.cfg_trainer.t_min)
        self.val_nfe = int(self.cfg_trainer.val_nfe)

    def _get_train_alpha(self, alpha: torch.Tensor) -> torch.Tensor:
        if self.alpha_jitter <= 0.0:
            return alpha
        noisy = (alpha + self.alpha_jitter * torch.randn_like(alpha)).clamp(0.0, 1.0)
        return torch.where(alpha > self.mask_eps, noisy, alpha)

    def _alpha_loss_weight(self, alpha: torch.Tensor) -> torch.Tensor:
        wm_mask = (alpha > self.mask_eps).float()
        return (
            self.loss_bg_weight
            + self.loss_wm_weight * wm_mask
            + self.loss_opaque_weight * alpha.square()
        )

    def _train_forward(self, batch: dict[str, Any]) -> dict[str, Any]:
        x0 = batch['clean']
        corrupted = batch['corrupted']
        gt_alpha = batch['alpha']
        alpha = self._get_train_alpha(gt_alpha)

        x1 = self.bridge.prepare_endpoint(corrupted, alpha)
        step_t = torch.randint(
            low=self.t_min,
            high=self.bridge.num_timesteps,
            size=(x0.shape[0],),
            device=self.device,
        )
        xt = self.bridge.q_sample_adaptive(step_t, x0, x1, alpha)
        target = self.bridge.compute_label(step_t, x0, xt)
        model_in = self.bridge.build_model_input(
            xt, corrupted, alpha, cond_x1=self.cond_x1, cond_alpha=self.cond_alpha
        )
        timesteps = self.bridge.noise_levels[step_t]
        weight = self._alpha_loss_weight(gt_alpha)
        gate = self.bridge.output_gate(alpha)
        if gate is not None and self.bridge.gate_min == 0.0:
            weight = weight * (gate > 0.0).float()

        with self.autocast():
            pred = self.model(model_in, timesteps).sample
            pred_f = pred.float()
            if gate is not None:
                pred_f = pred_f * gate
            sq_err = (pred_f - target.float()).square()
            denom = (weight.sum() * sq_err.shape[1]).clamp_min(1e-6)
            loss = (sq_err * weight).sum() / denom
            if self.loss_x0_l1_weight > 0.0:
                pred_x0 = self.bridge.predict_x0(step_t, xt.float(), pred_f, clip_denoised=False)
                l1_err = (pred_x0 - x0.float()).abs()
                loss = loss + self.loss_x0_l1_weight * ((l1_err * weight).sum() / denom)
        return {'loss': loss}

    def _eval_forward(self, batch: dict[str, Any]) -> dict[str, Any]:
        x0 = batch['clean']
        corrupted = batch['corrupted']
        alpha = batch['alpha']
        restored = self.bridge.sample_adaptive(
            unet=self.unwrap_model(),
            corrupted=corrupted,
            alpha=alpha,
            nfe=self.val_nfe,
            cond_x1=self.cond_x1,
            cond_alpha=self.cond_alpha,
            clip_denoised=self.clip_denoised,
            autocast_fn=self.autocast,
        )
        return {'x0': x0, 'x1': corrupted, 'restored': restored}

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
                f'{Path(str(names[idx])).stem} | J / restored / x0'
                if names is not None
                else 'J | restored | x0',
            )
            for idx in range(num_images)
        ]
        grid = make_grid(tiles, nrow=2, padding=4, pad_value=255)
        self.writer.add_image('predictions', grid.permute(1, 2, 0).numpy())

    def _save_extra_checkpoint_files(self, save_dir: Path) -> None:
        write_json(self.i2sb_cfg, save_dir / 'i2sb_config.json')
