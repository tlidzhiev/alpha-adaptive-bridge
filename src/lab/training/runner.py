"""Base runner providing batch preparation, AMP autocast, model compilation, and unwrapping."""

from __future__ import annotations

import logging
from typing import Any, cast

import torch
from accelerate import Accelerator
from omegaconf import DictConfig
from torch import nn

from lab.metrics.base import BaseMetric

logger = logging.getLogger(__name__)


class BaseRunner:
    """
    Base class of the trainer and the inferencer: a model run on batches on a device.

    Provides the batch preparation, mixed precision, compilation and metric computation
    they share.
    """

    def __init__(
        self,
        accelerator: Accelerator,
        model: nn.Module,
        metrics: dict[str, list[BaseMetric]],
        batch_transforms: dict[str, dict[str, nn.Sequential]],
    ) -> None:
        """
        Parameters
        ----------
        accelerator:
            Hugging Face accelerator.
        model : nn.Module
            PyTorch model.
        metrics : dict[str, list[BaseMetric]]
            Metrics for training ('train') and inference ('inference').
        batch_transforms : dict[str, dict[str, nn.Sequential]]
            Transforms applied to the whole batch, by tensor name.
        """
        self.accelerator = accelerator
        self.device = accelerator.device
        self.model = model
        self.metrics = metrics
        self.batch_transforms = batch_transforms

    def prepare_batch(self, batch: dict[str, Any], is_train: bool) -> dict[str, Any]:
        """
        Move the batch tensors to the device and apply the batch transforms on it ('train'
        or 'inference' ones depending on 'is_train'). Transforming on the device is faster
        than instance transforms, especially on GPU.
        """
        transforms = self.batch_transforms.get('train' if is_train else 'inference')
        if transforms is not None:
            for name, transform in transforms.items():
                if name in batch:
                    batch[name] = transform(batch[name])
        return batch

    def autocast(self) -> Any:
        """
        Autocast context for the forward pass and loss (a no-op without AMP).
        """
        return self.accelerator.autocast()

    def unwrap_model(self) -> nn.Module:
        """Unwrap `Accelerate` (DDP/FSDP) and `torch.compile` (`OptimizedModule`) wrappers."""
        unwrapped = self.accelerator.unwrap_model(self.model)
        return getattr(unwrapped, '_orig_mod', unwrapped)

    def compile_model(self, compile_cfg: DictConfig | dict[str, Any] | None) -> None:
        """Compile `self.model` with `torch.compile` when `compile_cfg` is provided."""
        if compile_cfg is None:
            return

        logger.info(f'Compiling model with options: {compile_cfg}')
        self.model = cast(nn.Module, torch.compile(self.model, **dict(compile_cfg)))
