import copy
import logging
import math
import time
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, ClassVar

import torch
import yaml
from accelerate import Accelerator
from diffusers.models.unets.unet_2d import UNet2DModel
from diffusers.training_utils import EMAModel
from omegaconf import DictConfig
from peft import PeftModel, get_peft_model
from torch import nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from lab.dataset.utils import inf_loop
from lab.logger.base import BaseWriter
from lab.metrics.base import BaseMetric
from lab.metrics.tracker import MetricTracker
from lab.utils.io import get_root, read_json, write_json

from .config import TrainerConfig
from .runner import BaseRunner
from .utils import EarlyStopping, StepTimer

logger = logging.getLogger('train')


def _normalize_peft_paths(model: PeftModel) -> None:
    """Ensure base model paths in PEFT configs are plain strings for YAML serialization."""
    for peft_cfg in model.peft_config.values():
        if peft_cfg.base_model_name_or_path is not None:
            peft_cfg.base_model_name_or_path = str(peft_cfg.base_model_name_or_path)
    base_cfg = getattr(model.get_base_model(), 'config', None)
    if isinstance(base_cfg, dict) and '_name_or_path' in base_cfg:
        base_cfg['_name_or_path'] = str(base_cfg['_name_or_path'])


def _merge_lora_on_cpu(model: PeftModel) -> UNet2DModel:
    """Merge LoRA weights into a fresh CPU UNet2DModel without duplicating weights on GPU."""
    base_unet = model.get_base_model()
    assert isinstance(base_unet, UNet2DModel)
    cpu_base = UNet2DModel.from_config(base_unet.config)
    assert isinstance(cpu_base, UNet2DModel)
    adapter_name = (
        model.active_adapter
        if isinstance(model.active_adapter, str)
        else next(iter(model.peft_config))
    )
    peft_cfg = copy.deepcopy(model.peft_config[adapter_name])
    cpu_peft = get_peft_model(cpu_base, peft_cfg)
    cpu_sd = {k: v.detach().to('cpu') for k, v in model.state_dict().items()}
    cpu_peft.load_state_dict(cpu_sd, strict=True)
    merged = cpu_peft.merge_and_unload()
    assert isinstance(merged, UNet2DModel)
    return merged


class BaseTrainer(BaseRunner):
    """
    Base class for all trainers.

    Provides step management, metric tracking, checkpointing and evaluation.
    """

    config_cls: ClassVar[type[TrainerConfig]] = TrainerConfig

    def __init__(
        self,
        config: DictConfig,
        accelerator: Accelerator,
        dataloaders: dict[str, DataLoader],
        model: nn.Module,
        metrics: dict[str, list[BaseMetric]],
        optimizers: dict[str, Optimizer],
        lr_schedulers: dict[str, LRScheduler],
        batch_transforms: dict[str, dict[str, nn.Sequential]],
        writer: BaseWriter | None = None,
    ) -> None:
        """
        Parameters
        ----------
        config : DictConfig
            Experiment config.
        accelerator:
            Hugging Face accelerator.
        dataloaders : dict[str, DataLoader]
            Dataloader of each partition.
        model : nn.Module
            PyTorch model.
        metrics : dict[str, list[BaseMetric]]
            Metrics for training ('train') and inference ('inference').
        optimizers : dict[str, Optimizer]
            Optimizers by name.
        lr_schedulers : dict[str, LRScheduler]
            Learning rate scheduler of each optimizer, with the same names.
        batch_transforms : dict[str, dict[str, nn.Sequential]]
            Transforms applied to the whole batch, by tensor name.
        writer : BaseWriter or None
            Experiment tracker.
        """
        self.config = config
        self.cfg_trainer = self.config_cls.from_config(config.trainer)
        cfg = self.cfg_trainer

        super().__init__(
            accelerator=accelerator,
            model=model,
            metrics=metrics,
            batch_transforms=batch_transforms,
        )
        self.timer = StepTimer(enabled=cfg.debug, device=self.device)

        if not optimizers:
            raise ValueError('At least one optimizer is required.')
        if optimizers.keys() != lr_schedulers.keys():
            raise ValueError(
                f'optimizers and lr_schedulers must have the same names, got '
                f'{list(optimizers)} and {list(lr_schedulers)}.'
            )

        if len(optimizers) != 1:
            raise NotImplementedError(
                f'{type(self).__name__} supports a single optimizer, got {list(optimizers)}.'
            )
        (opt_name,) = optimizers
        optimizer = optimizers[opt_name]
        lr_scheduler = lr_schedulers[opt_name]

        self.max_grad_norm = cfg.max_grad_norm or math.inf
        if self.max_grad_norm != math.inf and self.accelerator.is_main_process:
            logger.info(f'Gradient clipping enabled with max_grad_norm={self.max_grad_norm}')

        self.compile_model(cfg.compile)
        if isinstance(self.model, PeftModel):
            _normalize_peft_paths(self.model)

        self.model, self.optimizer, self.train_loader = self.accelerator.prepare(
            self.model, optimizer, dataloaders['train']
        )
        self.optimizers: dict[str, Optimizer] = {opt_name: self.optimizer}
        self.lr_schedulers: dict[str, LRScheduler] = {opt_name: lr_scheduler}
        self._trainable_params = [p for p in self.model.parameters() if p.requires_grad]

        # Define metrics
        self.train_metric_tracker = MetricTracker(
            'loss',
            *[self._grad_norm_name(name) for name in self.optimizers],
            *self.timer.metric_names,
            *[m.name for m in self.metrics['train']],
        )
        self.eval_metric_tracker = MetricTracker(
            *[m.name for m in self.metrics['inference']],
        )

        # Define dataloaders
        self._train_iter = iter(inf_loop(self.train_loader))
        self.eval_dataloaders = {
            part: self.accelerator.prepare(loader)
            for part, loader in dataloaders.items()
            if part not in ('train', 'test')
        }

        (self.lr_scheduler,) = self.lr_schedulers.values()
        self.accelerator.register_for_checkpointing(self.lr_scheduler)

        unwrapped = self.unwrap_model()
        self.is_lora = isinstance(unwrapped, PeftModel)
        self._ema_params = [p for p in unwrapped.parameters() if p.requires_grad]
        self.ema_update_every = int(cfg.ema.update_every) if cfg.ema is not None else 1
        self.ema = (
            EMAModel(self._ema_params, decay=float(cfg.ema.decay))
            if cfg.ema is not None and bool(cfg.ema.enabled)
            else None
        )
        self.global_step = 0
        self._batches_seen = 0
        self._last_log_step = 0
        self._last_log_time = time.perf_counter()

        self.writer = writer
        self.early_stopping = EarlyStopping(
            mode=cfg.monitor_mode,
            metric=cfg.monitor_metric,
            patience=cfg.early_stop,
        )

        self.checkpoint_dir = get_root() / cfg.checkpoint_dir

        if cfg.resume_from is not None:
            self._resume_from(self.checkpoint_dir / cfg.resume_from)

    def train(self) -> None:
        """
        Wrapper around training process to save model on keyboard interrupt and always
        close the writer.
        """
        try:
            self._train_process()
        except KeyboardInterrupt:
            if self.accelerator.is_main_process:
                logger.info('Saving model on keyboard interrupt.')
            self._save_checkpoint('interrupted')
            raise
        finally:
            if self.writer is not None:
                self.writer.close()

    def _train_process(self) -> None:
        """
        Train for a fixed number of optimizer steps, evaluate after each window, and monitor
        performance (early stopping and the best checkpoint).
        """
        cfg = self.cfg_trainer
        while self.global_step < cfg.total_steps:
            # Windows end on multiples of 'eval_every_steps', so after resuming from a step
            # inside a window, the evaluations and checkpoints stay on the same steps
            steps_to_eval = cfg.eval_every_steps - self.global_step % cfg.eval_every_steps
            window_steps = min(steps_to_eval, cfg.total_steps - self.global_step)
            train_logs = self._train_window(window_steps)
            logs = {
                'step': self.global_step,
                **train_logs,
                **self._evaluate(),
            }
            if self.accelerator.is_main_process:
                logger.info(f'\nMetrics:\n{yaml.dump(logs)}')

            if self.early_stopping.update(logs):
                self._save_checkpoint('best')

            if not cfg.only_best and self.global_step % cfg.checkpoint_every_steps == 0:
                self._save_checkpoint(f'step_{self.global_step:07d}')

            if self.early_stopping.should_stop:
                if self.accelerator.is_main_process:
                    logger.info(
                        f'Early stopping at step {self.global_step} '
                        f'({self.early_stopping} evals without improvement).'
                    )
                break

        # Always keep the final state (unless it was just saved by the periodic checkpoint)
        if cfg.only_best or self.global_step % cfg.checkpoint_every_steps != 0:
            self._save_checkpoint('final')

    def _train_window(self, steps: int) -> dict[str, float]:
        """
        Train for a window of 'steps' optimizer steps and return the train metrics averaged
        over the last logging interval of the window (about 'log_step' steps, not the whole
        window).
        """
        self.model.train()
        self.train_metric_tracker.reset()

        start_step = self.global_step
        if self.writer is not None:
            self.writer.set_step(start_step, 'train')
        self._last_log_step = start_step
        self._last_log_time = time.perf_counter()

        last_train_metrics: dict[str, float] = {}
        pbar = tqdm(
            range(steps),
            desc=f'Train Steps {start_step}–{start_step + steps}',
            disable=not self.accelerator.is_local_main_process,
        )
        for _ in pbar:
            batch = self._train_step()
            if batch is None:
                continue
            if self.global_step % self.cfg_trainer.log_step == 0:
                last_train_metrics = self._log_train(batch)

        if self.global_step == start_step:
            raise RuntimeError(
                f'All {steps} training steps in the window were skipped due to OOM; '
                'reduce batch_size or enable trainer.gradient_checkpointing=true.'
            )
        if self.global_step != self._last_log_step:
            last_train_metrics = self.train_metric_tracker.result()
        return {f'train_{k}': v for k, v in last_train_metrics.items()}

    def _train_step(self) -> dict[str, Any] | None:
        """
        Do an optimizer step and the bookkeeping after it: step counter, EMA, timing and the
        periodic checkpoint.

        Returns
        -------
        dict[str, Any] or None
            The last micro-batch after 'process_batch', or None if the step was skipped
            because of OOM (with 'skip_oom').
        """
        self.timer.start_step()
        try:
            batch = self._accumulate_and_step()
        except RuntimeError as err:
            if self.cfg_trainer.skip_oom and 'out of memory' in str(err).lower():
                self.optimizer.zero_grad(set_to_none=True)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if self.accelerator.is_main_process:
                    logger.warning(f'OOM at step {self.global_step}; skipping optimizer step.')
                return None
            raise

        self.global_step += 1
        if self.ema is not None and self.global_step % self.ema_update_every == 0:
            self.ema.step(self._ema_params)
        self.timer.end_step()
        self.timer.record(self.train_metric_tracker)
        return batch

    def _accumulate_and_step(self) -> dict[str, Any]:
        """
        Accumulate the gradients over the micro-batches of the step, do an optimizer step,
        and return the last micro-batch after 'process_batch'.

        The micro-batches are fetched one at a time, so loading the next one overlaps with
        the asynchronous (CUDA) computation of the current one.
        """
        batch: dict[str, Any] = {}
        for _ in range(self.cfg_trainer.grad_accum_steps):
            batch = self._next_batch()
            with self.accelerator.accumulate(self.model):
                batch = self.process_batch(batch, 'train')
                self.accelerator.backward(batch['loss'])
                if self.accelerator.sync_gradients and self.max_grad_norm > 0:
                    grad_norm = self.accelerator.clip_grad_norm_(
                        self._trainable_params, self.max_grad_norm
                    )
                    if grad_norm is not None:
                        self.train_metric_tracker.update('grad_norm', grad_norm)
                self.optimizer.step()
                if self.accelerator.sync_gradients:
                    self.lr_scheduler.step()
                self.optimizer.zero_grad(set_to_none=True)
        return batch

    def _next_batch(self) -> dict[str, Any]:
        with self.timer.data():
            batch = next(self._train_iter)
        self._batches_seen += 1
        return batch

    def _log_train(self, batch: dict[str, Any]) -> dict[str, float]:
        """
        Log the train metrics averaged since the previous logging point (and reset them),
        the learning rate, speed and the batch. Returns the logged metrics.
        """
        now = time.perf_counter()
        reduced_metrics = self.train_metric_tracker.reduce(self.accelerator, self.device)
        self.train_metric_tracker.reset()

        cur_lr = float(self.lr_scheduler.get_last_lr()[0])
        steps_per_sec = (self.global_step - self._last_log_step) / (now - self._last_log_time)
        self._last_log_step, self._last_log_time = self.global_step, now

        if self.writer is not None:
            self.writer.set_step(self.global_step)
            self.writer.add_scalars(
                {'lr': cur_lr, 'steps_per_sec': steps_per_sec, **reduced_metrics}
            )
        self._log_batch(batch, 'train')
        return reduced_metrics

    def _grad_norm_name(self, name: str) -> str:
        return 'grad_norm' if len(self.optimizers) == 1 else f'grad_norm_{name}'

    def _evaluate(self) -> dict[str, float]:
        """
        Evaluate on all eval dataloaders (with EMA weights if available); the logs are
        prefixed with the dataloader name.
        """
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        logs: dict[str, float] = {}
        with self._ema_scope():
            for part, loader in self.eval_dataloaders.items():
                part_logs = self._evaluate_part(part, loader)
                logs.update({f'{part}_{k}': v for k, v in part_logs.items()})
        self.accelerator.wait_for_everyone()
        return logs

    @contextmanager
    def _ema_scope(self) -> Generator[None]:
        """
        Temporarily swap the averaged module ('_ema_module') for its EMA copy (no-op without
        EMA).

        '.eval()' is not needed here: '_evaluate_part' calls it on whatever
        'self.model' points to.
        """
        if self.ema is None:
            yield
            return
        self.ema.store(self._ema_params)
        self.ema.copy_to(self._ema_params)
        try:
            yield
        finally:
            self.ema.restore(self._ema_params)

    @torch.no_grad()
    def _evaluate_part(self, part: str, dataloader: DataLoader) -> dict[str, float]:
        """
        Evaluate the model on a partition and return its logs.
        """
        self.model.eval()
        self.eval_metric_tracker.reset()

        batch: dict[str, Any] | None = None
        start_time = time.perf_counter()
        for batch_idx, raw_batch in enumerate(
            tqdm(
                dataloader,
                desc=f'{part.capitalize()} Step {self.global_step}',
                disable=not self.accelerator.is_local_main_process,
            )
        ):
            if self._should_stop_eval(batch_idx):
                break
            batch = self.process_batch(raw_batch, part)
            self._after_eval_batch(batch, part, batch_idx)

        logs = self.eval_metric_tracker.reduce(self.accelerator, self.device)
        elapsed = max(1e-6, time.perf_counter() - start_time)

        if self.writer is not None:
            self.writer.set_step(self.global_step, part)
            self.writer.add_scalars({'steps_per_sec': len(dataloader) / elapsed, **logs})
        if batch is not None:
            self._log_batch(batch, part)
        return logs

    def _should_stop_eval(self, batch_idx: int) -> bool:
        return False

    def _after_eval_batch(self, batch: dict[str, Any], part: str, batch_idx: int) -> None:
        pass

    def process_batch(self, batch: dict[str, Any], part: str) -> dict[str, Any]:
        """
        Run a batch through the model, compute loss and metrics, and backpropagate the loss
        with 'self.backward' (in train mode; the optimizer step is done in '_accumulate_and_step').

        The criterion must aggregate all losses into a single 'loss' key. The metrics are
        tracked with 'self.train_metric_tracker' for the 'train' partition and with
        'self.eval_metric_tracker' otherwise.

        Parameters
        ----------
        batch : dict[str, Any]
            Dict-based batch from the dataloader.
        part : str
            Partition name ('train' in train mode).

        Returns
        -------
        dict[str, Any]
            The (transformed) batch with model outputs and losses.
        """
        raise NotImplementedError(f'{type(self).__name__} must implement process_batch method.')

    def _log_batch(self, batch: dict[str, Any], part: str) -> None:
        """
        Log data from a batch (after 'process_batch') to the experiment tracker via
        self.writer.add_*; the writer step is already set to the current step and 'part'.
        """
        raise NotImplementedError(f'{type(self).__name__} must implement _log_batch method.')

    def _save_extra_checkpoint_files(self, save_dir: Path) -> None:
        """Optional hook to persist task-specific config alongside saved model weights."""

    def _save_checkpoint(self, name: str) -> None:
        save_dir = self.checkpoint_dir / name
        self.accelerator.wait_for_everyone()
        self.accelerator.save_state(str(save_dir / 'state'))
        if self.accelerator.is_main_process:
            if self.ema is not None:
                torch.save(self.ema.state_dict(), save_dir / 'ema.pth')
            write_json(
                {
                    'global_step': self.global_step,
                    'batches_seen': self._batches_seen,
                    'early_stopping': self.early_stopping.state_dict(),
                },
                save_dir / 'trainer_state.json',
            )
            self._save_extra_checkpoint_files(save_dir)

            unwrapped = self.unwrap_model()
            with self._ema_scope():
                if self.is_lora:
                    assert isinstance(unwrapped, PeftModel)
                    _normalize_peft_paths(unwrapped)
                    unwrapped.save_pretrained(str(save_dir / 'lora'))
                    merged = _merge_lora_on_cpu(unwrapped)
                    merged.save_pretrained(save_dir / 'unet', safe_serialization=True)
                else:
                    assert isinstance(unwrapped, UNet2DModel)
                    unwrapped.save_pretrained(save_dir / 'unet', safe_serialization=True)
            if self.writer is not None:
                self.writer.add_checkpoint(str(save_dir), str(self.checkpoint_dir))
            logger.info(f'Saved checkpoint at step {self.global_step}: {save_dir}')
        self.accelerator.wait_for_everyone()

    def _resume_from(self, path: Path) -> None:
        self.accelerator.load_state(str(path / 'state'))
        if self.ema is not None and (path / 'ema.pth').exists():
            self.ema.load_state_dict(
                torch.load(
                    path / 'ema.pth',
                    map_location=self.device,
                    weights_only=True,
                )
            )
        state_path = path / 'trainer_state.json'
        if state_path.exists():
            state = read_json(state_path)
            assert isinstance(state, dict)
            self.global_step = int(state.get('global_step', 0))
            self._batches_seen = int(
                state.get('batches_seen', self.global_step * self.cfg_trainer.grad_accum_steps)
            )
            if isinstance(state.get('early_stopping'), dict):
                self.early_stopping.load_state_dict(state['early_stopping'])
        if self.accelerator.is_main_process:
            logger.info(f'Resuming from optimizer step {self.global_step}')
