import logging
from concurrent.futures import Future, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any

import torch
from omegaconf import DictConfig
from torch import nn
from torch.utils.data import DataLoader
from torchvision.utils import save_image
from tqdm.auto import tqdm

from lab.metrics.base import BaseMetric, PerImageMetric
from lab.metrics.tracker import GroupedMetricTracker, MetricTracker
from lab.model.base import BaseModel
from lab.utils.io import get_root

from .runner import BaseRunner

logger = logging.getLogger(__name__)


class Inferencer(BaseRunner):
    """
    Evaluates the model on the dataset and saves predictions, without optimizers and writers.
    """

    def __init__(
        self,
        config: DictConfig,
        device: str,
        model: BaseModel,
        dataloaders: dict[str, DataLoader],
        metrics: dict[str, list[BaseMetric]],
        save_path: Path | str,
        batch_transforms: dict[str, dict[str, nn.Sequential]],
        skip_model_load: bool = False,
    ) -> None:
        """
        Parameters
        ----------
        config : DictConfig
            Experiment config with the 'inferencer' section.
        device : str
            Device for tensors and model.
        model : BaseModel
            PyTorch model.
        dataloaders : dict[str, DataLoader]
            Dataloader of each partition.
        metrics : dict[str, list[BaseMetric]]
            Metrics for inference ('inference').
        save_path : Path or str
            Directory to save predictions to.
        batch_transforms : dict[str, dict[str, nn.Sequential]]
            Transforms applied to the whole batch, by tensor name.
        skip_model_load : bool, optional
            Skip loading model weights from the checkpoint.
        """
        assert skip_model_load or config.inferencer.get('from_pretrained') is not None, (
            'Provide checkpoint or set skip_model_load=True'
        )

        self.config = config
        self.cfg_inferencer = self.config.inferencer
        super().__init__(
            device=device,
            model=model,
            metrics=metrics,
            batch_transforms=batch_transforms,
            device_tensors=list(self.cfg_inferencer.device_tensors),
            use_bfloat16=self.cfg_inferencer.get('use_bfloat16', False),
        )

        self.eval_dataloaders = {k: v for k, v in dataloaders.items() if k != 'train'}
        self._sample_offset = 0  # index of the next saved sample in the current partition

        # PNG encoding runs in background threads, overlapped with the next batches
        self._save_workers = self.cfg_inferencer.get('save_workers', 8)
        self._save_pool: ThreadPoolExecutor | None = None
        self._pending_saves: list[Future] = []  # saves of the previous batch
        self._current_saves: list[Future] = []  # saves of the current batch

        # Path definition
        self.save_path = get_root() / save_path

        # Define metrics
        self.eval_metric_tracker = MetricTracker(
            *[m.name for m in self.metrics['inference']],
        )

        # Optional breakdown of the metrics by a dataset column (e.g. 'scenario'): the column
        # must be in dataset.columns; only PerImageMetric metrics are broken down.
        self.group_by: str | None = self.cfg_inferencer.get('group_by')
        self.group_tracker = GroupedMetricTracker()

        if not skip_model_load:
            # inferencer.use_ema loads the EMA (shadow) weights of the checkpoint
            self.load_weights(
                self.cfg_inferencer.from_pretrained,
                use_ema=self.cfg_inferencer.get('use_ema', False),
            )

        self.compile_model(self.cfg_inferencer.get('compile'))

    def run_inference(self) -> dict[str, Any]:
        """
        Run inference on each partition.

        Returns
        -------
        dict[str, Any]
            Metrics of each partition.
        """
        part_logs = {}
        for part, dataloader in self.eval_dataloaders.items():
            logs = self._inference_part(part, dataloader)
            part_logs[part] = logs
        return part_logs

    @torch.no_grad()
    def _inference_part(self, part: str, dataloader: DataLoader) -> dict[str, Any]:
        """
        Run inference on a partition and save predictions.

        Returns
        -------
        dict[str, Any]
            Metrics of the partition.
        """
        self.model.eval()
        self.eval_metric_tracker.reset()
        self.group_tracker.reset()

        self._sample_offset = 0

        # Create save dir
        (self.save_path / part).mkdir(exist_ok=True, parents=True)

        with ThreadPoolExecutor(max_workers=self._save_workers) as pool:
            self._save_pool = pool
            try:
                for batch in tqdm(dataloader, desc=part):
                    self.process_batch(batch=batch, part=part)
            finally:
                self._wait_saves(self._pending_saves + self._current_saves)
                self._pending_saves, self._current_saves = [], []
                self._save_pool = None

        for met in self.metrics['inference']:
            self.eval_metric_tracker.update(met.name, met.compute())
            met.reset()

        logs: dict[str, Any] = self.eval_metric_tracker.result()
        if self.group_by is not None:
            logs[f'by_{self.group_by}'] = self.group_tracker.result()
        return logs

    def process_batch(self, batch: dict[str, Any], part: str) -> dict[str, Any]:
        """
        Run a batch through the model, update metrics and save predictions to disk.
        """
        batch = self.prepare_batch(batch, is_train=False)

        with self.autocast():
            # alpha is the binary GT watermark mask: the inpainting mask of LaMa
            outputs = self.model(**batch, mask=batch['alpha'])
        batch.update(outputs)

        groups = self._batch_groups(batch)
        for met in self.metrics['inference']:
            if groups is not None and isinstance(met, PerImageMetric):
                # per_image is computed once and goes both to the total and to the groups
                values = met.per_image(**batch)
                met.update_values(values)
                self.group_tracker.update(met.name, values, groups)
            else:
                met.update(**batch)

        # Save restored images as PNG in background threads: one device-to-host copy per batch
        assert self._save_pool is not None, 'process_batch must be called from _inference_part'
        restored = batch['restored'].detach().float().cpu()
        batch_size = restored.shape[0]
        current_id = self._sample_offset
        self._sample_offset += batch_size

        # Wait for the batch before the previous one: at most two batches are held in memory
        self._wait_saves(self._pending_saves)
        self._pending_saves = self._current_saves
        self._current_saves = [
            self._save_pool.submit(
                save_image,
                tensor=restored[i],
                fp=self.save_path / part / f'{current_id + i}.png',
            )
            for i in range(batch_size)
        ]

        return batch

    def _batch_groups(self, batch: dict[str, Any]) -> list[str] | None:
        """Group labels of the batch images from the 'group_by' column, or None if it is off."""
        if self.group_by is None:
            return None
        if self.group_by not in batch:
            raise KeyError(
                f"inferencer.group_by='{self.group_by}' is not in the batch: "
                f'add it to dataset.<partition>.columns'
            )
        groups = [str(g) for g in batch[self.group_by]]
        self.group_tracker.count(groups)
        return groups

    @staticmethod
    def _wait_saves(futures: list[Future]) -> None:
        """Wait for the saves to finish and re-raise the first error."""
        wait(futures)
        for future in futures:
            future.result()
