import csv
import logging
import math
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import hydra
import torch
from accelerate import Accelerator, DataLoaderConfiguration
from accelerate.utils import gather_object, set_seed
from hydra.utils import instantiate
from omegaconf import DictConfig, ListConfig, OmegaConf
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader
from torchvision.transforms.v2.functional import to_pil_image
from tqdm.auto import tqdm

from lab.dataset.utils import get_dataloaders
from lab.logger import setup_logging
from lab.logger.image import caption_image
from lab.metrics.base import BaseMetric, PerImageMetric
from lab.metrics.tracker import MetricTracker
from lab.model.i2sb import (
    AlphaAdaptiveBridge,
    I2SBBridge,
    build_alpha_adaptive_model,
    build_i2sb_model,
)
from lab.training.runner import BaseRunner
from lab.transforms.mask import AlphaToFloat, AlphaToMask
from lab.utils.init import set_tf32
from lab.utils.io import get_root, read_json, write_json

SCENARIOS: tuple[str, ...] = ('clean', 'semi', 'opaque', 'combined')

_PRECISION_MAP: dict[str, str] = {
    'fp32': 'no',
    'no': 'no',
    'bf16': 'bf16',
    'fp16': 'fp16',
}


def _resolve_nfe_list(raw_nfe: Any) -> list[int]:
    """Normalize `model.nfe` (int or sequence of ints) into a validated list of positive ints."""
    if isinstance(raw_nfe, (int, float)):
        nfes = [int(raw_nfe)]
    elif isinstance(raw_nfe, (list, tuple, ListConfig)):
        nfes = [int(v) for v in raw_nfe]
    else:
        raise TypeError(f'Unsupported nfe config: {raw_nfe!r}')
    if not nfes or any(n <= 0 for n in nfes):
        raise ValueError(f'nfe values must be positive integers, got {nfes}')
    return nfes


def _tensor_to_pil(img: torch.Tensor) -> Image.Image:
    """Convert a `[-1, 1]` `(3, H, W)` image tensor to an RGB PIL image."""
    img_01 = ((img.detach().float().cpu() + 1.0) * 0.5).clamp(0.0, 1.0)
    return to_pil_image(img_01).convert('RGB')


def _sync_device(device: torch.device) -> None:
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def _pick_override(
    overrides: DictConfig | dict[str, Any],
    key: str,
    fallback: Any = None,
) -> Any:
    val = overrides.get(key)
    return fallback if val is None else val


def load_bridge_for_inference(
    config: DictConfig,
    device: torch.device,
) -> tuple[nn.Module, I2SBBridge | AlphaAdaptiveBridge, dict[str, Any], dict[str, Any]]:
    """Load an I2SB or Alpha-Adaptive Bridge checkpoint, auto-detecting `bridge_type`.

    The checkpoint's `i2sb_config.json` is used as the source of truth for architectural and
    bridge parameters, while non-null entries in `config.override` (and inference-time flags
    on `config.model`) override them cleanly.
    """
    checkpoint_path = get_root() / str(config.model.checkpoint_path)
    raw_cfg = read_json(checkpoint_path / 'i2sb_config.json')
    if not isinstance(raw_cfg, dict):
        raise TypeError(f'Expected dict in {checkpoint_path / "i2sb_config.json"}')

    overrides = config.get('override') or {}
    is_alpha = raw_cfg.get('bridge_type') == 'alpha_adaptive'

    ot_ode_override = _pick_override(overrides, 'ot_ode', config.model.get('ot_ode'))
    clip_denoised = bool(
        _pick_override(overrides, 'clip_denoised', config.model.get('clip_denoised', True))
    )

    if is_alpha:
        unet, bridge, i2sb_cfg = build_alpha_adaptive_model(
            checkpoint_path=checkpoint_path,
            device=device,
            dtype=torch.float32,
            adaptive_variance=_pick_override(overrides, 'adaptive_variance'),
            variance_gamma=_pick_override(overrides, 'variance_gamma'),
            c_min=_pick_override(overrides, 'c_min'),
            adaptive_endpoint=_pick_override(overrides, 'adaptive_endpoint'),
            endpoint_tau=_pick_override(overrides, 'endpoint_tau'),
            endpoint_power=_pick_override(overrides, 'endpoint_power'),
            mask_cond_x1=_pick_override(overrides, 'mask_cond_x1'),
            bg_gate=_pick_override(overrides, 'bg_gate'),
            gate_eps=_pick_override(overrides, 'gate_eps'),
            gate_dilate=_pick_override(overrides, 'gate_dilate'),
            opaque_dilate=_pick_override(overrides, 'opaque_dilate'),
            opaque_dilate_tau=_pick_override(overrides, 'opaque_dilate_tau'),
            gate_min=_pick_override(overrides, 'gate_min'),
            sample_ot_ode=_pick_override(overrides, 'sample_ot_ode'),
            ot_ode=ot_ode_override,
        )
        cond_x1 = bool(i2sb_cfg.get('cond_x1', True))
        cond_alpha = bool(i2sb_cfg.get('cond_alpha', True))
        expected_in = 3 + (3 if cond_x1 else 0) + (1 if cond_alpha else 0)
        actual_in = int(unet.config['in_channels'])
        if actual_in != expected_in:
            raise ValueError(
                f'Checkpoint UNet expects {actual_in} input channels, but i2sb_config.json '
                f'specifies cond_x1={cond_x1}, cond_alpha={cond_alpha} ({expected_in} channels).'
            )
        runtime_cfg: dict[str, Any] = {
            'bridge_type': 'alpha_adaptive',
            'checkpoint_path': str(checkpoint_path),
            'cond_x1': cond_x1,
            'cond_alpha': cond_alpha,
            'mask_cond_x1': bridge.mask_cond_x1,
            'adaptive_variance': bridge.adaptive_variance,
            'variance_gamma': bridge.variance_gamma,
            'c_min': bridge.c_min,
            'adaptive_endpoint': bridge.adaptive_endpoint,
            'endpoint_tau': bridge.endpoint_tau,
            'endpoint_power': bridge.endpoint_power,
            'bg_gate': bridge.bg_gate,
            'gate_eps': bridge.gate_eps,
            'gate_dilate': bridge.gate_dilate,
            'opaque_dilate': bridge.opaque_dilate,
            'opaque_dilate_tau': bridge.opaque_dilate_tau,
            'gate_min': bridge.gate_min,
            'sample_ot_ode': bridge.sample_ot_ode,
            'ot_ode': bridge.ot_ode,
            'clip_denoised': clip_denoised,
        }
        return unet, bridge, i2sb_cfg, runtime_cfg

    unet, bridge, i2sb_cfg = build_i2sb_model(
        checkpoint_path=checkpoint_path,
        device=device,
        dtype=torch.float32,
    )
    if ot_ode_override is not None:
        bridge.ot_ode = bool(ot_ode_override)
    cond_x1 = bool(i2sb_cfg.get('cond_x1', False))
    expected_in = 6 if cond_x1 else 3
    actual_in = int(unet.config['in_channels'])
    if actual_in != expected_in:
        raise ValueError(
            f'Checkpoint UNet expects {actual_in} input channels, but i2sb_config.json '
            f'specifies cond_x1={cond_x1} ({expected_in} channels).'
        )

    use_mask = bool(_pick_override(overrides, 'use_mask', config.model.get('use_mask', False)))
    mask_eps = float(_pick_override(overrides, 'mask_eps', config.model.get('mask_eps', 0.02)))
    mask_dilate = int(_pick_override(overrides, 'mask_dilate', config.model.get('mask_dilate', 0)))
    runtime_cfg = {
        'bridge_type': 'i2sb',
        'checkpoint_path': str(checkpoint_path),
        'cond_x1': cond_x1,
        'ot_ode': bridge.ot_ode,
        'use_mask': use_mask,
        'mask_eps': mask_eps,
        'mask_dilate': mask_dilate,
        'clip_denoised': clip_denoised,
    }
    return unet, bridge, i2sb_cfg, runtime_cfg


class BridgeInferencer(BaseRunner):
    """Multi-GPU inferencer supporting both I2SB and Alpha-Adaptive Bridge checkpoints."""

    def __init__(
        self,
        config: DictConfig,
        accelerator: Accelerator,
        dataloaders: dict[str, DataLoader],
        model: nn.Module,
        bridge: I2SBBridge | AlphaAdaptiveBridge,
        runtime_cfg: dict[str, Any],
        metrics: dict[str, list[BaseMetric]],
        batch_transforms: dict[str, dict[str, nn.Sequential]],
        output_dir: Path,
        logger: logging.Logger,
    ) -> None:
        super().__init__(
            accelerator=accelerator,
            model=model,
            metrics=metrics,
            batch_transforms=batch_transforms,
        )
        self.config = config
        self.bridge = bridge
        self.runtime_cfg = runtime_cfg
        self.output_dir = output_dir
        self.logger = logger

        self.is_alpha_bridge = isinstance(bridge, AlphaAdaptiveBridge)
        self.cond_x1 = bool(runtime_cfg['cond_x1'])
        self.cond_alpha = bool(runtime_cfg.get('cond_alpha', False))
        self.clip_denoised = bool(runtime_cfg['clip_denoised'])
        self.use_mask = bool(runtime_cfg.get('use_mask', False))

        self._alpha_to_float = AlphaToFloat().to(self.device)
        self._alpha_to_mask = AlphaToMask(
            eps=float(runtime_cfg.get('mask_eps', 0.02)),
            dilate=int(runtime_cfg.get('mask_dilate', 0)),
        ).to(self.device)

        self.save_images = bool(config.get('save_images', False))
        self.save_grid = bool(config.get('save_grid', False))
        self.save_per_image_csv = bool(config.get('save_per_image_csv', True))
        raw_max_save = config.get('max_save_images')
        self.max_save_images: int | None = int(raw_max_save) if raw_max_save is not None else None
        self.seed = int(config.get('seed', 42))

        self.compile_model(config.get('compile'))
        self.model.eval()
        self.dataloaders: dict[str, DataLoader] = {
            part: self.accelerator.prepare(loader) for part, loader in dataloaders.items()
        }

    def prepare_batch(self, batch: dict[str, Any], is_train: bool = False) -> dict[str, Any]:
        """Prepare inputs on device while always preserving continuous float `alpha` in `[0, 1]`."""
        for key, value in list(batch.items()):
            if isinstance(value, torch.Tensor) and value.device != self.device:
                batch[key] = value.to(self.device, non_blocking=True)

        raw_alpha = batch.get('alpha')
        batch = super().prepare_batch(batch, is_train=is_train)

        if raw_alpha is not None:
            alpha_f = self._alpha_to_float(raw_alpha)
            batch['alpha'] = alpha_f
            if self.use_mask and not self.is_alpha_bridge:
                batch['mask'] = self._alpha_to_mask(alpha_f)
        return batch

    @torch.no_grad()
    def _sample_batch(self, batch: dict[str, Any], nfe: int) -> torch.Tensor:
        corrupted = batch['corrupted']
        if isinstance(self.bridge, AlphaAdaptiveBridge):
            if 'alpha' not in batch:
                raise KeyError("AlphaAdaptiveBridge inference requires 'alpha' in the batch.")
            return self.bridge.sample_adaptive(
                unet=self.unwrap_model(),
                corrupted=corrupted,
                alpha=batch['alpha'],
                nfe=nfe,
                cond_x1=self.cond_x1,
                cond_alpha=self.cond_alpha,
                clip_denoised=self.clip_denoised,
                autocast_fn=self.autocast,
            )

        if self.use_mask:
            if 'mask' not in batch:
                raise KeyError("I2SB inpainting (use_mask=True) requires 'alpha' in the batch.")
            mask = batch['mask']
            x1 = corrupted * (1.0 - mask) + mask * torch.randn_like(corrupted)
        else:
            mask = None
            x1 = corrupted

        return self.bridge.sample(
            unet=self.unwrap_model(),
            x1=x1,
            nfe=nfe,
            cond_x1=self.cond_x1,
            clip_denoised=self.clip_denoised,
            mask=mask,
            autocast_fn=self.autocast,
        )

    def _save_batch_visuals(
        self,
        batch: dict[str, Any],
        restored: torch.Tensor,
        per_image_metrics: dict[str, list[float | None]],
        images_dir: Path,
        grids_dir: Path,
        saved_so_far: int,
        rank_cap: int | None,
    ) -> int:
        if not (self.save_images or self.save_grid):
            return saved_so_far

        corrupted = batch['corrupted']
        clean = batch.get('clean')
        names = batch.get('name')
        scenarios = batch.get('scenario')
        batch_size = restored.shape[0]

        for idx in range(batch_size):
            if rank_cap is not None and saved_so_far >= rank_cap:
                break
            stem = (
                Path(str(names[idx])).stem
                if names is not None
                else f'rank{self.accelerator.process_index}_{saved_so_far:06d}'
            )
            if self.save_images:
                _tensor_to_pil(restored[idx]).save(images_dir / f'{stem}.png')
            if self.save_grid:
                panels = [corrupted[idx], restored[idx]]
                label_parts = [stem]
                if scenarios is not None:
                    label_parts.append(str(scenarios[idx]))
                psnr_vals = per_image_metrics.get('psnr')
                if psnr_vals is not None and psnr_vals[idx] is not None:
                    label_parts.append(f'PSNR={psnr_vals[idx]:.2f}')
                psnr_wm_vals = per_image_metrics.get('psnr_wm')
                if psnr_wm_vals is not None and psnr_wm_vals[idx] is not None:
                    label_parts.append(f'WM={psnr_wm_vals[idx]:.2f}')
                if clean is not None:
                    panels.append(clean[idx])
                    label_parts.append('J / restored / x0')
                else:
                    label_parts.append('J / restored')
                grid_tensor = caption_image(torch.cat(panels, dim=2), ' | '.join(label_parts))
                to_pil_image(grid_tensor).save(grids_dir / f'{stem}.png')
            saved_so_far += 1

        return saved_so_far

    @torch.no_grad()
    def evaluate_partition(self, partition: str, nfe: int) -> dict[str, Any]:
        """Run inference and metric evaluation on a single `(partition, nfe)` pair."""
        dataloader = self.dataloaders[partition]
        set_seed(self.seed + nfe, device_specific=True)

        run_dir = self.output_dir / partition / f'nfe_{nfe}'
        images_dir = run_dir / 'images'
        grids_dir = run_dir / 'grids'
        if self.accelerator.is_main_process:
            run_dir.mkdir(parents=True, exist_ok=True)
            if self.save_images:
                images_dir.mkdir(parents=True, exist_ok=True)
            if self.save_grid:
                grids_dir.mkdir(parents=True, exist_ok=True)
        self.accelerator.wait_for_everyone()

        rank_cap: int | None = None
        if self.max_save_images is not None:
            rank_cap = math.ceil(self.max_save_images / max(1, self.accelerator.num_processes))

        inf_metrics = self.metrics.get('inference', [])
        metric_names = [m.name for m in inf_metrics]
        overall_tracker = MetricTracker(*metric_names)
        scenario_sums = torch.zeros(
            (len(SCENARIOS), len(metric_names)), device=self.device, dtype=torch.float64
        )
        scenario_metric_counts = torch.zeros(
            (len(SCENARIOS), len(metric_names)), device=self.device, dtype=torch.float64
        )
        scenario_counts_local: dict[str, int] = dict.fromkeys(SCENARIOS, 0)

        local_rows: list[dict[str, Any]] = []
        local_num_images = 0
        saved_count = 0

        _sync_device(self.device)
        start_time = time.perf_counter()

        pbar = tqdm(
            dataloader,
            desc=f'{partition} | NFE={nfe}',
            disable=not self.accelerator.is_local_main_process,
        )
        for raw_batch in pbar:
            batch = self.prepare_batch(raw_batch, is_train=False)
            restored = self._sample_batch(batch, nfe=nfe)
            batch['restored'] = restored

            batch_size = restored.shape[0]
            local_num_images += batch_size

            names = batch.get('name')
            scenarios = batch.get('scenario')
            if scenarios is not None:
                for scen in scenarios:
                    scen_str = str(scen)
                    if scen_str in scenario_counts_local:
                        scenario_counts_local[scen_str] += 1

            batch_per_image: dict[str, list[float | None]] = {}
            if 'clean' in batch and inf_metrics:
                for m_idx, met in enumerate(inf_metrics):
                    if isinstance(met, PerImageMetric):
                        values = met.per_image(**batch)
                        valid_mask = ~values.isnan()
                        valid_vals = values[valid_mask]
                        if valid_vals.numel() > 0:
                            overall_tracker.update(
                                met.name, valid_vals.mean().detach(), n=valid_vals.numel()
                            )
                        values_cpu = values.detach().float().cpu().tolist()
                        batch_per_image[met.name] = [
                            None if math.isnan(v) else float(v) for v in values_cpu
                        ]
                        if scenarios is not None:
                            for s_idx, scen in enumerate(SCENARIOS):
                                scen_vals = [
                                    v
                                    for v, s in zip(values_cpu, scenarios, strict=True)
                                    if str(s) == scen and not math.isnan(v)
                                ]
                                if scen_vals:
                                    scenario_sums[s_idx, m_idx] += sum(scen_vals)
                                    scenario_metric_counts[s_idx, m_idx] += len(scen_vals)
                    else:
                        val = met(**batch)
                        overall_tracker.update(
                            met.name,
                            val.detach() if isinstance(val, torch.Tensor) else float(val),
                            n=batch_size,
                        )

            if self.save_per_image_csv:
                for idx in range(batch_size):
                    row: dict[str, Any] = {
                        'name': str(names[idx]) if names is not None else f'{local_num_images}',
                    }
                    if scenarios is not None:
                        row['scenario'] = str(scenarios[idx])
                    for m_name in metric_names:
                        if m_name in batch_per_image:
                            row[m_name] = batch_per_image[m_name][idx]
                    local_rows.append(row)

            saved_count = self._save_batch_visuals(
                batch=batch,
                restored=restored,
                per_image_metrics=batch_per_image,
                images_dir=images_dir,
                grids_dir=grids_dir,
                saved_so_far=saved_count,
                rank_cap=rank_cap,
            )

        _sync_device(self.device)
        elapsed_sec = max(1e-6, time.perf_counter() - start_time)

        total_images_buf = torch.tensor(
            [float(local_num_images), *[float(scenario_counts_local[s]) for s in SCENARIOS]],
            device=self.device,
            dtype=torch.float64,
        )
        reduced_counts = self.accelerator.reduce(total_images_buf, reduction='sum')
        total_images = round(float(reduced_counts[0].item()))
        scenario_counts = {
            scen: (round(float(reduced_counts[i + 1].item()))) for i, scen in enumerate(SCENARIOS)
        }

        overall_metrics = overall_tracker.reduce(self.accelerator, self.device)
        red_scen_sums = self.accelerator.reduce(scenario_sums, reduction='sum')
        red_scen_counts = self.accelerator.reduce(scenario_metric_counts, reduction='sum')
        per_scenario: dict[str, dict[str, Any]] = {}
        for s_idx, scen in enumerate(SCENARIOS):
            if scenario_counts[scen] > 0:
                scen_entry: dict[str, Any] = {'count': scenario_counts[scen]}
                for m_idx, m_name in enumerate(metric_names):
                    cnt = float(red_scen_counts[s_idx, m_idx].item())
                    if cnt > 0:
                        scen_entry[m_name] = float(red_scen_sums[s_idx, m_idx].item()) / cnt
                per_scenario[scen] = scen_entry

        gathered_rows: list[dict[str, Any]] = []
        if self.save_per_image_csv:
            gathered_rows = gather_object(local_rows)

        result: dict[str, Any] = {
            'partition': partition,
            'nfe': nfe,
            'num_images': total_images,
            'elapsed_sec': round(elapsed_sec, 3),
            'sec_per_image': round(elapsed_sec / max(1, total_images), 5),
            'images_per_sec': round(total_images / elapsed_sec, 3),
            'metrics': overall_metrics,
            'per_scenario': per_scenario,
        }

        if self.accelerator.is_main_process:
            write_json(result, run_dir / 'metrics.json')
            if self.save_per_image_csv and gathered_rows:
                gathered_rows.sort(key=lambda r: str(r.get('name', '')))
                fieldnames = list(gathered_rows[0].keys())
                with (run_dir / 'per_image.csv').open('w', newline='', encoding='utf-8') as f:
                    writer = csv.DictWriter(f, fieldnames=fieldnames)
                    writer.writeheader()
                    writer.writerows(gathered_rows)

            metrics_str = ' | '.join(f'{k}={v:.4f}' for k, v in overall_metrics.items())
            self.logger.info(
                f'[{partition} | NFE={nfe}] n={total_images} ({result["images_per_sec"]:.2f} img/s) '
                f'| {metrics_str}'
            )
            for scen, sdata in per_scenario.items():
                scen_str = ' | '.join(
                    f'{k}={v:.4f}'
                    for k, v in sdata.items()
                    if k != 'count' and isinstance(v, float)
                )
                self.logger.info(f'  scenario={scen:8s} (n={sdata["count"]:4d}) | {scen_str}')

        self.accelerator.wait_for_everyone()
        return result

    def run(self, partitions: Sequence[str], nfes: Sequence[int]) -> list[dict[str, Any]]:
        """Evaluate all requested `(partition, nfe)` pairs and save combined summary files."""
        results: list[dict[str, Any]] = []
        for partition in partitions:
            for nfe in nfes:
                results.append(self.evaluate_partition(partition, nfe))

        if self.accelerator.is_main_process:
            summary_payload = {
                'run_name': str(self.config.run_name),
                'runtime_cfg': self.runtime_cfg,
                'results': results,
            }
            write_json(summary_payload, self.output_dir / 'summary.json')
            self._write_summary_csv(results, self.output_dir / 'summary.csv')
            self.logger.info(f'Saved summary to {self.output_dir / "summary.json"}')

        self.accelerator.wait_for_everyone()
        return results

    @staticmethod
    def _write_summary_csv(results: list[dict[str, Any]], path: Path) -> None:
        if not results:
            return
        rows: list[dict[str, Any]] = []
        fieldnames: list[str] = []
        for res in results:
            row: dict[str, Any] = {
                'partition': res['partition'],
                'nfe': res['nfe'],
                'num_images': res['num_images'],
                'elapsed_sec': res['elapsed_sec'],
                'sec_per_image': res['sec_per_image'],
                'images_per_sec': res['images_per_sec'],
            }
            for k, v in res['metrics'].items():
                row[k] = v
            for scen, sdata in res.get('per_scenario', {}).items():
                for k, v in sdata.items():
                    row[f'{scen}_{k}'] = v
            for key in row:
                if key not in fieldnames:
                    fieldnames.append(key)
            rows.append(row)

        with path.open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)


@hydra.main(
    version_base='1.3',
    config_path=str(get_root() / 'src/lab/configs'),
    config_name='inference',
)
def main(config: DictConfig) -> None:
    """
    Run inference: instantiate everything from the config and run Inferencer.

    Parameters
    ----------
    config : DictConfig
        Hydra experiment config.
    """
    set_tf32(bool(config.get('use_tf32', True)))

    precision = str(config.get('precision', 'bf16')).lower()
    if precision not in _PRECISION_MAP:
        raise ValueError(
            f'Unsupported precision {precision!r}, expected one of {list(_PRECISION_MAP)}.'
        )
    use_cpu = str(config.get('device', 'auto')).lower() == 'cpu'
    mixed_precision = 'no' if (use_cpu and precision == 'fp16') else _PRECISION_MAP[precision]

    accelerator = Accelerator(
        mixed_precision=mixed_precision,
        cpu=use_cpu,
        dataloader_config=DataLoaderConfiguration(even_batches=False),
    )
    set_seed(int(config.get('seed', 42)), device_specific=True)
    device = accelerator.device

    output_dir = get_root() / str(config.output_dir)
    if accelerator.is_main_process:
        output_dir.mkdir(parents=True, exist_ok=True)
        OmegaConf.save(config, output_dir / 'config.yaml')
        setup_logging(output_dir, append=False)
    accelerator.wait_for_everyone()

    logger = logging.getLogger('inference')
    if accelerator.is_main_process:
        logger.info(
            f'Device: {device} | processes: {accelerator.num_processes} | '
            f'mixed_precision: {mixed_precision}'
        )

    with accelerator.main_process_first():
        dataloaders, batch_transforms = get_dataloaders(config=config, device=str(device))
        if config.get('metrics') is not None:
            metrics_cfg = OmegaConf.create(OmegaConf.to_container(config.metrics, resolve=False))
            assert isinstance(metrics_cfg, DictConfig)
            metrics_cfg.device = str(device)
            metrics = instantiate(metrics_cfg)
        else:
            metrics = {'train': [], 'inference': []}

    requested_partitions = config.get('partitions')
    if requested_partitions is None:
        partitions = list(dataloaders.keys())
    else:
        partitions = [str(p) for p in requested_partitions]
        missing = [p for p in partitions if p not in dataloaders]
        if missing:
            raise ValueError(
                f'Requested partitions {missing} not found in dataloaders {list(dataloaders)}.'
            )

    nfes = _resolve_nfe_list(config.model.get('nfe', [4]))
    model, bridge, _i2sb_cfg, runtime_cfg = load_bridge_for_inference(config, device=device)

    if accelerator.is_main_process:
        logger.info(f'Loaded model: {runtime_cfg}')
        logger.info(f'Evaluating partitions={partitions} | nfes={nfes}')

    inferencer = BridgeInferencer(
        config=config,
        accelerator=accelerator,
        dataloaders={p: dataloaders[p] for p in partitions},
        model=model,
        bridge=bridge,
        runtime_cfg=runtime_cfg,
        metrics=metrics,
        batch_transforms=batch_transforms,
        output_dir=output_dir,
        logger=logger,
    )
    inferencer.run(partitions=partitions, nfes=nfes)


if __name__ == '__main__':
    main()
