"""Cross-dataset 512-px watermark removal benchmark evaluator.

Matches the exact protocol of `spatial-adaptive-inpainting-20261207/src/sota/evaluate.py`
and `src/baselines/run.py`:
- Resize longest side to `--size` (default 512) with Lanczos (image) and Box/Nearest (mask).
- Edge-pad image and zero-pad mask to multiples of 64.
- Run model at `batch_size=1` with fixed `--seed` (default 42) before each image.
- Crop padding, resize back to original resolution, and composite strictly inside the mask.
- Measure CUDA-synchronized latency (`PIL + inference + resize + composite`) over all rows
  (including unpaired PITA) after `--warmup` first-image warmups.
- Evaluate on the original image grid: aggregated MSE / Masked MSE -> PSNR / Masked PSNR,
  SSIM (uniform `win_size=7`, sample covariance), LPIPS (AlexNet), Masked MAE, Outside MAE.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
from torchvision.transforms.v2.functional import to_pil_image
from tqdm.auto import tqdm

from lab.logger.image import caption_image
from lab.model.i2sb import (
    AlphaAdaptiveBridge,
    I2SBBridge,
    build_alpha_adaptive_model,
    build_i2sb_model,
)
from lab.utils.init import set_tf32
from lab.utils.io import get_root, read_json


def resolve_manifest_path(manifest_dir: Path, raw_path: str) -> Path:
    """Resolve an image/mask path from `benchmark.jsonl` across machines."""
    candidate = Path(raw_path)
    if candidate.is_file():
        return candidate
    rel = manifest_dir / raw_path
    if rel.is_file():
        return rel
    marker = 'pilot-restored/'
    if marker in raw_path:
        suffix = raw_path.split(marker, 1)[1]
        mapped = manifest_dir / suffix
        if mapped.is_file():
            return mapped
    raise FileNotFoundError(f'Could not resolve {raw_path!r} relative to {manifest_dir}')


def read_sample(
    manifest_dir: Path,
    row: dict[str, Any],
    use_alpha: bool = False,
) -> tuple[Image.Image, Image.Image, Image.Image | None]:
    with Image.open(resolve_manifest_path(manifest_dir, row['input'])) as src:
        image = src.convert('RGB')
    with Image.open(resolve_manifest_path(manifest_dir, row['mask'])) as src:
        mask = src.convert('L').point(lambda v: 255 if v >= 128 else 0)
    if image.size != mask.size:
        raise ValueError(f'{row["id"]}: input {image.size} and mask {mask.size} differ')

    alpha_img: Image.Image | None = None
    if use_alpha and row.get('alpha'):
        try:
            alpha_path = resolve_manifest_path(manifest_dir, row['alpha'])
        except FileNotFoundError:
            alpha_path = None
        if alpha_path is not None:
            with Image.open(alpha_path) as src:
                alpha_img = src.convert('L')
    return image, mask, alpha_img


def skimage_ssim_torch(target: np.ndarray, prediction: np.ndarray) -> float:
    """Exact match to `skimage.metrics.structural_similarity(..., data_range=1.0, channel_axis=-1)`."""
    short_side = min(target.shape[0], target.shape[1])
    window = min(7, short_side if short_side % 2 else short_side - 1)
    t = torch.from_numpy(target).permute(2, 0, 1).unsqueeze(0).to(torch.float64)
    p = torch.from_numpy(prediction).permute(2, 0, 1).unsqueeze(0).to(torch.float64)

    n_pix = window * window
    cov_norm = n_pix / (n_pix - 1)
    ux = F.avg_pool2d(t, kernel_size=window, stride=1, padding=0)
    uy = F.avg_pool2d(p, kernel_size=window, stride=1, padding=0)
    uxx = F.avg_pool2d(t * t, kernel_size=window, stride=1, padding=0)
    uyy = F.avg_pool2d(p * p, kernel_size=window, stride=1, padding=0)
    uxy = F.avg_pool2d(t * p, kernel_size=window, stride=1, padding=0)

    vx = cov_norm * (uxx - ux * ux)
    vy = cov_norm * (uyy - uy * uy)
    vxy = cov_norm * (uxy - ux * uy)

    c1 = 0.01**2
    c2 = 0.03**2
    num = (2.0 * ux * uy + c1) * (2.0 * vxy + c2)
    den = (ux * ux + uy * uy + c1) * (vx + vy + c2)
    return float((num / den).mean().item())


def compute_image_metrics(
    prediction: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
    lpips_fn: LearnedPerceptualImagePatchSimilarity | None,
    device: torch.device,
) -> dict[str, float | None]:
    error = np.abs(prediction - target)
    masked = error[mask]
    outside = error[~mask]

    lpips_val: float | None = None
    if lpips_fn is not None:
        pred_t = torch.from_numpy(prediction).permute(2, 0, 1).unsqueeze(0).to(device)
        targ_t = torch.from_numpy(target).permute(2, 0, 1).unsqueeze(0).to(device)
        with torch.inference_mode():
            lpips_val = float(lpips_fn.net(pred_t, targ_t, normalize=True).item())

    mse = float((error**2).mean())
    masked_mse = float((masked**2).mean()) if masked.size else None
    return {
        'mse': mse,
        'ssim': skimage_ssim_torch(target, prediction),
        'lpips_alex': lpips_val,
        'masked_mse': masked_mse,
        'masked_mae': float(masked.mean()) if masked.size else None,
        'outside_mae': float(outside.mean()) if outside.size else None,
        'per_image_psnr_db': -10.0 * math.log10(max(mse, 1e-12)),
        'per_image_masked_psnr_db': (
            -10.0 * math.log10(max(masked_mse, 1e-12)) if masked_mse is not None else None
        ),
    }


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    paired = [r for r in rows if 'mse' in r]
    result: dict[str, Any] = {'count': len(rows), 'paired': len(paired)}
    for key in [
        'mse',
        'masked_mse',
        'masked_mae',
        'outside_mae',
        'ssim',
        'lpips_alex',
        'outside_input_mae',
        'per_image_psnr_db',
        'per_image_masked_psnr_db',
    ]:
        values = [r[key] for r in rows if r.get(key) is not None]
        result[key] = float(np.mean(values)) if values else None

    for prefix in ['', 'masked_']:
        val = result[prefix + 'mse']
        result[prefix + 'psnr_db'] = None if val is None else -10.0 * math.log10(max(val, 1e-12))

    times = [r['seconds'] * 1000.0 for r in rows if r.get('seconds') is not None]
    if times:
        result['latency_ms'] = {
            'p50': float(np.percentile(times, 50)),
            'p95': float(np.percentile(times, 95)),
            'mean': float(np.mean(times)),
        }
    return result


def restore_with_bridge(
    predict_fn: Any,
    image: Image.Image,
    mask: Image.Image,
    size: int,
    alpha_img: Image.Image | None = None,
    composite: bool = True,
) -> Image.Image:
    """Exact `restore(...)` geometry from `spatial-adaptive-inpainting-20261207/src/baselines/run.py`."""
    scale = size / max(image.size)
    width = max(1, round(image.width * scale))
    height = max(1, round(image.height * scale))
    model_size: tuple[int, int] = (width, height)
    working_image = image.resize(model_size, Image.Resampling.LANCZOS)
    if scale < 1.0:
        working_mask = mask.resize(model_size, Image.Resampling.BOX).point(
            lambda v: 255 if v else 0
        )
    else:
        working_mask = mask.resize(model_size, Image.Resampling.NEAREST)

    if alpha_img is not None:
        working_alpha = alpha_img.resize(model_size, Image.Resampling.LANCZOS)
    else:
        working_alpha = working_mask

    padding = ((0, -height % 64), (0, -width % 64))
    if padding[0][1] or padding[1][1]:
        working_image = Image.fromarray(
            np.pad(np.asarray(working_image), (*padding, (0, 0)), mode='edge')
        )
        working_mask = Image.fromarray(np.pad(np.asarray(working_mask), padding))
        working_alpha = Image.fromarray(np.pad(np.asarray(working_alpha), padding))

    restored = predict_fn(working_image, working_mask, working_alpha).crop((0, 0, width, height))
    restored = restored.resize(image.size, Image.Resampling.LANCZOS)
    if composite:
        return Image.composite(restored, image, mask)
    return restored


def load_checkpoint_for_benchmark(
    checkpoint_path: Path,
    device: torch.device,
    use_mask: bool = False,
    clip_denoised: bool = True,
    sample_ot_ode: bool | None = None,
    opaque_dilate: int | None = None,
) -> tuple[torch.nn.Module, I2SBBridge | AlphaAdaptiveBridge, dict[str, Any]]:
    raw_cfg = read_json(checkpoint_path / 'i2sb_config.json')
    if not isinstance(raw_cfg, dict):
        raise TypeError(f'Expected dict in {checkpoint_path / "i2sb_config.json"}')

    is_alpha = raw_cfg.get('bridge_type') == 'alpha_adaptive'
    if is_alpha:
        unet, bridge, i2sb_cfg = build_alpha_adaptive_model(
            checkpoint_path=checkpoint_path,
            device=device,
            dtype=torch.float32,
            sample_ot_ode=sample_ot_ode,
            opaque_dilate=opaque_dilate,
        )
        unet.eval()
        runtime_cfg: dict[str, Any] = {
            'bridge_type': 'alpha_adaptive',
            'checkpoint_path': str(checkpoint_path),
            'cond_x1': bool(i2sb_cfg.get('cond_x1', True)),
            'cond_alpha': bool(i2sb_cfg.get('cond_alpha', True)),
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
            'sample_ot_ode': bridge.sample_ot_ode,
            'ot_ode': bridge.ot_ode,
            'clip_denoised': clip_denoised,
        }
        return unet, bridge, runtime_cfg

    unet, bridge, i2sb_cfg = build_i2sb_model(
        checkpoint_path=checkpoint_path,
        device=device,
        dtype=torch.float32,
    )
    unet.eval()
    runtime_cfg = {
        'bridge_type': 'i2sb',
        'checkpoint_path': str(checkpoint_path),
        'cond_x1': bool(i2sb_cfg.get('cond_x1', False)),
        'ot_ode': bridge.ot_ode,
        'use_mask': use_mask,
        'clip_denoised': clip_denoised,
    }
    return unet, bridge, runtime_cfg


def _parse_optional_bool(val: str | None) -> bool | None:
    if val is None:
        return None
    low = val.strip().lower()
    if low in {'true', '1', 'yes'}:
        return True
    if low in {'false', '0', 'no'}:
        return False
    raise argparse.ArgumentTypeError(f'Invalid boolean value: {val!r}')


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int, nargs='+', default=[1, 2, 4, 8, 16, 32])
    parser.add_argument('--size', type=int, default=512)
    parser.add_argument('--precision', choices=['bf16', 'fp32'], default='bf16')
    parser.add_argument(
        '--use-mask', action='store_true', help='For I2SB inpainting checkpoints (e.g. exp4)'
    )
    parser.add_argument(
        '--use-alpha',
        action='store_true',
        help='Feed continuous alpha where available in manifest (default: binary mask only)',
    )
    parser.add_argument(
        '--no-composite', action='store_true', help='Skip final Image.composite inside mask'
    )
    parser.add_argument('--save-png-steps', type=int, nargs='*', default=[1, 2, 4])
    parser.add_argument('--save-grid-steps', type=int, nargs='*', default=[2])
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--seed-mode', choices=['fixed', 'per-image'], default='fixed')
    parser.add_argument('--warmup', type=int, default=1)
    parser.add_argument(
        '--warmup-mode', choices=['first-image', 'per-shape'], default='first-image'
    )
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--skip-lpips', action='store_true')
    parser.add_argument('--limit', type=int, default=None)
    parser.add_argument('--sample-ot-ode', type=_parse_optional_bool, default=None)
    parser.add_argument('--opaque-dilate', type=int, default=None)
    args = parser.parse_args()

    set_tf32(True)
    torch.set_num_threads(4)
    device = torch.device(args.device)
    if device.type == 'cuda':
        torch.cuda.set_device(device)

    ckpt_path = args.checkpoint
    if not ckpt_path.is_absolute():
        ckpt_path = get_root() / ckpt_path
    manifest_path = args.manifest
    if not manifest_path.is_absolute():
        manifest_path = get_root() / manifest_path

    rows = [json.loads(line) for line in manifest_path.read_text().splitlines() if line.strip()]
    if args.limit is not None:
        rows = rows[: args.limit]

    unet, bridge, runtime_cfg = load_checkpoint_for_benchmark(
        checkpoint_path=ckpt_path,
        device=device,
        use_mask=args.use_mask,
        clip_denoised=True,
        sample_ot_ode=args.sample_ot_ode,
        opaque_dilate=args.opaque_dilate,
    )

    use_bf16 = args.precision == 'bf16' and device.type == 'cuda'

    def autocast_fn() -> Any:
        if use_bf16:
            return torch.autocast(device_type='cuda', dtype=torch.bfloat16)
        return nullcontext()

    lpips_fn: LearnedPerceptualImagePatchSimilarity | None = None
    if not args.skip_lpips:
        lpips_fn = (
            LearnedPerceptualImagePatchSimilarity(
                net_type='alex', reduction='none', normalize=True, sync_on_compute=False
            )
            .to(device)
            .eval()
        )

    args.output.mkdir(parents=True, exist_ok=True)
    save_png_set = set(args.save_png_steps)
    save_grid_set = set(args.save_grid_steps)
    composite = not args.no_composite

    summary_rows: list[dict[str, Any]] = []
    manifest_sha256 = hashlib.sha256(manifest_path.read_bytes()).hexdigest()

    for nfe in args.steps:
        step_dir = args.output / f'nfe_{nfe}'
        step_dir.mkdir(parents=True, exist_ok=True)
        grids_dir = step_dir / 'grids'
        if nfe in save_grid_set:
            grids_dir.mkdir(parents=True, exist_ok=True)

        def predict_fn(
            working_image: Image.Image,
            working_mask: Image.Image,
            working_alpha: Image.Image,
            _nfe: int = nfe,
        ) -> Image.Image:
            corrupted = (
                torch.from_numpy(np.asarray(working_image))
                .permute(2, 0, 1)
                .unsqueeze(0)
                .to(device, dtype=torch.float32)
                .div_(127.5)
                .sub_(1.0)
            )
            if isinstance(bridge, AlphaAdaptiveBridge):
                alpha_t = (
                    torch.from_numpy(np.asarray(working_alpha))
                    .unsqueeze(0)
                    .unsqueeze(0)
                    .to(device, dtype=torch.float32)
                    .div_(255.0)
                )
                out = bridge.sample_adaptive(
                    unet=unet,
                    corrupted=corrupted,
                    alpha=alpha_t,
                    nfe=_nfe,
                    cond_x1=runtime_cfg['cond_x1'],
                    cond_alpha=runtime_cfg['cond_alpha'],
                    clip_denoised=runtime_cfg['clip_denoised'],
                    autocast_fn=autocast_fn,
                )
            else:
                if runtime_cfg['use_mask']:
                    mask_t = (
                        torch.from_numpy(np.asarray(working_mask))
                        .unsqueeze(0)
                        .unsqueeze(0)
                        .to(device, dtype=torch.float32)
                        .div_(255.0)
                    )
                    x1 = corrupted * (1.0 - mask_t) + mask_t * torch.randn_like(corrupted)
                else:
                    mask_t = None
                    x1 = corrupted
                out = bridge.sample(
                    unet=unet,
                    x1=x1,
                    nfe=_nfe,
                    cond_x1=runtime_cfg['cond_x1'],
                    clip_denoised=runtime_cfg['clip_denoised'],
                    mask=mask_t,
                    autocast_fn=autocast_fn,
                )
            rgb = (
                ((out[0].float().clamp(-1.0, 1.0) + 1.0) * 127.5)
                .round()
                .byte()
                .permute(1, 2, 0)
                .cpu()
                .numpy()
            )
            return Image.fromarray(rgb)

        run_meta = {
            'manifest': str(manifest_path),
            'manifest_sha256': manifest_sha256,
            'checkpoint': str(ckpt_path),
            'runtime_cfg': runtime_cfg,
            'size': args.size,
            'steps': nfe,
            'precision': args.precision,
            'use_alpha': args.use_alpha,
            'composite': composite,
            'seed': args.seed,
            'seed_mode': args.seed_mode,
            'warmup': args.warmup,
            'warmup_mode': args.warmup_mode,
            'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else 'cpu',
            'torch': torch.__version__,
        }
        (step_dir / 'run.json').write_text(json.dumps(run_meta, indent=2) + '\n', encoding='utf-8')

        warmed: set[tuple[int, int]] = set()
        results: list[dict[str, Any]] = []
        timings_rows: list[dict[str, Any]] = []

        pbar = tqdm(enumerate(rows), total=len(rows), desc=f'size={args.size} | NFE={nfe}')
        with (step_dir / 'per_image.jsonl').open('w', encoding='utf-8') as log_f:
            for idx, row in pbar:
                source, mask, alpha_img = read_sample(
                    manifest_path.parent, row, use_alpha=args.use_alpha
                )
                scale = args.size / max(source.size)
                padded: tuple[int, int] = (
                    math.ceil(max(1, round(source.width * scale)) / 64) * 64,
                    math.ceil(max(1, round(source.height * scale)) / 64) * 64,
                )
                needs_warmup = (
                    (padded not in warmed) if args.warmup_mode == 'per-shape' else idx == 0
                )
                if needs_warmup and args.warmup > 0:
                    for _ in range(args.warmup):
                        restore_with_bridge(
                            predict_fn, source, mask, args.size, alpha_img, composite=composite
                        )
                    warmed.add(padded)

                seed = (
                    args.seed
                    if args.seed_mode == 'fixed'
                    else args.seed
                    + int(hashlib.sha256(row['id'].encode()).hexdigest()[:8], 16) % 1_000_000
                )
                torch.manual_seed(seed)
                np.random.seed(seed)

                if device.type == 'cuda':
                    torch.cuda.synchronize(device)
                    torch.cuda.reset_peak_memory_stats(device)
                t0 = perf_counter()
                prediction = restore_with_bridge(
                    predict_fn, source, mask, args.size, alpha_img, composite=composite
                )
                if device.type == 'cuda':
                    torch.cuda.synchronize(device)
                seconds = perf_counter() - t0

                pred_np = np.asarray(prediction, dtype=np.float32) / 255.0
                orig_np = np.asarray(source, dtype=np.float32) / 255.0
                area = np.asarray(mask) >= 128
                outside = np.abs(pred_np - orig_np)[~area]

                record: dict[str, Any] = {
                    'id': row['id'],
                    'dataset': row['dataset'],
                    'official_split': row.get('official_split', row.get('split')),
                    'target_sha256': row.get('target_sha256'),
                    'seconds': seconds,
                    'mask_fraction': float(area.mean()),
                    'outside_input_mae': float(outside.mean()) if outside.size else 0.0,
                    'peak_allocated_gb': (
                        torch.cuda.max_memory_allocated(device) / 1e9
                        if device.type == 'cuda'
                        else 0.0
                    ),
                }
                if composite and record['outside_input_mae'] != 0.0:
                    raise AssertionError(
                        f'Compositing changed pixels outside mask for {row["id"]}: '
                        f'{record["outside_input_mae"]}'
                    )

                target_pil: Image.Image | None = None
                if row.get('target'):
                    with Image.open(
                        resolve_manifest_path(manifest_path.parent, row['target'])
                    ) as f:
                        target_pil = f.convert('RGB')
                    target_np = np.asarray(target_pil, dtype=np.float32) / 255.0
                    record.update(compute_image_metrics(pred_np, target_np, area, lpips_fn, device))

                results.append(record)
                timings_rows.append({'id': row['id'], 'seconds': seconds})
                log_f.write(json.dumps(record) + '\n')

                if nfe in save_png_set:
                    prediction.save(step_dir / f'{row["id"]}.png')
                if nfe in save_grid_set:
                    src_t = torch.from_numpy(orig_np).permute(2, 0, 1) * 2.0 - 1.0
                    prd_t = torch.from_numpy(pred_np).permute(2, 0, 1) * 2.0 - 1.0
                    panels = [src_t, prd_t]
                    label = [row['id'], f'NFE={nfe}']
                    if record.get('per_image_masked_psnr_db') is not None:
                        label.append(f'mPSNR={record["per_image_masked_psnr_db"]:.2f}')
                    if record.get('lpips_alex') is not None:
                        label.append(f'LPIPS={record["lpips_alex"]:.4f}')
                    if target_pil is not None:
                        tgt_np = np.asarray(target_pil, dtype=np.float32) / 255.0
                        panels.append(torch.from_numpy(tgt_np).permute(2, 0, 1) * 2.0 - 1.0)
                        label.append('J / restored / x0')
                    else:
                        label.append('J / restored')
                    grid = caption_image(torch.cat(panels, dim=2), ' | '.join(label))
                    to_pil_image(grid).save(grids_dir / f'{row["id"]}.png')

        with (step_dir / 'timings.jsonl').open('w', encoding='utf-8') as tf:
            for tr in timings_rows:
                tf.write(json.dumps(tr) + '\n')

        grouped: dict[str, list[dict[str, Any]]] = {}
        for rec in results:
            label = f'{rec["dataset"]}/{rec["official_split"]}'
            grouped.setdefault(label, []).append(rec)

        metrics_payload = {
            'all': summarize_rows(results),
            'by_dataset': {k: summarize_rows(v) for k, v in sorted(grouped.items())},
        }
        (step_dir / 'metrics.json').write_text(
            json.dumps(metrics_payload, indent=2) + '\n', encoding='utf-8'
        )
        (step_dir / 'COMPLETE').write_text(str(len(results)) + '\n', encoding='utf-8')

        all_m = metrics_payload['all']
        lat = all_m.get('latency_ms', {})
        print(
            f'[size={args.size} | NFE={nfe:2d}] '
            f'mPSNR={all_m["masked_psnr_db"]:.3f} dB | '
            f'PSNR={all_m["psnr_db"]:.3f} dB | '
            f'SSIM={all_m["ssim"]:.4f} | '
            f'LPIPS={all_m["lpips_alex"]:.4f} | '
            f'p50={lat.get("p50", 0.0):.1f} ms | p95={lat.get("p95", 0.0):.1f} ms',
            flush=True,
        )

        flat_row: dict[str, Any] = {
            'size': args.size,
            'nfe': nfe,
            'masked_psnr_db': all_m['masked_psnr_db'],
            'psnr_db': all_m['psnr_db'],
            'ssim': all_m['ssim'],
            'lpips_alex': all_m['lpips_alex'],
            'masked_mae': all_m['masked_mae'],
            'outside_mae': all_m['outside_mae'],
            'p50_ms': lat.get('p50'),
            'p95_ms': lat.get('p95'),
            'mean_ms': lat.get('mean'),
        }
        for ds_key, ds_val in metrics_payload['by_dataset'].items():
            if ds_val.get('masked_psnr_db') is not None:
                slug = ds_key.replace('/', '_')
                flat_row[f'{slug}_mpsnr'] = ds_val['masked_psnr_db']
                flat_row[f'{slug}_lpips'] = ds_val['lpips_alex']
        summary_rows.append(flat_row)

    (args.output / 'summary.json').write_text(
        json.dumps(
            {
                'runtime_cfg': runtime_cfg,
                'size': args.size,
                'precision': args.precision,
                'use_alpha': args.use_alpha,
                'composite': composite,
                'steps': summary_rows,
            },
            indent=2,
        )
        + '\n',
        encoding='utf-8',
    )
    if summary_rows:
        fieldnames = list(summary_rows[0].keys())
        with (args.output / 'summary.csv').open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(summary_rows)


if __name__ == '__main__':
    main()
