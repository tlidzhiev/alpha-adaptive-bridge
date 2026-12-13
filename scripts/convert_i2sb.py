"""Download and convert pre-trained I2SB checkpoints to diffusers UNet2DModel.

Downloads a checkpoint (NVlabs/I2SB, Google Drive), converts its EMA weights to a
diffusers UNet2DModel in float32, and saves safetensors + configs.

Dependencies are declared in pyproject.toml and managed with uv:

    uv run scripts/convert_i2sb.py sr4x-pool
    uv run scripts/convert_i2sb.py all

Result (per task):
    checkpoints/<task>/
        unet/config.json
        unet/diffusion_pytorch_model.safetensors     (~2.2 GB fp32)
        i2sb_config.json                             (bridge schedule: beta_max, ot_ode, ...)

Usage afterwards:
    from diffusers import UNet2DModel
    unet = UNet2DModel.from_pretrained('checkpoints/sr4x-pool', subfolder='unet')
    # full sampler: pipeline_i2sb.I2SBPipeline.from_converted('checkpoints/sr4x-pool')

Licence of the weights/code: NVIDIA Source Code License for I2SB (non-commercial use).
"""

import argparse
import json
import pathlib
import pickle
import shutil
from pathlib import Path
from typing import Any

import gdown
import torch
from diffusers import UNet2DModel
from gdown.exceptions import DownloadCancelled, DownloadError

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = PROJECT_ROOT / 'checkpoints'

# Google Drive file IDs (from the folders in scripts/download_checkpoint.sh)
# task: (latest.pt id, latest.pt size in bytes, options.pkl id)
CHECKPOINTS: dict[str, tuple[str, int, str]] = {
    'jpeg-5': (
        '1G4ItFBgpAhXUYKpWoSWGikBRaaGTlyeG',
        6634262655,
        '1UamCklk46Ud5aNfRJmI_IWfUVaUCSLbU',
    ),
    'jpeg-10': (
        '1msa7MIxjS4-fBldVDx9-gOyCysDNMrI7',
        6634262655,
        '13_ALm5-WL6eFy3WxzgGqBmPD76pgaXQE',
    ),
    'sr4x-pool': (
        '1-PEPa4RxzC3ulAqx6TjoCAM-5B6Zus4G',
        6634262655,
        '1ZFM0Ebe1WeCrRQ9YbHOTQk8WXO3hmhjS',
    ),
    'sr4x-bicubic': (
        '1SI6xN99b2wlqZlCfHCaGtyaa64XHL532',
        6634262655,
        '1XtSdtAUFtN1xAlDwmmtrrpRjkWHGTPyJ',
    ),
    'blur-uni': (
        '1mhsmYrNtoXP4VHK5SxlCqrSCH8a_oUd5',
        6634262655,
        '1LAQZDeduSaIEMV49q3v_m12WLF_2vy8Y',
    ),
    'blur-gauss': (
        '1c-K7ThZ0kHIMVn0zoQUm4DFDEIsH3OXW',
        6634238911,
        '1erRJIAwFdZXEe5QxypvCN9lDRFkTT6Yd',
    ),
    'inpaint-center': (
        '1LzyTTB5zzgIHsXdRlYHnhntWfks7PZPD',
        6634262655,
        '1YCHcx-Ca6h-kEouqEDfTLI-wKVF_QgkK',
    ),
    'inpaint-freeform1020': (
        '19cMZZ1nLTzG-ZSjvZvE9dhtIX9SqwY9x',
        6634262655,
        '1dhqvB8YRorKZ1BRLjstLiYy9mBhNFUVG',
    ),
    'inpaint-freeform2030': (
        '1x2rcjdy2M2NkKUPtp-pv5v4WwciUVmKU',
        6634262655,
        '1pl1gH5MGcOAhlmXmzUSX_581dkv6KMVO',
    ),
}
DRIVE_FOLDER = 'https://drive.google.com/drive/folders/1sgHF2FjgsAiV7doBeeOiBD8NyQhKutsG'

# ADM-256 uncond hyper-parameters used by I2SB (i2sb/ckpt_util.py).
ADM256: dict[str, Any] = {
    'image_size': 256,
    'num_channels': 256,
    'num_res_blocks': 2,
    'channel_mult': (1, 1, 2, 2, 4, 4),
    'attention_resolutions': (32, 16, 8),
    'num_head_channels': 64,
}
I2SB_KEYS = ('corrupt', 'interval', 'beta_max', 't0', 'T', 'ot_ode', 'cond_x1', 'add_x1_noise')

RESNET_KEY_MAP = {
    'in_layers.0': 'norm1',
    'in_layers.2': 'conv1',
    'emb_layers.1': 'time_emb_proj',
    'out_layers.0': 'norm2',
    'out_layers.3': 'conv2',
    'skip_connection': 'conv_shortcut',
}


# --------------------------------------------------------------------------- #
# Download
# --------------------------------------------------------------------------- #


def gdrive_download(file_id: str, dst: Path, expected_size: int | None = None) -> None:
    """Download a file from Google Drive via gdown and verify its expected byte size."""
    if dst.exists() and (expected_size is None or dst.stat().st_size == expected_size):
        print(f'  [skip] {dst} already downloaded')
        return

    dst.parent.mkdir(parents=True, exist_ok=True)
    print(f'  downloading {dst.name} (id={file_id}) ...')
    try:
        gdown.download(id=file_id, output=str(dst), quiet=False, resume=True)
    except (DownloadError, DownloadCancelled, OSError) as err:
        raise SystemExit(
            f'\nDownload of {dst.name} failed: {err}\n'
            f'Google Drive may be rate-limiting this file. Retry later, or download it in a '
            f'browser:\n'
            f'  https://drive.google.com/file/d/{file_id}/view\n'
            f'  (all checkpoints: {DRIVE_FOLDER})\n'
            f'then put it at {dst} and rerun the same command (or use --from-dir).'
        ) from err

    if expected_size is not None and dst.stat().st_size != expected_size:
        raise SystemExit(
            f'{dst} has {dst.stat().st_size} bytes, expected {expected_size}: incomplete '
            f'download, rerun to resume.'
        )


# --------------------------------------------------------------------------- #
# Conversion
# --------------------------------------------------------------------------- #


def load_options(path: Path) -> dict[str, Any]:
    """Load options.pkl (pickled argparse.Namespace + pathlib paths); allow only those classes."""

    class RestrictedUnpickler(pickle.Unpickler):
        def find_class(self, module: str, name: str) -> Any:
            if (module, name) == ('argparse', 'Namespace'):
                return argparse.Namespace
            if module == 'pathlib':
                return pathlib.PurePosixPath
            raise pickle.UnpicklingError(f'refusing to load {module}.{name}')

    with path.open('rb') as f:
        return vars(RestrictedUnpickler(f).load())


def diffusers_config(
    image_size: int,
    num_channels: int,
    num_res_blocks: int,
    channel_mult: tuple[int, ...],
    attention_resolutions: tuple[int, ...],
    num_head_channels: int,
    in_channels: int = 3,
    out_channels: int = 3,
) -> tuple[dict[str, Any], list[bool]]:
    """Build a diffusers UNet2DModel config matching the ADM architecture."""
    attn_ds = {image_size // res for res in attention_resolutions}
    attn_levels = [(2**level) in attn_ds for level in range(len(channel_mult))]
    cfg: dict[str, Any] = {
        'sample_size': image_size,
        'in_channels': in_channels,
        'out_channels': out_channels,
        'layers_per_block': num_res_blocks,
        'block_out_channels': [num_channels * mult for mult in channel_mult],
        'down_block_types': [
            'AttnDownBlock2D' if has_attn else 'ResnetDownsampleBlock2D' for has_attn in attn_levels
        ],
        'up_block_types': [
            'AttnUpBlock2D' if has_attn else 'ResnetUpsampleBlock2D'
            for has_attn in reversed(attn_levels)
        ],
        'attention_head_dim': num_head_channels,
        'resnet_time_scale_shift': 'scale_shift',  # ADM use_scale_shift_norm
        'downsample_type': 'resnet',
        'upsample_type': 'resnet',  # ADM resblock_updown
        'norm_num_groups': 32,
        'attn_norm_num_groups': 32,
        'norm_eps': 1e-5,
        'flip_sin_to_cos': True,
        'freq_shift': 0,
        'time_embedding_type': 'positional',
    }
    return cfg, attn_levels


def _resnet(
    sd: dict[str, torch.Tensor],
    out: dict[str, torch.Tensor],
    src: str,
    dst: str,
) -> None:
    for src_key, dst_key in RESNET_KEY_MAP.items():
        for param in ('weight', 'bias'):
            key = f'{src}.{src_key}.{param}'
            if key in sd:
                out[f'{dst}.{dst_key}.{param}'] = sd[key]


def _attn(
    sd: dict[str, torch.Tensor],
    out: dict[str, torch.Tensor],
    src: str,
    dst: str,
    head_dim: int,
) -> None:
    out[f'{dst}.group_norm.weight'] = sd[f'{src}.norm.weight']
    out[f'{dst}.group_norm.bias'] = sd[f'{src}.norm.bias']
    weight = sd[f'{src}.qkv.weight'].squeeze(-1)
    bias = sd[f'{src}.qkv.bias']
    channels = weight.shape[1]
    num_heads = channels // head_dim
    # guided-diffusion QKVAttentionLegacy layout: [head][q|k|v][d]
    weight = weight.reshape(num_heads, 3, head_dim, channels)
    bias = bias.reshape(num_heads, 3, head_dim)
    for idx, name in enumerate(('to_q', 'to_k', 'to_v')):
        out[f'{dst}.{name}.weight'] = weight[:, idx].reshape(channels, channels).contiguous()
        out[f'{dst}.{name}.bias'] = bias[:, idx].reshape(channels).contiguous()
    out[f'{dst}.to_out.0.weight'] = sd[f'{src}.proj_out.weight'].squeeze(-1)
    out[f'{dst}.to_out.0.bias'] = sd[f'{src}.proj_out.bias']


def convert_adm_state_dict(
    sd: dict[str, torch.Tensor],
    num_res_blocks: int,
    attn_levels: list[bool],
    head_dim: int,
) -> dict[str, torch.Tensor]:
    """Map an ADM UNet state dict to diffusers UNet2DModel parameter names."""
    out: dict[str, torch.Tensor] = {}
    num_levels = len(attn_levels)

    def copy_pair(src: str, dst: str) -> None:
        for param in ('weight', 'bias'):
            out[f'{dst}.{param}'] = sd[f'{src}.{param}']

    copy_pair('time_embed.0', 'time_embedding.linear_1')
    copy_pair('time_embed.2', 'time_embedding.linear_2')
    copy_pair('input_blocks.0.0', 'conv_in')

    block_idx = 1
    for level in range(num_levels):
        for res_idx in range(num_res_blocks):
            _resnet(
                sd, out, f'input_blocks.{block_idx}.0', f'down_blocks.{level}.resnets.{res_idx}'
            )
            if attn_levels[level]:
                _attn(
                    sd,
                    out,
                    f'input_blocks.{block_idx}.1',
                    f'down_blocks.{level}.attentions.{res_idx}',
                    head_dim,
                )
            block_idx += 1
        if level != num_levels - 1:
            _resnet(sd, out, f'input_blocks.{block_idx}.0', f'down_blocks.{level}.downsamplers.0')
            block_idx += 1

    _resnet(sd, out, 'middle_block.0', 'mid_block.resnets.0')
    _attn(sd, out, 'middle_block.1', 'mid_block.attentions.0', head_dim)
    _resnet(sd, out, 'middle_block.2', 'mid_block.resnets.1')

    block_idx = 0
    for up_idx, level in enumerate(reversed(range(num_levels))):
        for res_idx in range(num_res_blocks + 1):
            _resnet(
                sd, out, f'output_blocks.{block_idx}.0', f'up_blocks.{up_idx}.resnets.{res_idx}'
            )
            sub_idx = 1
            if attn_levels[level]:
                _attn(
                    sd,
                    out,
                    f'output_blocks.{block_idx}.1',
                    f'up_blocks.{up_idx}.attentions.{res_idx}',
                    head_dim,
                )
                sub_idx = 2
            if res_idx == num_res_blocks and level != 0:
                _resnet(
                    sd,
                    out,
                    f'output_blocks.{block_idx}.{sub_idx}',
                    f'up_blocks.{up_idx}.upsamplers.0',
                )
            block_idx += 1

    copy_pair('out.0', 'conv_norm_out')
    copy_pair('out.2', 'conv_out')
    return out


def load_adm_weights(ckpt_path: Path) -> dict[str, torch.Tensor]:
    """Load EMA ADM state dict from I2SB latest.pt as float32 tensors."""
    try:
        ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False, mmap=True)
    except RuntimeError:
        ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)

    net = {k.removeprefix('diffusion_model.'): v.float() for k, v in ckpt['net'].items()}
    shadow = (ckpt.get('ema') or {}).get('shadow_params')
    if shadow is None:
        raise ValueError(f'No EMA weights (ema.shadow_params) found in {ckpt_path}')

    names = list(net.keys())
    if len(names) != len(shadow):
        raise ValueError(f'EMA/param count mismatch: {len(shadow)} vs {len(names)}')
    for name, param in zip(names, shadow, strict=True):
        if net[name].shape != param.shape:
            raise ValueError(f'EMA shape mismatch at {name}: {param.shape} vs {net[name].shape}')
        net[name] = param.float()
    return net


def convert(raw_dir: Path, out_dir: Path) -> None:
    """Convert raw I2SB checkpoint files in raw_dir into a diffusers UNet2DModel at out_dir."""
    opt = load_options(raw_dir / 'options.pkl')
    i2sb_cfg = {k: opt[k] for k in I2SB_KEYS if k in opt}
    cfg, attn_levels = diffusers_config(**ADM256, in_channels=6 if opt.get('cond_x1') else 3)

    print(f'  converting {raw_dir / "latest.pt"} (EMA) ...')
    sd = convert_adm_state_dict(
        load_adm_weights(raw_dir / 'latest.pt'),
        ADM256['num_res_blocks'],
        attn_levels,
        ADM256['num_head_channels'],
    )
    unet = UNet2DModel(**cfg).float()  # ty:ignore[missing-union-attribute]
    unet.load_state_dict(sd, strict=True)
    del sd

    out_dir.mkdir(parents=True, exist_ok=True)
    unet.save_pretrained(out_dir / 'unet', safe_serialization=True)
    (out_dir / 'i2sb_config.json').write_text(json.dumps(i2sb_cfg, indent=2))
    num_params = sum(p.numel() for p in unet.parameters())
    print(f'  saved {out_dir}  ({num_params / 1e6:.1f}M params, fp32)  {i2sb_cfg}')
    del unet


def verify(out_dir: Path) -> None:
    """Reload with diffusers and run one forward pass at a small resolution."""
    unet = UNet2DModel.from_pretrained(out_dir, subfolder='unet', torch_dtype=torch.float32).eval()
    assert next(unet.parameters()).dtype == torch.float32
    with torch.no_grad():
        x = torch.zeros(1, unet.config.in_channels, 64, 64)  # ty:ignore[missing-union-attribute]
        y = unet(x, torch.tensor([500.0])).sample
    assert y.shape == (1, 3, 64, 64) and torch.isfinite(y).all()
    print('  [ok] reloaded with UNet2DModel.from_pretrained and ran a forward pass')


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        'tasks',
        nargs='+',
        choices=[*CHECKPOINTS, 'all'],
        help='checkpoint(s) to fetch',
    )
    parser.add_argument(
        '--out-dir',
        type=Path,
        default=DEFAULT_OUT_DIR,
        help='where converted diffusers checkpoints are saved (default: %(default)s)',
    )
    parser.add_argument(
        '--cache-dir',
        type=Path,
        default=None,
        help='where the raw latest.pt / options.pkl are downloaded (default: <out-dir>/<task>/raw)',
    )
    parser.add_argument(
        '--from-dir',
        type=Path,
        default=None,
        help='skip download: folder that already has <task>/latest.pt and options.pkl '
        '(e.g. results/ from scripts/download_checkpoint.sh)',
    )
    parser.add_argument(
        '--keep-raw',
        action='store_true',
        help='keep the 6.6 GB latest.pt after conversion',
    )
    parser.add_argument('--no-verify', action='store_true')
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    tasks = list(CHECKPOINTS) if 'all' in args.tasks else args.tasks

    for task in tasks:
        print(f'=== {task} ===')
        out = args.out_dir / task
        if (out / 'unet' / 'diffusion_pytorch_model.safetensors').exists():
            print(f'  [skip] {out} already converted')
            continue

        if args.from_dir:
            raw = args.from_dir / task
        else:
            raw = (args.cache_dir / task) if args.cache_dir else (out / 'raw')
            latest_id, latest_size, options_id = CHECKPOINTS[task]
            probe = next((p for p in (raw, raw.parent, args.out_dir) if p.exists()), Path('.'))
            free = shutil.disk_usage(probe).free
            if not (raw / 'latest.pt').exists() and free < latest_size + 3e9:
                raise SystemExit(
                    f'Not enough disk space: need ~{(latest_size + 3e9) / 1e9:.1f} GB, '
                    f'have {free / 1e9:.1f} GB'
                )
            gdrive_download(options_id, raw / 'options.pkl')
            gdrive_download(latest_id, raw / 'latest.pt', latest_size)

        convert(raw, out)
        if not args.no_verify:
            verify(out)

        if not args.keep_raw and not args.from_dir:
            shutil.rmtree(raw)
            if args.cache_dir and args.cache_dir.exists() and not any(args.cache_dir.iterdir()):
                args.cache_dir.rmdir()
            print(f'  removed raw checkpoint {raw}')


if __name__ == '__main__':
    main()
