"""Download the official Big-LaMa checkpoint and convert it to safetensors.

The original checkpoint from https://github.com/advimman/lama (`big-lama.zip`) is a legacy
PyTorch Lightning 1.2.9 / PyTorch 1.8 `.ckpt` archive that cannot be loaded directly in modern
environments:

- `torch.load(..., weights_only=True)` (default since PyTorch 2.6) rejects pickled
  `pytorch_lightning.*` and `omegaconf.*` globals.
- `torch.load(..., weights_only=False)` fails with `ModuleNotFoundError: pytorch_lightning`
  unless legacy PyTorch Lightning is installed.
- `best.ckpt` (~410 MB) bundles two redundant copies of evaluation networks (`val_evaluator` and
  `test_evaluator`, ~146 MB each) alongside the ~204 MB `FFCResNetGenerator` weights.
- `config.yaml` uses legacy OmegaConf `${env:...}` interpolations removed in OmegaConf 2.3+.

This script:
1. Downloads `big-lama.zip` from the official Hugging Face mirror linked in `advimman/lama`
   (or reads a local `.zip` / `.ckpt` via `--from-local`) and verifies its SHA-256 digest.
2. Reads `best.ckpt` with a restricted allowlist unpickler that stubs out `pytorch_lightning.*`
   and `omegaconf.*` metadata without requiring those packages or executing arbitrary code.
3. Extracts only the `generator.*` weights (`FFCResNetGenerator`, 989 tensors, ~51.1M params),
   strips the `generator.` prefix (unless `--keep-prefix` is passed), and saves them atomically
   to `<output-dir>/model.safetensors` (~204 MB) with provenance metadata.
4. Resolves the `generator` section of `config.yaml` into a clean standalone
   `<output-dir>/config.yaml` compatible with modern OmegaConf / PyYAML.

Output layout (default: <project>/checkpoints/big-lama):

    checkpoints/big-lama/
        model.safetensors   # FFCResNetGenerator state_dict (load via safetensors.torch.load_file)
        config.yaml         # resolved generator architecture config

Usage:
    uv run scripts/download_big_lama.py
    uv run scripts/download_big_lama.py --overwrite
    uv run scripts/download_big_lama.py --output-dir checkpoints/big-lama
    uv run scripts/download_big_lama.py --from-local /path/to/big-lama.zip
    uv run scripts/download_big_lama.py --keep-raw
"""

import argparse
import collections
import hashlib
import os
import pickle
import shutil
import tempfile
import types
import typing
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, ClassVar

import torch
import yaml
from omegaconf import OmegaConf
from safetensors.torch import load_file, save_file
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_OUT_DIR = PROJECT_ROOT / 'checkpoints' / 'big-lama'
DEFAULT_URL = 'https://huggingface.co/smartywu/big-lama/resolve/main/big-lama.zip'

# Verified SHA-256 digests of the official advimman/lama Big-LaMa release (smartywu/big-lama).
EXPECTED_ZIP_SHA256 = 'f1b358ca24093b93a106183b98a3dea6e8ed09f3b43ea7251eb2c81e7b4575f6'
EXPECTED_CKPT_SHA256 = 'fccb7adffd53ec0974ee5503c3731c2c2f1e7e07856fd9228cdcc0b46fd5d423'

WEIGHTS_FILENAME = 'model.safetensors'
CONFIG_FILENAME = 'config.yaml'
GENERATOR_PREFIX = 'generator.'
CHUNK_SIZE = 1024 * 1024  # 1 MiB


# --------------------------------------------------------------------------- #
# Restricted unpickler for legacy PyTorch Lightning checkpoints
# --------------------------------------------------------------------------- #


class _IgnoredMetadata:
    """Inert placeholder for unpickled pytorch_lightning / omegaconf objects we discard."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass

    def __setstate__(self, state: Any) -> None:
        self.__dict__['state'] = state


class _RestrictedCkptUnpickler(pickle.Unpickler):
    """Allowlist unpickler that reconstructs PyTorch tensors without pytorch_lightning."""

    _ALLOWED_GLOBALS: ClassVar[dict[tuple[str, str], Any]] = {
        ('__builtin__', 'dict'): dict,
        ('__builtin__', 'list'): list,
        ('__builtin__', 'long'): int,
        ('builtins', 'dict'): dict,
        ('builtins', 'list'): list,
        ('builtins', 'int'): int,
        ('collections', 'OrderedDict'): collections.OrderedDict,
        ('collections', 'defaultdict'): collections.defaultdict,
        ('torch', 'FloatStorage'): torch.FloatStorage,
        ('torch', 'LongStorage'): torch.LongStorage,
        ('torch', 'DoubleStorage'): torch.DoubleStorage,
        ('torch', 'HalfStorage'): torch.HalfStorage,
        ('torch', 'BFloat16Storage'): torch.BFloat16Storage,
        ('torch', 'IntStorage'): torch.IntStorage,
        ('torch', 'ShortStorage'): torch.ShortStorage,
        ('torch', 'ByteStorage'): torch.ByteStorage,
        ('torch', 'BoolStorage'): torch.BoolStorage,
        ('torch._utils', '_rebuild_tensor_v2'): torch._utils._rebuild_tensor_v2,
        ('typing', 'Any'): typing.Any,
    }
    _IGNORED_MODULE_PREFIXES: ClassVar[tuple[str, ...]] = ('pytorch_lightning.', 'omegaconf.')

    def find_class(self, module: str, name: str) -> Any:
        key = (module, name)
        if key in self._ALLOWED_GLOBALS:
            return self._ALLOWED_GLOBALS[key]
        if module.startswith(self._IGNORED_MODULE_PREFIXES):
            return _IgnoredMetadata
        raise pickle.UnpicklingError(f'Disallowed pickle global in checkpoint: {module}.{name}')


class _SafePickleModule(types.ModuleType):
    """Minimal pickle_module facade passed to `torch.load`."""

    Unpickler: ClassVar[type[pickle.Unpickler]] = _RestrictedCkptUnpickler

    @staticmethod
    def load(file: Any, **kwargs: Any) -> Any:
        return _RestrictedCkptUnpickler(file).load()


def load_legacy_ckpt(ckpt_path: Path) -> dict[str, Any]:
    """Load a legacy PyTorch Lightning `.ckpt` on CPU without installing pytorch_lightning."""
    safe_pickle = _SafePickleModule('_restricted_ckpt_pickle')
    # weights_only=False is required so torch.load delegates to our allowlisted pickle_module.
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False, pickle_module=safe_pickle)
    if not isinstance(ckpt, dict) or 'state_dict' not in ckpt:
        raise RuntimeError(f'Unexpected checkpoint structure in {ckpt_path}: missing state_dict.')
    return ckpt


# --------------------------------------------------------------------------- #
# Download & integrity helpers
# --------------------------------------------------------------------------- #


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as f:
        while chunk := f.read(CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


def verify_sha256(path: Path, expected: str, label: str) -> str:
    actual = sha256_file(path)
    if actual != expected:
        raise RuntimeError(
            f'SHA-256 mismatch for {label} ({path}):\n  expected: {expected}\n  actual:   {actual}'
        )
    return actual


def download_file(url: str, dst: Path) -> None:
    """Stream-download `url` into `dst` via a temporary `.part` file with a progress bar."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_dst = dst.with_suffix(dst.suffix + '.part')

    req = urllib.request.Request(url, headers={'User-Agent': 'alpha-bridge/download_big_lama'})
    try:
        with urllib.request.urlopen(req) as resp, tmp_dst.open('wb') as out:
            content_length = resp.headers.get('Content-Length')
            total = int(content_length) if content_length and content_length.isdigit() else None
            with tqdm(
                total=total,
                unit='B',
                unit_scale=True,
                unit_divisor=1024,
                desc=f'Downloading {dst.name}',
            ) as pbar:
                while chunk := resp.read(CHUNK_SIZE):
                    out.write(chunk)
                    pbar.update(len(chunk))
        os.replace(tmp_dst, dst)
    except BaseException:
        tmp_dst.unlink(missing_ok=True)
        raise


def extract_archive(zip_path: Path, extract_dir: Path) -> tuple[Path, Path | None]:
    """Extract `best.ckpt` and `config.yaml` from `big-lama.zip`."""
    ckpt_out: Path | None = None
    cfg_out: Path | None = None

    with zipfile.ZipFile(zip_path) as zf:
        members = zf.namelist()
        ckpt_members = [m for m in members if m.endswith('.ckpt') and not m.endswith('/')]
        cfg_members = [m for m in members if m.endswith('config.yaml') and not m.endswith('/')]

        if not ckpt_members:
            raise RuntimeError(f'No .ckpt file found inside archive {zip_path}.')

        ckpt_member = next(
            (m for m in ckpt_members if m.endswith('best.ckpt')),
            ckpt_members[0],
        )
        ckpt_out = extract_dir / Path(ckpt_member).name
        with zf.open(ckpt_member) as src, ckpt_out.open('wb') as dst:
            shutil.copyfileobj(src, dst, length=CHUNK_SIZE)

        if cfg_members:
            cfg_out = extract_dir / CONFIG_FILENAME
            with zf.open(cfg_members[0]) as src, cfg_out.open('wb') as dst:
                shutil.copyfileobj(src, dst, length=CHUNK_SIZE)

    return ckpt_out, cfg_out


# --------------------------------------------------------------------------- #
# Conversion
# --------------------------------------------------------------------------- #


def extract_generator_state_dict(
    ckpt: dict[str, Any],
    strip_prefix: bool = True,
) -> dict[str, torch.Tensor]:
    """Extract only generator tensors from the Lightning state_dict as contiguous CPU tensors."""
    raw_sd: dict[str, Any] = ckpt['state_dict']
    gen_sd: dict[str, torch.Tensor] = {}

    for key, value in raw_sd.items():
        if not key.startswith(GENERATOR_PREFIX):
            continue
        if not isinstance(value, torch.Tensor):
            raise TypeError(f'Non-tensor entry under generator state_dict: {key} ({type(value)})')
        if value.is_floating_point() and not torch.isfinite(value).all():
            raise RuntimeError(f'Non-finite values detected in tensor: {key}')
        out_key = key.removeprefix(GENERATOR_PREFIX) if strip_prefix else key
        gen_sd[out_key] = value.detach().cpu().contiguous()

    if not gen_sd:
        raise RuntimeError(
            f'No keys starting with {GENERATOR_PREFIX!r} found in checkpoint state_dict.'
        )

    # safetensors forbids tensors that share the same underlying storage; clone any aliases.
    seen_ptrs: set[int] = set()
    for key, tensor in gen_sd.items():
        ptr = tensor.data_ptr()
        if ptr in seen_ptrs:
            gen_sd[key] = tensor.clone()
        seen_ptrs.add(gen_sd[key].data_ptr())

    return gen_sd


def resolve_generator_config(raw_config_path: Path) -> dict[str, Any]:
    """Resolve `generator` section from big-lama's config.yaml without legacy `${env:...}`."""
    raw_cfg = OmegaConf.load(raw_config_path)
    if not hasattr(raw_cfg, 'generator'):
        raise RuntimeError(f'Missing `generator` section in {raw_config_path}.')

    resolved = OmegaConf.to_container(raw_cfg.generator, resolve=True)
    if not isinstance(resolved, dict):
        raise TypeError(f'Expected mapping for `generator` config, got {type(resolved)}.')
    return {str(k): v for k, v in resolved.items()}


def save_safetensors_atomic(
    state_dict: dict[str, torch.Tensor],
    dst: Path,
    metadata: dict[str, str],
) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_dst = dst.with_suffix(dst.suffix + '.tmp')
    try:
        save_file(state_dict, str(tmp_dst), metadata=metadata)
        os.replace(tmp_dst, dst)
    except BaseException:
        tmp_dst.unlink(missing_ok=True)
        raise


def save_yaml_atomic(data: dict[str, Any], dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_dst = dst.with_suffix(dst.suffix + '.tmp')
    try:
        with tmp_dst.open('w', encoding='utf-8') as f:
            yaml.safe_dump(data, f, sort_keys=False)
        os.replace(tmp_dst, dst)
    except BaseException:
        tmp_dst.unlink(missing_ok=True)
        raise


def verify_saved_safetensors(
    path: Path,
    expected_state_dict: dict[str, torch.Tensor],
) -> None:
    """Reload the written safetensors file and verify exact key, dtype, shape, and value match."""
    loaded = load_file(str(path), device='cpu')
    if set(loaded.keys()) != set(expected_state_dict.keys()):
        raise RuntimeError(
            f'Key mismatch after reloading {path}: '
            f'expected {len(expected_state_dict)}, got {len(loaded)}.'
        )
    for key, expected_tensor in expected_state_dict.items():
        actual_tensor = loaded[key]
        if actual_tensor.dtype != expected_tensor.dtype or not torch.equal(
            actual_tensor, expected_tensor
        ):
            raise RuntimeError(f'Tensor mismatch after reloading {path} for key {key!r}.')


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=DEFAULT_OUT_DIR,
        help=f'Destination directory for converted checkpoint files (default: {DEFAULT_OUT_DIR}).',
    )
    parser.add_argument(
        '--url',
        default=DEFAULT_URL,
        help=f'Download URL for big-lama.zip (default: {DEFAULT_URL}).',
    )
    parser.add_argument(
        '--from-local',
        type=Path,
        default=None,
        help='Convert a local big-lama.zip or best.ckpt instead of downloading.',
    )
    parser.add_argument(
        '--keep-prefix',
        action='store_true',
        help="Keep the original 'generator.' key prefix instead of stripping it.",
    )
    parser.add_argument(
        '--keep-raw',
        action='store_true',
        help='Keep the raw downloaded archive / extracted best.ckpt under <output-dir>/raw/.',
    )
    parser.add_argument(
        '--no-verify',
        action='store_true',
        help='Skip SHA-256 verification of the official archive/checkpoint.',
    )
    parser.add_argument(
        '--overwrite',
        action='store_true',
        help='Overwrite existing converted files in --output-dir.',
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir: Path = args.output_dir
    weights_path = out_dir / WEIGHTS_FILENAME
    config_path = out_dir / CONFIG_FILENAME

    if weights_path.exists() and not args.overwrite:
        print(f'Checkpoint already exists at {weights_path}. Pass --overwrite to re-create it.')
        return

    should_verify = not args.no_verify and (args.from_local is not None or args.url == DEFAULT_URL)
    if args.from_local is not None and not args.from_local.is_file():
        raise SystemExit(f'--from-local file does not exist: {args.from_local}')

    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='big_lama_', dir=out_dir) as tmp_str:
        tmp_dir = Path(tmp_str)
        raw_zip_path: Path | None = None
        raw_cfg_path: Path | None = None

        if args.from_local is not None:
            local_path: Path = args.from_local.resolve()
            if local_path.suffix == '.zip':
                raw_zip_path = local_path
                if should_verify:
                    print(f'Verifying SHA-256 of {raw_zip_path}...')
                    verify_sha256(raw_zip_path, EXPECTED_ZIP_SHA256, 'big-lama.zip')
                print(f'Extracting {raw_zip_path}...')
                ckpt_path, raw_cfg_path = extract_archive(raw_zip_path, tmp_dir)
            else:
                ckpt_path = local_path
                # Check common locations next to a standalone best.ckpt (`models/best.ckpt`).
                for candidate in (
                    ckpt_path.parent / CONFIG_FILENAME,
                    ckpt_path.parent.parent / CONFIG_FILENAME,
                ):
                    if candidate.is_file():
                        raw_cfg_path = candidate
                        break
        else:
            raw_zip_path = tmp_dir / 'big-lama.zip'
            download_file(args.url, raw_zip_path)
            if should_verify:
                print('Verifying SHA-256 of big-lama.zip...')
                verify_sha256(raw_zip_path, EXPECTED_ZIP_SHA256, 'big-lama.zip')
            print('Extracting big-lama.zip...')
            ckpt_path, raw_cfg_path = extract_archive(raw_zip_path, tmp_dir)

        ckpt_sha256 = sha256_file(ckpt_path)
        if should_verify and ckpt_sha256 != EXPECTED_CKPT_SHA256:
            raise RuntimeError(
                f'SHA-256 mismatch for best.ckpt ({ckpt_path}):\n'
                f'  expected: {EXPECTED_CKPT_SHA256}\n'
                f'  actual:   {ckpt_sha256}'
            )

        print(f'Loading legacy checkpoint {ckpt_path.name}...')
        ckpt = load_legacy_ckpt(ckpt_path)
        strip_prefix = not args.keep_prefix
        gen_sd = extract_generator_state_dict(ckpt, strip_prefix=strip_prefix)

        n_params = sum(t.numel() for t in gen_sd.values())
        size_mb = sum(t.numel() * t.element_size() for t in gen_sd.values()) / (1024 * 1024)
        print(
            f'Extracted generator state_dict: {len(gen_sd)} tensors, '
            f'{n_params:,} params ({size_mb:.1f} MiB).'
        )

        metadata = {
            'format': 'pt',
            'source_repo': 'https://github.com/advimman/lama',
            'source_url': f'local:{args.from_local.name}' if args.from_local else args.url,
            'source_ckpt_sha256': ckpt_sha256,
            'architecture': 'FFCResNetGenerator',
            'key_prefix_stripped': GENERATOR_PREFIX if strip_prefix else '',
            'epoch': str(ckpt.get('epoch', '')),
            'global_step': str(ckpt.get('global_step', '')),
            'original_pl_version': str(ckpt.get('pytorch-lightning_version', '')),
        }

        print(f'Saving safetensors to {weights_path}...')
        save_safetensors_atomic(gen_sd, weights_path, metadata=metadata)

        print('Verifying saved safetensors roundtrip...')
        verify_saved_safetensors(weights_path, gen_sd)

        if raw_cfg_path is not None:
            gen_cfg = resolve_generator_config(raw_cfg_path)
            save_yaml_atomic(gen_cfg, config_path)
            print(f'Saved resolved generator config to {config_path}.')

        if args.keep_raw:
            raw_dir = out_dir / 'raw'
            raw_dir.mkdir(parents=True, exist_ok=True)
            if raw_zip_path is not None and raw_zip_path.parent == tmp_dir:
                shutil.move(str(raw_zip_path), raw_dir / raw_zip_path.name)
            if ckpt_path.parent == tmp_dir:
                shutil.move(str(ckpt_path), raw_dir / ckpt_path.name)
            if raw_cfg_path is not None and raw_cfg_path.parent == tmp_dir:
                shutil.move(str(raw_cfg_path), raw_dir / 'config.raw.yaml')
            print(f'Kept raw files under {raw_dir}.')

    print(f'Done. Load with: safetensors.torch.load_file({str(weights_path)!r})')


if __name__ == '__main__':
    main()
