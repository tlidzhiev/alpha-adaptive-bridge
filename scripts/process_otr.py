"""Build the OTR watermark removal dataset: split, clean images, fixed watermarks.

Stages, run for every split:
1. Split. Downloads the `train` split of cyberagent/OTR from the Hugging Face Hub, takes the
   `gt_image` column and splits it into train/val with a fixed seed.
2. Clean. Center-crops every image to a square and resizes it to a 512x512 JPEG.
3. Watermarks. Overlays synthetic watermarks and contacts on the clean images with
   `WatermarkGenerator` (scripts/watermark_gen.py) and stores the result with exact ground truth.
   Every epoch and every run then sees exactly the same samples, so experiments are comparable.
4. Upload (optional, `--push-to-hub`). Packs every split into Parquet shards and uploads it to a
   Hugging Face dataset repo (default: tlidzhiev/otr-watermarks, private unless `--public`).
   Images are stored as their original PNG/JPEG bytes, without re-encoding. One row per sample:
   name, clean, corrupted, alpha, watermark, seed, scenario, alpha_coverage.

Output layout (default root: <project>/data/otr), one directory per split:

    <output-dir>/<split>/
        clean/000123.jpg       # clean image X (target); file name = row index in OTR
        corrupted/000123.png   # image with watermarks J, lossless PNG (JPEG artifacts are
                               # already baked in by the generator's degradations)
        alpha/000123.png       # ground-truth alpha, 8-bit grayscale PNG, alpha = value / 255
        watermark/000123.png   # ground-truth watermark color W, 8-bit RGB PNG, W = value / 255;
                               # zero (undefined) where alpha == 0
        clean_manifest.csv     # orig_idx, w, h, status for every OTR row of the split
        manifest.csv           # name, clean_file, seed, scenario, alpha_coverage
        meta.json              # generation parameters and logos used

The val split has 1000 images, train has the rest.

Clean manifest statuses:
    ok         image was processed and saved
    skipped    output file already exists (re-running the script resumes the work)
    too_small  shorter side is below 384 px, image is not saved
    error      image could not be decoded

GT follows the alpha-blending model J = (1 - alpha) * X + alpha * W. alpha and W describe the
blend BEFORE degradations, so `corrupted` also contains JPEG/downscale artifacts that the model is
not expected to explain with (alpha, W).

Every image gets its own watermark seed derived from `--seed` and the file name, so the result
does not depend on the order of files or on the number of workers. Generation also depends on the
available logos and the Pillow version (built-in font, JPEG encoder).

Re-running: the clean stage resumes and skips existing images. The watermark stage refuses to
overwrite an existing set unless `--overwrite` is passed; it never deletes clean images.

Disk usage: about 0.5 MB per sample (one JPEG plus three PNGs), tens of gigabytes for train.

Usage:
    uv run scripts/process_otr.py
    uv run scripts/process_otr.py --splits val
    uv run scripts/process_otr.py --seed 42 --logos-dir assets/logos --num-workers 8
    uv run scripts/process_otr.py --overwrite
    uv run scripts/process_otr.py --token hf_xxx
    uv run scripts/process_otr.py --push-to-hub              # build, then upload (private)
    uv run scripts/process_otr.py --push-only --public       # upload already built splits

The Hugging Face token can be omitted if HF_TOKEN is set or `huggingface-cli login` was run.
Uploading needs a token with write access.
"""

import argparse
import csv
import io
import json
import multiprocessing as mp
import os
import shutil
import zlib
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import PIL
from datasets import Dataset, Features, Value, load_dataset
from datasets import Image as HFImage
from PIL import Image, ImageFile, PngImagePlugin
from tqdm import tqdm
from watermark_gen import WatermarkGenerator, save_alpha, save_watermark

# Module-level code also runs in worker processes (fork inherits it, spawn re-imports the module),
# so there is no need to repeat these settings inside the worker functions.
PngImagePlugin.MAX_TEXT_CHUNK = 100 * 1024 * 1024  # ty:ignore[invalid-assignment]
ImageFile.LOAD_TRUNCATED_IMAGES = True  # ty:ignore[invalid-assignment]
Image.MAX_IMAGE_PIXELS = None  # do not fail with DecompressionBombError on very large images

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET = 'cyberagent/OTR'
DEFAULT_OUT_ROOT = PROJECT_ROOT / 'data' / 'otr'
DEFAULT_SEED = 42
DEFAULT_REPO_ID = 'tlidzhiev/otr-watermarks'
SPLITS = ('train', 'val')
TARGET = 512
MIN_SIDE = 384
VAL_SIZE = 1000
JPEG_QUALITY = 95
ALPHA_ACTIVE_THRESHOLD = 0.02

CLEAN_DIR = 'clean'
CLEAN_MANIFEST_FILE = 'clean_manifest.csv'
WATERMARK_SUBDIRS = ('corrupted', 'alpha', 'watermark')
MANIFEST_FILE = 'manifest.csv'
META_FILE = 'meta.json'

# Errors Pillow raises on corrupt or unsupported image data:
# OSError covers UnidentifiedImageError, truncated files and decoder failures;
# ValueError covers oversized PNG text chunks; SyntaxError and EOFError come from some format plugins.
DECODE_ERRORS = (OSError, ValueError, SyntaxError, EOFError)

# Per-worker state of the watermark stage, set once by _init_watermark_worker.
_generator: WatermarkGenerator | None = None
_split_dir: Path | None = None
_base_seed: int = DEFAULT_SEED


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=DEFAULT_OUT_ROOT,
        help='Root for the splits, <output-dir>/<split> (default: <project>/data/otr).',
    )
    parser.add_argument(
        '--splits',
        nargs='+',
        choices=SPLITS,
        default=list(SPLITS),
        help='Splits to build (default: %(default)s).',
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=DEFAULT_SEED,
        help='Seed for the train/val split and the base seed for watermarks '
        '(default: %(default)s).',
    )
    parser.add_argument(
        '--token',
        type=str,
        default=None,
        help='Hugging Face token. If omitted, huggingface_hub falls back to the HF_TOKEN env var '
        'or the token saved by `huggingface-cli login`.',
    )
    parser.add_argument(
        '--logos-dir',
        type=str,
        default=None,
        help='Directory with .png logos. If omitted, only text watermarks are generated.',
    )
    parser.add_argument(
        '--degrade-clean',
        action='store_true',
        help='Apply JPEG/downscale degradations to the "clean" scenario too.',
    )
    parser.add_argument(
        '--num-workers',
        type=int,
        default=os.cpu_count() or 1,
        help='Number of worker processes (default: %(default)s).',
    )
    parser.add_argument(
        '--overwrite',
        action='store_true',
        help='Regenerate watermarks of a split that already has them (clean images are kept).',
    )
    parser.add_argument(
        '--push-to-hub',
        action='store_true',
        help='Upload the built splits to the Hugging Face Hub at the end.',
    )
    parser.add_argument(
        '--push-only',
        action='store_true',
        help='Skip building and only upload splits that are already on disk.',
    )
    parser.add_argument(
        '--repo-id',
        type=str,
        default=DEFAULT_REPO_ID,
        help='Hugging Face dataset repo to upload to (default: %(default)s).',
    )
    parser.add_argument(
        '--public',
        action='store_true',
        help='Create the repo as public. By default it is private. Has no effect on a repo '
        'that already exists; change its visibility in the repo settings.',
    )
    return parser.parse_args()


# --------------------------------------------------------------------------- #
# Clean stage
# --------------------------------------------------------------------------- #


def to_rgb(im: Image.Image) -> Image.Image:
    """Convert to RGB with proper alpha handling (otherwise transparent pixels turn into garbage/black)."""
    if im.mode in ('RGBA', 'LA', 'PA') or (im.mode == 'P' and 'transparency' in im.info):
        im = im.convert('RGBA')
        bg = Image.new('RGB', im.size, (255, 255, 255))
        bg.paste(im, mask=im.getchannel('A'))
        return bg
    return im if im.mode == 'RGB' else im.convert('RGB')


def center_square(w: int, h: int) -> tuple[float, float, float, float]:
    s = min(w, h)
    left, top = (w - s) / 2, (h - s) / 2
    return (left, top, left + s, top + s)


def clean_file_name(idx: int) -> str:
    return f'{idx:06d}.jpg'


def process_clean(example: dict[str, Any], out_dir: str) -> dict[str, Any]:
    idx = int(example['orig_idx'])
    out_path = Path(out_dir) / clean_file_name(idx)
    meta: dict[str, Any] = {'orig_idx': idx, 'w': -1, 'h': -1}

    try:
        img = example['gt_image']
        src = io.BytesIO(img['bytes']) if img['bytes'] is not None else img['path']
        with Image.open(src) as im:  # open is lazy: it only reads the header
            w, h = im.size
            meta.update(w=w, h=h)
            if min(w, h) < MIN_SIDE:  # check BEFORE decoding pixels
                return {**meta, 'status': 'too_small'}
            # Resumability: skip files that were already processed.
            if out_path.exists():
                return {**meta, 'status': 'skipped'}

            # For JPEG: decode directly at a reduced scale (1/2, 1/4, 1/8) via DCT.
            # Guarantees size >= TARGET; no-op for PNG and other formats.
            im.draft('RGB', (TARGET, TARGET))
            im = to_rgb(im)

            # Crop + resize in a single call; reducing_gap first downscales quickly by an integer factor,
            # then finishes with LANCZOS: noticeably faster at almost the same quality.
            box = center_square(*im.size)
            out = im.resize((TARGET, TARGET), Image.Resampling.LANCZOS, box=box, reducing_gap=3.0)
    except DECODE_ERRORS:
        return {**meta, 'status': 'error'}

    # Atomic write: an interrupted run will not leave broken JPEGs behind.
    tmp = out_path.with_suffix('.tmp')
    out.save(tmp, format='JPEG', quality=JPEG_QUALITY, subsampling=0)
    os.replace(tmp, out_path)
    return {**meta, 'status': 'ok'}


def build_clean(ds: Any, indices: np.ndarray, split_dir: Path, num_workers: int) -> list[Path]:
    """Process the clean images of a split; returns the paths of all usable images."""
    subset = ds.select(indices)
    clean_dir = split_dir / CLEAN_DIR
    clean_dir.mkdir(parents=True, exist_ok=True)
    res = subset.map(
        process_clean,
        fn_kwargs={'out_dir': str(clean_dir)},
        remove_columns=subset.column_names,
        num_proc=num_workers,
        keep_in_memory=True,
        desc=f'Processing clean ({split_dir.name})',
    )
    # Manifest: which file came from which row, original size, status. Handy for debugging and filtering.
    res.to_csv(str(split_dir / CLEAN_MANIFEST_FILE), index=False)
    print(f'{split_dir.name} clean:', dict(Counter(res['status'])))

    # Only images produced by this or a previous run, not stale files left in the folder.
    return [
        clean_dir / clean_file_name(idx)
        for idx, status in zip(res['orig_idx'], res['status'], strict=True)
        if status in ('ok', 'skipped')
    ]


# --------------------------------------------------------------------------- #
# Watermark stage
# --------------------------------------------------------------------------- #


def image_seed(base_seed: int, name: str) -> int:
    """Per-image seed that depends only on the base seed and the file name."""
    return int(np.random.SeedSequence([base_seed, zlib.crc32(name.encode())]).generate_state(1)[0])


def watermark_outputs(split_dir: Path) -> list[Path]:
    """Everything the watermark stage writes; clean images are not included."""
    return [split_dir / name for name in (*WATERMARK_SUBDIRS, MANIFEST_FILE, META_FILE)]


def prepare_watermark_dirs(split_dir: Path) -> None:
    # Remove only what the watermark stage creates; clean images stay.
    for p in watermark_outputs(split_dir):
        if p.is_dir():
            shutil.rmtree(p)
        elif p.exists():
            p.unlink()
    for name in WATERMARK_SUBDIRS:
        (split_dir / name).mkdir(parents=True, exist_ok=True)


def _init_watermark_worker(
    logos_dir: str | None, degrade_clean: bool, split_dir: Path, base_seed: int
) -> None:
    global _generator, _split_dir, _base_seed
    _generator = WatermarkGenerator(logos_dir=logos_dir, degrade_clean=degrade_clean)
    _split_dir = split_dir
    _base_seed = base_seed


def process_watermark(path: Path) -> dict[str, Any]:
    """Generate and store one sample; returns its manifest row."""
    assert _generator is not None and _split_dir is not None
    name = path.stem
    seed = image_seed(_base_seed, name)
    with Image.open(path) as im:
        clean = im.convert('RGB')

    sample = _generator(clean, seed=seed)
    alpha: np.ndarray = sample['alpha']

    sample['corrupted'].save(_split_dir / 'corrupted' / f'{name}.png')
    save_alpha(alpha, _split_dir / 'alpha' / f'{name}.png')
    save_watermark(sample['watermark'], _split_dir / 'watermark' / f'{name}.png')
    return {
        'name': name,
        'clean_file': path.name,
        'seed': seed,
        'scenario': sample['scenario'],
        'alpha_coverage': round(float((alpha > ALPHA_ACTIVE_THRESHOLD).mean()), 6),
    }


def build_watermarks(paths: list[Path], split_dir: Path, args: argparse.Namespace) -> None:
    if not paths:
        raise SystemExit(f'No clean images in {split_dir / CLEAN_DIR}')

    prepare_watermark_dirs(split_dir)

    initargs = (args.logos_dir, args.degrade_clean, split_dir, args.seed)
    with mp.Pool(args.num_workers, initializer=_init_watermark_worker, initargs=initargs) as pool:
        rows = list(
            tqdm(
                pool.imap(process_watermark, paths, chunksize=16),
                total=len(paths),
                desc=f'Generating watermarks ({split_dir.name})',
            )
        )

    with (split_dir / MANIFEST_FILE).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    logos = sorted(Path(args.logos_dir).rglob('*.png')) if args.logos_dir else []
    meta = {
        'seed': args.seed,
        'split': split_dir.name,
        'num_images': len(rows),
        'degrade_clean': args.degrade_clean,
        'pillow_version': PIL.__version__,
        'logos_dir': args.logos_dir,
        'logos': [p.name for p in logos],
    }
    (split_dir / META_FILE).write_text(json.dumps(meta, indent=2, ensure_ascii=False))

    print(f'{split_dir.name} watermarks:', dict(Counter(row['scenario'] for row in rows)))
    print(f'Saved {len(rows)} samples to {split_dir}')


# --------------------------------------------------------------------------- #
# Upload stage
# --------------------------------------------------------------------------- #

HUB_FEATURES = Features(
    {
        'name': Value('string'),
        'clean': HFImage(),
        'corrupted': HFImage(),
        'alpha': HFImage(),
        'watermark': HFImage(),
        'seed': Value('int64'),
        'scenario': Value('string'),
        'alpha_coverage': Value('float32'),
    }
)


def build_hub_split(split_dir: Path) -> Dataset:
    """Pack a built split into a Dataset; images are referenced by path and embedded on upload."""
    manifest = split_dir / MANIFEST_FILE
    if not manifest.is_file():
        raise SystemExit(f'{manifest} not found; build the split before uploading it.')
    with manifest.open(newline='') as f:
        rows = list(csv.DictReader(f))

    columns: dict[str, list[Any]] = {
        'name': [r['name'] for r in rows],
        'clean': [str(split_dir / CLEAN_DIR / r['clean_file']) for r in rows],
        'corrupted': [str(split_dir / 'corrupted' / f'{r["name"]}.png') for r in rows],
        'alpha': [str(split_dir / 'alpha' / f'{r["name"]}.png') for r in rows],
        'watermark': [str(split_dir / 'watermark' / f'{r["name"]}.png') for r in rows],
        'seed': [int(r['seed']) for r in rows],
        'scenario': [r['scenario'] for r in rows],
        'alpha_coverage': [float(r['alpha_coverage']) for r in rows],
    }
    return Dataset.from_dict(columns, features=HUB_FEATURES)


def push_to_hub(splits: list[str], out_root: Path, args: argparse.Namespace) -> None:
    for split in splits:
        ds = build_hub_split(out_root / split)
        # Pushing one split at a time replaces only that split and keeps the others in the repo.
        ds.push_to_hub(
            args.repo_id,
            split=split,
            private=not args.public,
            token=args.token,
            commit_message=f'Upload {split} split (seed={args.seed})',
            num_proc=args.num_workers,
        )
        print(
            f'Uploaded {split} ({len(ds)} samples) to https://huggingface.co/datasets/{args.repo_id}'
        )


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #


def main() -> None:
    args = parse_args()
    out_root: Path = args.output_dir

    if args.push_only:
        push_to_hub(args.splits, out_root, args)
        return

    # Fail before the long clean stage, not after it.
    if not args.overwrite:
        for split in args.splits:
            if any(p.exists() for p in watermark_outputs(out_root / split)):
                raise SystemExit(
                    f'{out_root / split} already has watermarks; pass --overwrite to regenerate them.'
                )

    # Load only the needed split and drop all other columns right away.
    ds = load_dataset(DATASET, split='train', token=args.token)
    ds = ds.select_columns(['gt_image']).cast_column('gt_image', HFImage(decode=False))
    ds = ds.add_column('orig_idx', np.arange(len(ds)))

    # Same permutation that ds.shuffle(seed=seed) uses internally => same val set for a given seed.
    # Indices are sorted so that Arrow reads are nearly sequential instead of random across the file.
    perm = np.random.default_rng(args.seed).permutation(len(ds))
    split_indices: dict[str, np.ndarray] = {
        'val': np.sort(perm[:VAL_SIZE]),
        'train': np.sort(perm[VAL_SIZE:]),
    }

    for split in args.splits:
        split_dir = out_root / split
        clean_paths = build_clean(ds, split_indices[split], split_dir, args.num_workers)
        build_watermarks(clean_paths, split_dir, args)

    if args.push_to_hub:
        push_to_hub(args.splits, out_root, args)


if __name__ == '__main__':
    main()
