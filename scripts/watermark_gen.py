"""Synthetic watermark generator used by scripts/process_otr.py.

Watermarks follow the alpha-blending model J = (1 - alpha) * X + alpha * W, where X is the clean
image, alpha is the per-pixel opacity and W is the per-pixel watermark color. The generator returns
exact ground truth for both alpha and W.

Text is rendered with Pillow's built-in font, which covers Latin only, so all generated text is
Latin for now.
"""

import io
import math
import random
import string
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

type Font = ImageFont.FreeTypeFont | ImageFont.ImageFont

WATERMARK_WORDS = ('SHOP', 'STORE', 'OFFICIAL', 'AUTO', 'MARKET', 'REALTY', 'SALE')
DOMAINS = ('ru', 'com', 'net', 'shop', 'store', 'online', 'pro', 'su')
SCENARIOS = ('clean', 'semi', 'opaque', 'combined')

# Below this alpha the watermark color W is undefined and set to 0.
ALPHA_EPS = 1e-6

_PROBE = ImageDraw.Draw(Image.new('L', (1, 1)))


# --------------------------------------------------------------------------- #
# Random text
# --------------------------------------------------------------------------- #


def random_phone(rng: random.Random) -> str:
    op = rng.randint(900, 999)
    p1 = rng.randint(100, 999)
    p2 = rng.randint(10, 99)
    p3 = rng.randint(10, 99)
    templates = [
        f'+7 ({op}) {p1}-{p2}-{p3}',
        f'+7 {op} {p1}-{p2}-{p3}',
        f'8 ({op}) {p1}-{p2}-{p3}',
        f'8-{op}-{p1}-{p2}-{p3}',
        f'+7{op}{p1}{p2}{p3}',
        f'Tel: 8 {op} {p1} {p2} {p3}',
        f'WhatsApp +7 {op} {p1}-{p2}-{p3}',
    ]
    return rng.choice(templates)


def random_link(rng: random.Random) -> str:
    alphabet = string.ascii_lowercase + string.digits
    slug = ''.join(rng.choices(alphabet, k=rng.randint(5, 11)))
    dom = rng.choice(DOMAINS)
    templates = [
        f't.me/{slug}',
        f'@{slug}',
        f'vk.com/{slug}',
        f'www.{slug}.{dom}',
        f'{slug}.{dom}',
        f'wa.me/79{rng.randint(100000000, 999999999)}',
    ]
    return rng.choice(templates)


def random_watermark_text(rng: random.Random) -> str:
    if rng.random() < 0.5:
        return rng.choice(WATERMARK_WORDS)
    word = ''.join(rng.choices(string.ascii_lowercase, k=rng.randint(4, 9)))
    text = f'{word}.{rng.choice(DOMAINS)}'
    return text.upper() if rng.random() < 0.5 else text


# --------------------------------------------------------------------------- #
# Fonts
# --------------------------------------------------------------------------- #


@lru_cache(maxsize=512)
def get_font(size: int) -> Font:
    """Pillow's built-in font at the given size (cached: building it is not free)."""
    return ImageFont.load_default(size=size)


def text_bbox(text: str, font: Font, stroke_width: int = 0) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = _PROBE.textbbox((0, 0), text, font=font, stroke_width=stroke_width)
    return int(x0), int(y0), int(x1), int(y1)


def fit_text_font(
    text: str,
    init_size: int,
    max_width: int,
    stroke_width: int = 0,
    min_size: int = 10,
) -> tuple[Font, tuple[int, int, int, int]]:
    """
    Shrink the font size until the text fits into max_width.

    Returns the font and the text bounding box at the chosen size.
    """
    size = init_size
    font = get_font(size)
    bbox = text_bbox(text, font, stroke_width)

    # Text width is almost linear in font size, so 1-2 iterations are usually enough.
    for _ in range(4):
        tw = bbox[2] - bbox[0]
        if tw <= max_width or size <= min_size:
            break
        size = max(min_size, int(size * max_width / max(tw, 1) * 0.97))
        font = get_font(size)
        bbox = text_bbox(text, font, stroke_width)

    return font, bbox


def rotate_rgba_clean(logo: Image.Image, angle: float) -> Image.Image:
    """
    Rotate an RGBA image without dark halos.

    For non-NEAREST filters Pillow (>= 7) converts RGBA to premultiplied RGBa inside
    rotate/transform, so no manual premultiplication is needed.
    """
    return logo.convert('RGBA').rotate(angle, expand=True, resample=Image.Resampling.BICUBIC)


# --------------------------------------------------------------------------- #
# Layer compositing
# --------------------------------------------------------------------------- #


def _composite_inplace(
    img: np.ndarray,
    alpha_total: np.ndarray,
    color: np.ndarray,
    layer_alpha: np.ndarray,
    y0: int = 0,
    x0: int = 0,
) -> None:
    """
    In-place Porter-Duff "over", restricted to the layer rectangle.

    Parameters
    ----------
    img : np.ndarray
        float32 (H, W, 3) image in [0, 1], updated in place.
    alpha_total : np.ndarray
        float32 (H, W) accumulated alpha, updated in place.
    color : np.ndarray
        Either a single color of shape (3,) or per-pixel RGB with the same (h, w) as layer_alpha.
    layer_alpha : np.ndarray
        float32 (h, w) alpha of the layer.
    y0, x0 : int
        Top-left corner of the layer in image coordinates.
    """
    hh, ww = layer_alpha.shape
    if hh == 0 or ww == 0:
        return
    sub = img[y0 : y0 + hh, x0 : x0 + ww]
    at = alpha_total[y0 : y0 + hh, x0 : x0 + ww]
    a = layer_alpha[..., None]
    sub += (color - sub) * a  # == sub * (1 - a) + color * a
    at += layer_alpha * (1.0 - at)  # == at + a * (1 - at)


def _composite_mask(
    img: np.ndarray,
    alpha_total: np.ndarray,
    mask: Image.Image,
    color: np.ndarray,
    scale: float,
    blur: float = 0.0,
) -> None:
    """Composite a full-frame L mask with the given color, processing only its bounding box."""
    bb = mask.getbbox()
    if bb is None:
        return
    x0, y0, x1, y1 = bb
    if blur > 0:
        r = math.ceil(blur * 3)
        x0, y0 = max(0, x0 - r), max(0, y0 - r)
        x1, y1 = min(mask.width, x1 + r), min(mask.height, y1 + r)
        crop = mask.crop((x0, y0, x1, y1)).filter(ImageFilter.GaussianBlur(radius=blur))
    else:
        crop = mask.crop(bb)
    a = np.asarray(crop, dtype=np.float32) * (scale / 255.0)
    _composite_inplace(img, alpha_total, color, a, y0, x0)


def recover_watermark(
    blended: np.ndarray,
    clean: np.ndarray,
    alpha: np.ndarray,
) -> np.ndarray:
    """
    Recover the watermark color W from the model J = (1 - alpha) * X + alpha * W.

    Every layer is composited with Porter-Duff "over" (_composite_inplace), so after any number of
    layers J = (1 - A) * X + C, where A = alpha_total and C is the accumulated premultiplied color.
    Hence W = (J - (1 - A) * X) / A. It is computed on the float image BEFORE uint8 quantization
    and JPEG/downscale degradations, so the equality is exact up to float32 precision.

    Parameters
    ----------
    blended : np.ndarray
        float32 (H, W, 3) image with watermarks, in [0, 1].
    clean : np.ndarray
        float32 (H, W, 3) clean image, in [0, 1].
    alpha : np.ndarray
        float32 (H, W) accumulated alpha, in [0, 1].

    Returns
    -------
    np.ndarray
        float32 (H, W, 3) watermark color in [0, 1]; 0 where alpha == 0 (W is undefined there).
    """
    premult = blended - clean * (1.0 - alpha)[..., None]
    watermark = np.zeros_like(blended)
    mask = alpha > ALPHA_EPS
    watermark[mask] = premult[mask] / alpha[mask][:, None]
    np.clip(watermark, 0.0, 1.0, out=watermark)
    return watermark


# --------------------------------------------------------------------------- #
# Ground-truth storage
# --------------------------------------------------------------------------- #


def save_alpha(alpha: np.ndarray, path: Path) -> None:
    """Save alpha in [0, 1] as an 8-bit grayscale PNG; its error in J is at most 1 / 510."""
    arr = np.round(np.clip(alpha, 0.0, 1.0) * 255.0).astype(np.uint8)
    Image.fromarray(arr).save(path)


def save_watermark(watermark: np.ndarray, path: Path) -> None:
    """Save W in [0, 1] as an 8-bit RGB PNG; its error in J is at most alpha / 510."""
    arr = np.round(np.clip(watermark, 0.0, 1.0) * 255.0).astype(np.uint8)
    Image.fromarray(arr).save(path)


# --------------------------------------------------------------------------- #
# Difficulty profiles
# --------------------------------------------------------------------------- #

type Range = tuple[float, float]


@dataclass(frozen=True)
class WatermarkConfig:
    """
    Sampling ranges of the generator. Ranges are (low, high) for rng.uniform.

    The defaults are the distribution of the train/val/test splits. Changing them changes the
    generated samples, so the default profile must stay as is to reproduce the published train.
    """

    scenario_probs: tuple[float, float, float, float] = (0.08, 0.27, 0.30, 0.35)
    # Semi-transparent watermarks.
    tiled_prob: float = 0.55  # tiled grid vs single logo/text stamp
    tiled_alpha: Range = (0.08, 0.45)
    tiled_step_x: Range = (1.3, 2.2)  # grid step in text widths
    tiled_step_y: Range = (2.2, 4.0)  # grid step in text heights
    shadow_prob: float = 0.35
    single_alpha: Range = (0.15, 0.65)
    logo_prob: float = 0.5
    # Watermark color: white with p_white, black with p_black, a random color otherwise.
    p_white: float = 0.58
    p_black: float = 0.24
    # Opaque contacts.
    num_contacts: tuple[int, ...] = (1, 2)
    num_contacts_weights: tuple[float, ...] = (0.72, 0.28)
    contact_font_div: tuple[int, int] = (28, 12)  # font size in [w // a, w // b]
    full_opaque_prob: float = 0.65  # chance that an opaque contact uses alpha == 1.0
    # Degradations applied after compositing.
    jpeg_prob: float = 0.55
    jpeg_quality: tuple[int, int] = (55, 95)
    downscale_prob: float = 0.15
    downscale_scale: Range = (0.68, 0.92)


PROFILES: dict[str, WatermarkConfig] = {
    # Train distribution.
    'default': WatermarkConfig(),
    # One clearly visible watermark or one small contact, black/white, no degradations.
    'easy': WatermarkConfig(
        scenario_probs=(0.0, 0.5, 0.5, 0.0),
        tiled_prob=0.3,
        tiled_alpha=(0.2, 0.4),
        tiled_step_x=(1.6, 2.4),
        tiled_step_y=(3.0, 4.5),
        shadow_prob=0.0,
        single_alpha=(0.3, 0.6),
        p_white=0.6,
        p_black=0.4,
        num_contacts=(1,),
        num_contacts_weights=(1.0,),
        contact_font_div=(32, 16),
        jpeg_prob=0.0,
        downscale_prob=0.0,
    ),
    # Mostly combined scenarios: dense tiling, faint and strong alpha, colored watermarks,
    # up to 3 larger contacts, heavy compression. Partly beyond the train distribution
    # (3 contacts, JPEG quality < 55, stronger downscale), so it also measures robustness.
    'hard': WatermarkConfig(
        scenario_probs=(0.0, 0.25, 0.25, 0.5),
        tiled_prob=0.7,
        tiled_alpha=(0.05, 0.55),
        tiled_step_x=(1.1, 1.6),
        tiled_step_y=(1.6, 2.6),
        shadow_prob=0.6,
        single_alpha=(0.1, 0.75),
        p_white=0.35,
        p_black=0.25,
        num_contacts=(1, 2, 3),
        num_contacts_weights=(0.3, 0.4, 0.3),
        contact_font_div=(20, 9),
        jpeg_prob=0.9,
        jpeg_quality=(30, 70),
        downscale_prob=0.4,
        downscale_scale=(0.5, 0.8),
    ),
}


# --------------------------------------------------------------------------- #
# Generator
# --------------------------------------------------------------------------- #


class WatermarkGenerator:
    """
    Overlay synthetic watermarks and contacts on a clean RGB image.

    Returns exact per-pixel ground truth: opacity alpha in [0, 1] and watermark color W.
    """

    def __init__(
        self,
        logos_dir: str | None = None,
        config: WatermarkConfig | str = 'default',
        degrade_clean: bool = True,
    ) -> None:
        """
        Parameters
        ----------
        logos_dir : str or None, optional
            Directory with .png logos for single watermarks. If None, only text is used.
        config : WatermarkConfig or str, optional
            Sampling ranges, or the name of a profile from PROFILES.
        degrade_clean : bool, optional
            Apply JPEG/downscale to the clean scenario too. With False, JPEG artifacts appear only
            on watermarked images, and the model can learn the spurious cue
            "artifacts = watermark".
        """
        self.logo_paths: list[Path] = []
        if logos_dir and Path(logos_dir).exists():
            self.logo_paths = sorted(Path(logos_dir).rglob('*.png'))

        self.cfg = PROFILES[config] if isinstance(config, str) else config
        self.degrade_clean = degrade_clean

    def _random_watermark_color(self, rng: random.Random) -> np.ndarray:
        r = rng.random()
        if r < self.cfg.p_white:
            val = rng.uniform(0.86, 1.0)
            return np.array([val, val, val], dtype=np.float32)
        if r < self.cfg.p_white + self.cfg.p_black:
            val = rng.uniform(0.0, 0.22)
            return np.array([val, val, val], dtype=np.float32)
        return np.array(
            [rng.uniform(0.1, 0.95), rng.uniform(0.1, 0.95), rng.uniform(0.1, 0.95)],
            dtype=np.float32,
        )

    def _add_tiled_watermark(
        self,
        img: np.ndarray,
        alpha_total: np.ndarray,
        rng: random.Random,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Diagonal grid of repeated text, optionally with a soft shadow.

        Instead of drawing hundreds of text copies on a 1.6x canvas and rotating the whole canvas,
        the text is rendered and rotated ONCE and then stamped onto a rotated lattice with
        np.maximum. The visual result is the same.
        """
        h, w = img.shape[:2]
        text = random_watermark_text(rng)
        font_size = rng.randint(max(10, w // 28), max(16, w // 12))
        font = get_font(font_size)

        bbox = text_bbox(text, font)
        tw = max(1, bbox[2] - bbox[0])
        th = max(1, bbox[3] - bbox[1])

        step_x = max(1, int(tw * rng.uniform(*self.cfg.tiled_step_x)))
        step_y = max(1, int(th * rng.uniform(*self.cfg.tiled_step_y)))
        angle = rng.uniform(-45.0, 45.0)

        m = 2
        stamp = Image.new('L', (tw + 2 * m, th + 2 * m), 0)
        ImageDraw.Draw(stamp).text((m - bbox[0], m - bbox[1]), text, fill=255, font=font)
        stamp = stamp.rotate(angle, expand=True, resample=Image.Resampling.BICUBIC)
        sa = np.asarray(stamp, dtype=np.float32) / 255.0
        sh, sw = sa.shape

        # Basis of the rotated lattice in image coordinates (PIL: +angle = counter-clockwise).
        t = math.radians(angle)
        eu = np.array([math.cos(t), -math.sin(t)])  # along a text line
        ev = np.array([math.sin(t), math.cos(t)])  # across text lines
        origin = (
            np.array([w / 2.0, h / 2.0]) + rng.uniform(0, step_x) * eu + rng.uniform(0, step_y) * ev
        )

        corners = np.array([[0, 0], [w, 0], [0, h], [w, h]], dtype=np.float64) - origin
        us, vs = corners @ eu, corners @ ev
        margin = max(sw, sh)
        j0 = math.floor((vs.min() - margin) / step_y)
        j1 = math.ceil((vs.max() + margin) / step_y)

        mask_arr = np.zeros((h, w), dtype=np.float32)
        for j in range(j0, j1 + 1):
            off = step_x / 2.0 if (j % 2) else 0.0
            i0 = math.floor((us.min() - margin - off) / step_x)
            i1 = math.ceil((us.max() + margin - off) / step_x)
            for i in range(i0, i1 + 1):
                c = origin + (i * step_x + off) * eu + (j * step_y) * ev
                x0 = round(c[0] - sw / 2.0)
                y0 = round(c[1] - sh / 2.0)
                ix0, iy0 = max(0, x0), max(0, y0)
                ix1, iy1 = min(w, x0 + sw), min(h, y0 + sh)
                if ix0 >= ix1 or iy0 >= iy1:
                    continue
                np.maximum(
                    mask_arr[iy0:iy1, ix0:ix1],
                    sa[iy0 - y0 : iy1 - y0, ix0 - x0 : ix1 - x0],
                    out=mask_arr[iy0:iy1, ix0:ix1],
                )

        target_alpha = rng.uniform(*self.cfg.tiled_alpha)

        # Sometimes add a light dark shadow with a small offset (embossing effect).
        if rng.random() < self.cfg.shadow_prob:
            shift = rng.choice([1, 2])
            shadow_arr = np.zeros_like(mask_arr)
            shadow_arr[shift:, shift:] = mask_arr[:-shift, :-shift] * (target_alpha * 0.55)
            _composite_inplace(img, alpha_total, np.zeros(3, np.float32), shadow_arr)

        mask_arr *= target_alpha
        _composite_inplace(img, alpha_total, self._random_watermark_color(rng), mask_arr)
        return img, alpha_total

    def _add_single_watermark(
        self,
        img: np.ndarray,
        alpha_total: np.ndarray,
        rng: random.Random,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Single semi-transparent watermark: a PNG logo or a text stamp."""
        h, w = img.shape[:2]
        target_alpha = rng.uniform(*self.cfg.single_alpha)

        if self.logo_paths and rng.random() < self.cfg.logo_prob:
            logo_path = rng.choice(self.logo_paths)
            try:
                logo = Image.open(logo_path).convert('RGBA')
                scale = rng.uniform(0.18, 0.55)
                new_w = max(24, int(w * scale))
                new_h = max(24, int(logo.height * (new_w / max(1, logo.width))))
                logo = logo.resize((new_w, new_h), Image.Resampling.LANCZOS)
                logo = rotate_rgba_clean(logo, rng.uniform(-35.0, 35.0))

                px = rng.randint(0, max(0, w - logo.width))
                py = rng.randint(0, max(0, h - logo.height))
                # Crop the logo to the frame and composite only its area.
                vis = logo.crop((0, 0, min(logo.width, w - px), min(logo.height, h - py)))
                arr = np.asarray(vis, dtype=np.float32) / 255.0
                _composite_inplace(
                    img, alpha_total, arr[..., :3], arr[..., 3] * target_alpha, py, px
                )
                return img, alpha_total
            except OSError:
                pass

        text = random_watermark_text(rng)
        init_size = rng.randint(max(14, w // 18), max(28, w // 7))
        font, bbox = fit_text_font(text, init_size, int(w * 0.78))
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]

        pad = max(6, init_size // 3)
        stamp = Image.new('L', (tw + pad * 2, th + pad * 2), 0)
        sdraw = ImageDraw.Draw(stamp)
        sdraw.text((pad - bbox[0], pad - bbox[1]), text, fill=255, font=font)

        if rng.random() < 0.4:
            sdraw.rounded_rectangle(
                [2, 2, stamp.width - 3, stamp.height - 3],
                radius=max(3, pad // 2),
                outline=255,
                width=max(1, th // 12),
            )

        stamp = stamp.rotate(
            rng.uniform(-35.0, 35.0), expand=True, resample=Image.Resampling.BICUBIC
        )

        if rng.random() < 0.55:
            px = (w - stamp.width) // 2 + rng.randint(-w // 8, w // 8)
            py = (h - stamp.height) // 2 + rng.randint(-h // 8, h // 8)
        else:
            px = rng.randint(-stamp.width // 6, max(0, w - int(stamp.width * 0.85)))
            py = rng.randint(-stamp.height // 6, max(0, h - int(stamp.height * 0.85)))

        # Intersect the stamp with the frame instead of building a full-frame mask.
        ix0, iy0 = max(0, px), max(0, py)
        ix1, iy1 = min(w, px + stamp.width), min(h, py + stamp.height)
        color = self._random_watermark_color(rng)
        if ix0 < ix1 and iy0 < iy1:
            crop = stamp.crop((ix0 - px, iy0 - py, ix1 - px, iy1 - py))
            a = np.asarray(crop, dtype=np.float32) * (target_alpha / 255.0)
            _composite_inplace(img, alpha_total, color, a, iy0, ix0)
        return img, alpha_total

    def _add_opaque_contact(
        self,
        img: np.ndarray,
        alpha_total: np.ndarray,
        rng: random.Random,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Opaque phone number or link: plate, banner, stroke with shadow, or plain text."""
        h, w = img.shape[:2]
        text = random_phone(rng) if rng.random() < 0.6 else random_link(rng)
        style = rng.choices(
            ['plate', 'stroke_shadow', 'plain', 'banner'],
            weights=[0.35, 0.30, 0.20, 0.15],
            k=1,
        )[0]

        stroke_w = (
            rng.randint(max(1, round(w / 256)), max(2, round(w / 128)))
            if style == 'stroke_shadow'
            else 0
        )
        div_lo, div_hi = self.cfg.contact_font_div
        size_lo = max(10, w // div_lo)
        size_hi = max(size_lo + 4, w // div_hi)
        init_size = rng.randint(size_lo, size_hi)
        margin = max(4, w // 50)
        pad_x = (
            rng.randint(max(4, w // 64), max(8, w // 28))
            if style in ('plate', 'banner')
            else max(4, w // 64)
        )
        pad_y = (
            rng.randint(max(3, w // 85), max(6, w // 42))
            if style in ('plate', 'banner')
            else max(4, w // 64)
        )

        font, bbox = fit_text_font(
            text,
            init_size,
            max_width=w - 2 * (margin + pad_x),
            stroke_width=stroke_w,
        )
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        box_w = tw + pad_x * 2
        box_h = th + pad_y * 2

        if rng.random() < 0.55:
            fg_color = np.array([1.0, 1.0, 1.0], dtype=np.float32)
            bg_color = rng.choice(
                [
                    np.array([0.05, 0.05, 0.05], dtype=np.float32),
                    np.array([0.82, 0.12, 0.12], dtype=np.float32),
                    np.array([0.08, 0.35, 0.78], dtype=np.float32),
                    np.array([0.08, 0.55, 0.25], dtype=np.float32),
                ]
            )
        else:
            fg_color = np.array([0.05, 0.05, 0.05], dtype=np.float32)
            bg_color = rng.choice(
                [
                    np.array([0.98, 0.98, 0.98], dtype=np.float32),
                    np.array([0.98, 0.85, 0.15], dtype=np.float32),
                ]
            )

        fully_opaque = rng.random() < self.cfg.full_opaque_prob
        text_alpha_val = 1.0 if fully_opaque else rng.uniform(0.88, 0.99)

        if style == 'banner':
            # Full-width band at the top or bottom of the frame.
            py = 0 if rng.random() < 0.35 else max(0, h - box_h)
            px = max(0, (w - box_w) // 2)
            y1 = min(h, py + box_h)
            band_alpha = 1.0 if fully_opaque else rng.uniform(0.75, 0.98)
            band = np.full((y1 - py, w), band_alpha, dtype=np.float32)
            _composite_inplace(img, alpha_total, bg_color, band, py, 0)
        else:
            max_x = max(margin, w - box_w - margin)
            max_y = max(margin, h - box_h - margin)
            px = rng.randint(margin, max_x)
            if rng.random() < 0.6:
                py = rng.choice(
                    [
                        rng.randint(margin, max(margin, min(max_y, h // 6))),
                        rng.randint(min(max_y, int(h * 0.72)), max_y),
                    ]
                )
            else:
                py = rng.randint(margin, max_y)

        text_x = px + pad_x - bbox[0]
        text_y = py + pad_y - bbox[1]

        if style == 'plate':
            plate_mask = Image.new('L', (w, h), 0)
            ImageDraw.Draw(plate_mask).rounded_rectangle(
                [px, py, px + box_w, py + box_h],
                radius=rng.randint(0, max(4, box_h // 3)),
                fill=255,
            )
            plate_alpha = 1.0 if fully_opaque else rng.uniform(0.72, 0.98)
            _composite_mask(img, alpha_total, plate_mask, bg_color, plate_alpha)

        if style == 'stroke_shadow':
            shadow_shift = max(1, round(w / 256))
            shadow_mask = Image.new('L', (w, h), 0)
            ImageDraw.Draw(shadow_mask).text(
                (text_x + shadow_shift, text_y + shadow_shift),
                text,
                fill=255,
                font=font,
                stroke_width=stroke_w,
            )
            # Blur only around the text, not the whole frame.
            _composite_mask(
                img, alpha_total, shadow_mask, np.zeros(3, np.float32), 0.45, blur=max(1.2, w / 205)
            )

            stroke_mask = Image.new('L', (w, h), 0)
            ImageDraw.Draw(stroke_mask).text(
                (text_x, text_y), text, fill=255, font=font, stroke_width=stroke_w
            )
            _composite_mask(img, alpha_total, stroke_mask, bg_color, text_alpha_val)

        text_mask = Image.new('L', (w, h), 0)
        ImageDraw.Draw(text_mask).text((text_x, text_y), text, fill=255, font=font)
        _composite_mask(img, alpha_total, text_mask, fg_color, text_alpha_val)

        return img, alpha_total

    def _apply_degradations(self, img_pil: Image.Image, rng: random.Random) -> Image.Image:
        """Simulate re-compression by classifieds sites after the watermark is applied."""
        w, h = img_pil.size
        if rng.random() < self.cfg.downscale_prob:
            scale = rng.uniform(*self.cfg.downscale_scale)
            small = img_pil.resize((int(w * scale), int(h * scale)), Image.Resampling.BILINEAR)
            img_pil = small.resize((w, h), Image.Resampling.BICUBIC)

        if rng.random() < self.cfg.jpeg_prob:
            buf = io.BytesIO()
            q = rng.randint(*self.cfg.jpeg_quality)
            img_pil.save(buf, format='JPEG', quality=q)
            buf.seek(0)
            img_pil = Image.open(buf).convert('RGB')

        return img_pil

    def __call__(
        self,
        clean_img: Image.Image,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """
        Generate a watermarked sample.

        Returns
        -------
        dict[str, Any]
            clean : PIL.Image.Image
                Clean RGB image X.
            corrupted : PIL.Image.Image
                Watermarked RGB image J (with JPEG/downscale degradations).
            alpha : np.ndarray
                float32 (H, W) opacity in [0, 1].
            watermark : np.ndarray
                float32 (H, W, 3) watermark color W in [0, 1]; 0 where alpha == 0.
            scenario : str
                One of SCENARIOS.
        """
        rng = random.Random(seed) if seed is not None else random.Random()

        clean_rgb = clean_img.convert('RGB')
        w, h = clean_rgb.size

        clean_arr = np.asarray(clean_rgb, dtype=np.float32) / 255.0
        # Mutable copy: compositing is in place, and clean_arr is needed to recover W.
        img = clean_arr.copy()
        alpha_total = np.zeros((h, w), dtype=np.float32)

        scenario = rng.choices(SCENARIOS, weights=self.cfg.scenario_probs, k=1)[0]

        if scenario in ('semi', 'combined'):
            if rng.random() < self.cfg.tiled_prob:
                self._add_tiled_watermark(img, alpha_total, rng)
            else:
                self._add_single_watermark(img, alpha_total, rng)

        if scenario in ('opaque', 'combined'):
            num_contacts = rng.choices(
                self.cfg.num_contacts, weights=self.cfg.num_contacts_weights, k=1
            )[0]
            for _ in range(num_contacts):
                self._add_opaque_contact(img, alpha_total, rng)

        np.clip(alpha_total, 0.0, 1.0, out=alpha_total)
        watermark = recover_watermark(img, clean_arr, alpha_total)

        img *= 255.0
        np.clip(img, 0, 255, out=img)
        corrupted_pil = Image.fromarray(img.astype(np.uint8))

        if scenario != 'clean' or self.degrade_clean:
            corrupted_pil = self._apply_degradations(corrupted_pil, rng)

        return {
            'clean': clean_rgb,
            'corrupted': corrupted_pil,
            'alpha': alpha_total,
            'watermark': watermark,
            'scenario': scenario,
        }
