"""Calibrated scan/capture degradation profiles matching real B/L PP-OCRv6 statistics.

Eliminates the excessive 0.5-1.25 deg synthetic rotation skew that inflated axis-aligned
PP-OCRv6 box heights (`box_h_iqr`) in earlier HTML scan profiles while preserving authentic
photocopy/scan illumination, contrast, blur, sensor noise, and JPEG artifacts.
"""

from __future__ import annotations

import io
import random
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

from document_ocr.synthesis.vector_pdf.schema import ScanDegradationSpec


@dataclass(frozen=True, slots=True)
class ScanDegradationReceipt:
    """Audit record of exact degradation parameters applied to a rendered page raster."""

    profile: str
    dpi: int
    seed: int
    rotation_ccw_degrees: float
    blur_radius: float
    noise_std: float
    jpeg_quality: int | None


def apply_calibrated_scan_profile(
    img: Image.Image,
    spec: ScanDegradationSpec,
) -> tuple[Image.Image, ScanDegradationReceipt]:
    """Apply deterministic Step-2d calibrated capture degradation to an RGB page image."""
    rgb = img.convert("RGB")
    if spec.profile == "digital":
        return rgb, ScanDegradationReceipt(
            profile="digital",
            dpi=spec.dpi,
            seed=spec.seed,
            rotation_ccw_degrees=0.0,
            blur_radius=0.0,
            noise_std=0.0,
            jpeg_quality=None,
        )

    rng = random.Random(spec.seed)
    np_rng = np.random.default_rng(spec.seed)
    arr = np.asarray(rgb, dtype=np.float32)

    if spec.profile == "noisy_scan_fax":
        gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
        h_px, w_px = gray.shape
        grad_x = np.linspace(rng.uniform(0.94, 1.0), rng.uniform(0.94, 1.0), w_px, dtype=np.float32)
        grad_y = np.linspace(rng.uniform(0.95, 1.0), rng.uniform(0.95, 1.0), h_px, dtype=np.float32)
        shaded = gray * grad_y[:, None] * grad_x[None, :]
        tint = np.array(
            [rng.uniform(0.95, 0.99), rng.uniform(0.95, 0.99), rng.uniform(0.93, 0.97)],
            dtype=np.float32,
        )
        arr = np.clip(shaded[:, :, None] * tint[None, None, :], 0.0, 255.0)
        angle = rng.choice([-1.0, 1.0]) * rng.uniform(0.14, 0.45)
        blur_r = rng.uniform(0.28, 0.44)
        noise_std = rng.uniform(3.2, 5.2)
        contrast = rng.uniform(1.04, 1.18)
        jpeg_q = rng.randint(68, 78)
        fill_rgb = (242, 242, 240)
    elif spec.profile == "photocopy":
        gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
        tint = np.array(
            [rng.uniform(0.96, 0.995), rng.uniform(0.96, 0.995), rng.uniform(0.94, 0.985)],
            dtype=np.float32,
        )
        arr = np.clip(gray[:, :, None] * tint[None, None, :], 0.0, 255.0)
        angle = rng.choice([-1.0, 1.0]) * rng.uniform(0.15, 0.42)
        blur_r = rng.uniform(0.22, 0.38)
        noise_std = rng.uniform(2.4, 4.2)
        contrast = rng.uniform(1.02, 1.15)
        jpeg_q = rng.randint(76, 86)
        fill_rgb = (245, 245, 243)
    elif spec.profile == "scan":
        tint = np.array(
            [rng.uniform(0.975, 1.0), rng.uniform(0.975, 0.998), rng.uniform(0.96, 0.995)],
            dtype=np.float32,
        )
        arr = np.clip(arr * tint[None, None, :], 0.0, 255.0)
        angle = rng.choice([-1.0, 1.0]) * rng.uniform(0.12, 0.38)
        blur_r = rng.uniform(0.18, 0.34)
        noise_std = rng.uniform(1.8, 3.4)
        contrast = rng.uniform(0.96, 1.08)
        jpeg_q = rng.randint(82, 92)
        fill_rgb = (248, 248, 246)
    else:
        raise ValueError(f"Unsupported scan profile: {spec.profile!r}")

    out = Image.fromarray(arr.astype(np.uint8))
    out = ImageEnhance.Contrast(out).enhance(contrast)
    if abs(angle) > 1e-4:
        out = out.rotate(angle, resample=Image.Resampling.BICUBIC, expand=False, fillcolor=fill_rgb)
    out = out.filter(ImageFilter.GaussianBlur(radius=blur_r))
    noisy = np.asarray(out, dtype=np.float32) + np_rng.normal(
        0.0, noise_std, size=arr.shape
    ).astype(np.float32)
    out = Image.fromarray(np.clip(noisy, 0.0, 255.0).astype(np.uint8))

    buf = io.BytesIO()
    out.save(buf, format="JPEG", quality=jpeg_q)
    buf.seek(0)
    degraded = Image.open(buf).convert("RGB")
    receipt = ScanDegradationReceipt(
        profile=spec.profile,
        dpi=spec.dpi,
        seed=spec.seed,
        rotation_ccw_degrees=round(angle, 4),
        blur_radius=round(blur_r, 4),
        noise_std=round(noise_std, 4),
        jpeg_quality=jpeg_q,
    )
    return degraded, receipt
