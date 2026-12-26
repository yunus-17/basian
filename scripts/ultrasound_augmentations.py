from __future__ import annotations

import random

import cv2
import numpy as np
from PIL import Image


class BilateralSpeckleReduction:
    """Apply paper-inspired bilateral speckle reduction to a PIL image."""

    def __init__(
        self,
        probability: float = 0.5,
        sigma_spatial_min: float = 0.1,
        sigma_spatial_max: float = 2.0,
        sigma_color_min: float = 0.0,
        sigma_color_max: float = 1.0,
    ) -> None:
        if not 0.0 <= probability <= 1.0:
            raise ValueError("probability must be between 0 and 1")
        if sigma_spatial_min <= 0 or sigma_spatial_min > sigma_spatial_max:
            raise ValueError("invalid sigma_spatial range")
        if sigma_color_min < 0 or sigma_color_min > sigma_color_max:
            raise ValueError("invalid sigma_color range")

        self.probability = probability
        self.sigma_spatial_min = sigma_spatial_min
        self.sigma_spatial_max = sigma_spatial_max
        self.sigma_color_min = sigma_color_min
        self.sigma_color_max = sigma_color_max

    def __call__(self, image: Image.Image) -> Image.Image:
        if random.random() >= self.probability:
            return image

        source = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
        sigma_spatial = random.uniform(self.sigma_spatial_min, self.sigma_spatial_max)
        sigma_color = random.uniform(self.sigma_color_min, self.sigma_color_max)
        filtered = cv2.bilateralFilter(
            source,
            d=0,
            sigmaColor=sigma_color,
            sigmaSpace=sigma_spatial,
        )
        output = np.clip(filtered * 255.0, 0.0, 255.0).astype(np.uint8)
        return Image.fromarray(output, mode="RGB")


def apply_bilateral_filter_once(image: Image.Image) -> Image.Image:
    """Apply one deterministic-shape-preserving filter operation for dry-run checks."""
    transform = BilateralSpeckleReduction(probability=1.0)
    return transform(image)