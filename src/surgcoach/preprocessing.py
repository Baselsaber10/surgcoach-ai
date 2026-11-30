from __future__ import annotations

import numpy as np
import torch
from PIL import Image
from torchvision.transforms import v2

# Standard input resolution and ImageNet normalization statistics for ResNet50
TARGET_SIZE: tuple[int, int] = (224, 224)
IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)


def build_eval_transform(
    image_size: tuple[int, int] = TARGET_SIZE,
    mean: tuple[float, float, float] = IMAGENET_MEAN,
    std: tuple[float, float, float] = IMAGENET_STD,
) -> v2.Compose:
    """Build deterministic preprocessing transform for validation, eval, and inference."""
    return v2.Compose(
        [
            v2.ToImage(),
            v2.Resize(
                image_size,
                interpolation=v2.InterpolationMode.BILINEAR,
                antialias=True,
            ),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=list(mean), std=list(std)),
        ]
    )


def preprocess_frame(
    frame: np.ndarray | Image.Image,
    transform: v2.Compose | None = None,
) -> torch.Tensor:
    """Validate and convert an RGB frame into a normalized (3, 224, 224) float32 tensor."""
    if isinstance(frame, np.ndarray):
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError(
                f"Expected RGB image with shape (H, W, 3), got {frame.shape}."
            )
        if frame.dtype != np.uint8:
            raise TypeError(
                f"Expected uint8 array in range [0, 255], got dtype {frame.dtype}."
            )
    elif isinstance(frame, Image.Image):
        if frame.mode != "RGB":
            raise ValueError(
                f"Expected PIL Image in 'RGB' mode, got '{frame.mode}'."
            )
    else:
        raise TypeError(
            f"Unsupported frame type: {type(frame)}. Expected np.ndarray or PIL.Image."
        )

    pipeline = transform if transform is not None else build_eval_transform()
    tensor = pipeline(frame)

    out = tensor.as_subclass(torch.Tensor).contiguous()
    if out.shape != (3, TARGET_SIZE[0], TARGET_SIZE[1]) or out.dtype != torch.float32:
        raise RuntimeError(
            f"Unexpected output tensor spec: shape={out.shape}, dtype={out.dtype}"
        )
    return out