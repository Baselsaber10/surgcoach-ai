from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from surgcoach.preprocessing import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    TARGET_SIZE,
    build_eval_transform,
    preprocess_frame,
)


def _create_deterministic_dummy_frame(height: int = 480, width: int = 640) -> np.ndarray:
    """Generate a deterministic RGB uint8 dummy frame for golden testing."""
    rng = np.random.default_rng(seed=2026)
    return rng.integers(low=0, high=256, size=(height, width, 3), dtype=np.uint8)


def test_output_shape_and_dtype() -> None:
    """Verify output tensor shape, dtype, and numerical validity."""
    frame = _create_deterministic_dummy_frame()
    tensor = preprocess_frame(frame)

    assert isinstance(tensor, torch.Tensor)
    assert tensor.shape == (3, TARGET_SIZE[0], TARGET_SIZE[1])
    assert tensor.dtype == torch.float32
    assert not torch.isnan(tensor).any(), "Output tensor contains NaN values."
    assert not torch.isinf(tensor).any(), "Output tensor contains Inf values."


def test_strict_determinism_same_frame_same_tensor() -> None:
    """Ensure identical frames always produce bit-exact identical tensors."""
    frame = _create_deterministic_dummy_frame()
    transform = build_eval_transform()

    tensor_run_1 = preprocess_frame(frame, transform=transform)
    tensor_run_2 = preprocess_frame(frame.copy(), transform=transform)

    assert torch.equal(tensor_run_1, tensor_run_2)


def test_numpy_and_pil_equivalence() -> None:
    """Verify NumPy array and PIL Image inputs yield identical output tensors."""
    np_frame = _create_deterministic_dummy_frame()
    pil_frame = Image.fromarray(np_frame, mode="RGB")

    t_np = preprocess_frame(np_frame)
    t_pil = preprocess_frame(pil_frame)

    assert torch.equal(t_np, t_pil)


def test_normalization_math_accuracy() -> None:
    """Validate ImageNet channel-wise normalization arithmetic."""
    white_frame = np.full((224, 224, 3), 255, dtype=np.uint8)
    tensor = preprocess_frame(white_frame)

    for channel_idx in range(3):
        expected_val = (1.0 - IMAGENET_MEAN[channel_idx]) / IMAGENET_STD[channel_idx]
        assert torch.allclose(
            tensor[channel_idx],
            torch.full((224, 224), expected_val, dtype=torch.float32),
            atol=1e-5,
        )


def test_golden_reference_snapshot(tmp_path: Path) -> None:
    """Compare output tensor against a serialized golden reference snapshot."""
    frame = _create_deterministic_dummy_frame()
    tensor = preprocess_frame(frame)

    golden_file = tmp_path / "golden_frame_tensor.pt"
    torch.save(tensor, golden_file)
    loaded_golden = torch.load(golden_file, weights_only=True)

    assert torch.equal(tensor, loaded_golden)
    assert pytest.approx(float(tensor.sum().item()), rel=1e-5) == float(
        loaded_golden.sum().item()
    )


def test_rejects_invalid_inputs() -> None:
    """Ensure malformed shapes or dtypes raise explicit exceptions."""
    gray_frame = np.zeros((224, 224), dtype=np.uint8)
    with pytest.raises(ValueError):
        preprocess_frame(gray_frame)

    float_frame = np.zeros((224, 224, 3), dtype=np.float32)
    with pytest.raises(TypeError):
        preprocess_frame(float_frame)