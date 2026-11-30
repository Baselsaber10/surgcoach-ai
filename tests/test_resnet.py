from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

from surgcoach.models.resnet import RESNET50_EMBEDDING_DIM, SurgCoachResNet50
from surgcoach.train_resnet import (
    TrainConfig,
    build_criterion,
    compute_class_weights,
    run_training,
    train_one_epoch,
)


def test_resnet50_forward_and_feature_shapes() -> None:
    """Verify ResNet50 outputs expected logit shape and 2048-d embeddings."""
    model = SurgCoachResNet50(num_classes=3, pretrained=False)
    model.eval()

    dummy_batch = torch.randn(4, 3, 224, 224)
    with torch.no_grad():
        embeddings = model.extract_features(dummy_batch)
        logits = model(dummy_batch)

    assert embeddings.shape == (4, RESNET50_EMBEDDING_DIM)
    assert logits.shape == (4, 3)


def test_class_weights_computation() -> None:
    """Ensure class imbalance weights up-weight minority classes accurately."""
    targets = torch.tensor(
        [
            [1.0, 1.0],
            [0.0, 1.0],
            [0.0, 0.0],
            [0.0, 0.0],
        ]
    )
    weights = compute_class_weights(targets, num_classes=2, task_mode="multilabel")
    assert torch.allclose(weights, torch.tensor([3.0, 1.0]))


def test_single_batch_overfit_sanity() -> None:
    """Verify the training loop can overfit a small batch (Day 3 readiness check)."""
    torch.manual_seed(2026)
    device = torch.device("cpu")
    model = SurgCoachResNet50(num_classes=3, pretrained=False).to(device)

    images = torch.randn(4, 3, 224, 224)
    targets = torch.tensor(
        [
            [1.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    loader = DataLoader(TensorDataset(images, targets), batch_size=4)
    criterion = build_criterion("multilabel")
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler("cpu", enabled=False)

    initial_loss = train_one_epoch(
        model, loader, criterion, optimizer, scaler, device, False
    )
    final_loss = initial_loss
    for _ in range(12):
        final_loss = train_one_epoch(
            model, loader, criterion, optimizer, scaler, device, False
        )

    assert final_loss < initial_loss * 0.25


def test_end_to_end_dry_run_checkpointing(tmp_path: Path) -> None:
    """Verify full training dry-run saves a loadable checkpoint artifact."""
    cfg = TrainConfig(
        num_classes=3,
        task_mode="multilabel",
        pretrained=False,
        batch_size=8,
        epochs=2,
        output_dir=str(tmp_path / "ckpt_out"),
    )
    ckpt_path = run_training(cfg)

    assert ckpt_path.exists()
    payload = torch.load(ckpt_path, weights_only=True)
    assert "model_state_dict" in payload
    assert payload["epoch"] >= 1