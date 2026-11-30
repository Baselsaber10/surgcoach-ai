from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from surgcoach.models.resnet import SurgCoachResNet50

TaskMode = Literal["multilabel", "multiclass"]


@dataclass
class TrainConfig:
    """Configuration for ResNet50 training and checkpointing."""

    num_classes: int = 3
    task_mode: TaskMode = "multilabel"
    pretrained: bool = True
    batch_size: int = 16
    epochs: int = 5
    lr: float = 1e-4
    weight_decay: float = 1e-4
    use_amp: bool = True
    seed: int = 2026
    output_dir: str = "checkpoints/resnet50"
    use_wandb: bool = False
    wandb_project: str = "surgcoach-ai"


def set_seed(seed: int) -> None:
    """Set deterministic seeds for reproducible training runs."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_class_weights(
    targets: torch.Tensor,
    num_classes: int,
    task_mode: TaskMode = "multilabel",
) -> torch.Tensor:
    """Compute inverse-frequency weights to handle surgical phase class imbalance."""
    if task_mode == "multilabel":
        positives = targets.float().sum(dim=0).clamp(min=1.0)
        negatives = (targets.shape[0] - positives).clamp(min=1.0)
        return negatives / positives

    counts = (
        torch.bincount(targets.long(), minlength=num_classes)
        .float()
        .clamp(min=1.0)
    )
    total = counts.sum()
    return total / (num_classes * counts)


def build_criterion(
    task_mode: TaskMode,
    class_weights: torch.Tensor | None = None,
    device: torch.device | None = None,
) -> nn.Module:
    """Build weighted loss function matching the CVS classification formulation."""
    weights = (
        class_weights.to(device)
        if (class_weights is not None and device is not None)
        else class_weights
    )
    if task_mode == "multilabel":
        return nn.BCEWithLogitsLoss(pos_weight=weights)
    if task_mode == "multiclass":
        return nn.CrossEntropyLoss(weight=weights)
    raise ValueError(f"Unsupported task_mode: {task_mode}")


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    use_amp: bool,
) -> float:
    """Run a single training epoch with optional Automatic Mixed Precision (AMP)."""
    model.train()
    running_loss = 0.0
    total_samples = 0

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, targets)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        batch_size = images.size(0)
        running_loss += float(loss.item()) * batch_size
        total_samples += batch_size

    return running_loss / max(total_samples, 1)


@torch.no_grad()
def evaluate_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
) -> float:
    """Evaluate validation loss without gradient tracking."""
    model.eval()
    running_loss = 0.0
    total_samples = 0

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, targets)

        batch_size = images.size(0)
        running_loss += float(loss.item()) * batch_size
        total_samples += batch_size

    return running_loss / max(total_samples, 1)


def save_checkpoint(
    model: SurgCoachResNet50,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    val_loss: float,
    config: TrainConfig,
    save_path: Path,
) -> None:
    """Save model weights, optimizer state, and metadata required for handoff."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "epoch": epoch,
        "val_loss": val_loss,
        "config": asdict(config),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
    }
    torch.save(payload, save_path)


def _build_synthetic_loaders(
    config: TrainConfig,
) -> tuple[DataLoader, DataLoader, torch.Tensor]:
    """Create synthetic dataloaders for dry-run verification before real splits arrive."""
    num_train, num_val = 32, 16
    x_train = torch.randn(num_train, 3, 224, 224)
    x_val = torch.randn(num_val, 3, 224, 224)

    if config.task_mode == "multilabel":
        y_train = torch.randint(0, 2, (num_train, config.num_classes)).float()
        y_val = torch.randint(0, 2, (num_val, config.num_classes)).float()
    else:
        y_train = torch.randint(0, config.num_classes, (num_train,)).long()
        y_val = torch.randint(0, config.num_classes, (num_val,)).long()

    train_loader = DataLoader(
        TensorDataset(x_train, y_train),
        batch_size=config.batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(x_val, y_val),
        batch_size=config.batch_size,
        shuffle=False,
    )
    return train_loader, val_loader, y_train


def run_training(
    config: TrainConfig,
    train_loader: DataLoader | None = None,
    val_loader: DataLoader | None = None,
    train_targets: torch.Tensor | None = None,
) -> Path:
    """Run ResNet50 training loop with class weights, AMP, and checkpointing."""
    set_seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = config.use_amp and device.type == "cuda"

    if train_loader is None or val_loader is None:
        train_loader, val_loader, train_targets = _build_synthetic_loaders(config)

    class_weights = None
    if train_targets is not None:
        class_weights = compute_class_weights(
            train_targets,
            num_classes=config.num_classes,
            task_mode=config.task_mode,
        )

    model = SurgCoachResNet50(
        num_classes=config.num_classes,
        pretrained=config.pretrained,
    ).to(device)

    criterion = build_criterion(
        task_mode=config.task_mode,
        class_weights=class_weights,
        device=device,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.lr,
        weight_decay=config.weight_decay,
    )
    scaler = torch.amp.GradScaler(device.type, enabled=amp_enabled)

    wandb_run = None
    if config.use_wandb:
        import wandb  # type: ignore[import-not-found]

        wandb_run = wandb.init(project=config.wandb_project, config=asdict(config))

    out_dir = Path(config.output_dir)
    best_ckpt_path = out_dir / "resnet50_best.pt"
    best_val_loss = float("inf")

    for epoch in range(1, config.epochs + 1):
        train_loss = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            use_amp=amp_enabled,
        )
        val_loss = evaluate_one_epoch(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            use_amp=amp_enabled,
        )
        print(
            f"[Epoch {epoch:02d}/{config.epochs:02d}] "
            f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | device={device.type}"
        )

        if wandb_run is not None:
            wandb_run.log({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                val_loss=val_loss,
                config=config,
                save_path=best_ckpt_path,
            )

    summary_path = out_dir / "train_summary.json"
    summary_path.write_text(
        json.dumps({"best_val_loss": best_val_loss, "config": asdict(config)}, indent=2)
    )

    if wandb_run is not None:
        wandb_run.finish()

    return best_ckpt_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train SurgCoach ResNet50 frame classifier."
    )
    parser.add_argument("--num-classes", type=int, default=3)
    parser.add_argument(
        "--task-mode",
        choices=["multilabel", "multiclass"],
        default="multilabel",
    )
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--output-dir", type=str, default="checkpoints/resnet50")
    parser.add_argument("--use-wandb", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    cfg = TrainConfig(
        num_classes=args.num_classes,
        task_mode=args.task_mode,
        pretrained=not args.no_pretrained,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        output_dir=args.output_dir,
        use_wandb=args.use_wandb,
    )
    ckpt = run_training(cfg)
    print(f"Saved best checkpoint to: {ckpt}")