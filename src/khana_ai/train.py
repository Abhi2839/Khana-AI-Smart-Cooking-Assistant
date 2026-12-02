"""Train and validate the Khana AI multi-label MobileNetV2 model."""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.optim import Adam, Optimizer
from torch.utils.data import DataLoader

from khana_ai.dataset import (
    DEFAULT_BATCH_SIZE,
    IngredientDataset,
    create_data_loaders,
    save_preprocessed_preview,
)
from khana_ai.model import MobileNetV2MultiLabel, MultilabelMetricAccumulator
from khana_ai.prepare_dataset import CLASS_TO_INDEX, CLASSES


def set_random_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _missing_training_classes(
    records: list[dict[str, str]],
    active_classes: Sequence[str] = CLASSES,
) -> list[str]:
    present = {
        label.strip()
        for record in records
        for label in record.get("labels", "").split("|")
        if label.strip()
    }
    return [label for label in active_classes if label not in present]


def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: Optimizer | None = None,
    active_classes: tuple[str, ...] = CLASSES,
    metric_threshold: float = 0.5,
) -> dict:
    training = optimizer is not None
    model.train(training)
    metric_accumulator = MultilabelMetricAccumulator(
        threshold=metric_threshold,
        class_names=active_classes,
    )
    class_indices = [CLASS_TO_INDEX[label] for label in active_classes]
    total_loss = 0.0
    total_examples = 0

    for images, targets in loader:
        if images.ndim != 4 or targets.ndim != 2:
            raise ValueError(
                f"Expected image and target batches with ranks 4 and 2; "
                f"got {tuple(images.shape)} and {tuple(targets.shape)}."
            )
        if targets.shape[1] != len(CLASS_TO_INDEX):
            raise ValueError(f"Expected {len(CLASS_TO_INDEX)} target labels per image.")

        images = images.to(device)
        targets = targets.to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            logits = model(images)
            loss = criterion(logits, targets)[:, class_indices].mean()
            if training:
                loss.backward()
                optimizer.step()

        batch_size = images.shape[0]
        total_loss += loss.detach().item() * batch_size
        total_examples += batch_size
        metric_accumulator.update(logits, targets)

    if total_examples == 0:
        raise ValueError("Cannot run an epoch with an empty data loader.")

    return {
        "loss": total_loss / total_examples,
        **metric_accumulator.compute(),
    }


def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device | str = "cpu",
    active_classes: tuple[str, ...] = CLASSES,
    threshold: float = 0.5,
) -> dict:
    """Evaluate once on a held-out loader without updating model weights."""
    return _run_epoch(
        model,
        loader,
        nn.BCEWithLogitsLoss(reduction="none"),
        torch.device(device),
        active_classes=active_classes,
        metric_threshold=threshold,
    )


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    checkpoint_path: Path,
    epochs: int = 5,
    learning_rate: float = 1e-4,
    patience: int = 2,
    device: torch.device | str = "cpu",
    active_classes: Sequence[str] = CLASSES,
) -> list[dict]:
    if epochs < 1:
        raise ValueError("epochs must be at least 1.")
    if patience < 1:
        raise ValueError("patience must be at least 1.")
    if learning_rate <= 0:
        raise ValueError("learning_rate must be positive.")
    if (
        not active_classes
        or any(not isinstance(label, str) for label in active_classes)
        or len(set(active_classes)) != len(active_classes)
        or any(label not in CLASS_TO_INDEX for label in active_classes)
    ):
        raise ValueError("active_classes must be a non-empty subset of Khana AI classes.")
    active_classes = tuple(active_classes)

    device = torch.device(device)
    model.to(device)
    trainable_parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not trainable_parameters:
        raise ValueError("The model has no trainable parameters.")

    criterion = nn.BCEWithLogitsLoss(reduction="none")
    optimizer = Adam(trainable_parameters, lr=learning_rate)
    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    history: list[dict] = []
    best_validation_f1 = float("-inf")
    best_state: dict[str, Tensor] | None = None
    epochs_without_improvement = 0

    for epoch in range(1, epochs + 1):
        train_metrics = _run_epoch(
            model,
            train_loader,
            criterion,
            device,
            optimizer=optimizer,
            active_classes=active_classes,
        )
        validation_metrics = _run_epoch(
            model,
            validation_loader,
            criterion,
            device,
            active_classes=active_classes,
        )
        epoch_metrics = {
            "epoch": epoch,
            "train": train_metrics,
            "validation": validation_metrics,
        }
        history.append(epoch_metrics)

        print(
            f"Epoch {epoch}/{epochs} | "
            f"train loss {train_metrics['loss']:.4f} | "
            f"val loss {validation_metrics['loss']:.4f} | "
            f"val precision {validation_metrics['precision']:.4f} | "
            f"val recall {validation_metrics['recall']:.4f} | "
            f"val F1 {validation_metrics['f1']:.4f}"
        )
        print("Validation per-class metrics:", validation_metrics["per_class"])

        if validation_metrics["f1"] > best_validation_f1:
            best_validation_f1 = validation_metrics["f1"]
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": best_state,
                    "class_to_index": CLASS_TO_INDEX,
                    "supported_classes": list(active_classes),
                    "validation_loss": validation_metrics["loss"],
                    "validation_f1": validation_metrics["f1"],
                },
                checkpoint_path,
            )
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                print(f"Early stopping after {epoch} epochs.")
                break

    if best_state is None:
        raise RuntimeError("Training ended without a valid checkpoint.")
    model.load_state_dict(best_state)
    return history


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data/raw"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--checkpoint", type=Path, default=Path("models/best_mobilenetv2.pt"))
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--evaluation-threshold", type=float, default=0.3)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument(
        "--active-classes",
        nargs="+",
        choices=CLASSES,
        help=(
            "Train only the listed output classes. Use this only for an explicitly "
            "partial prototype; omitted outputs will not be predicted."
        ),
    )
    parser.add_argument(
        "--preview-only",
        action="store_true",
        help="Create the preprocessed sample sheet without training or loading weights.",
    )
    args = parser.parse_args(argv)

    set_random_seed(args.seed)
    loaders = create_data_loaders(
        args.processed_dir,
        args.data_root,
        batch_size=args.batch_size,
        seed=args.seed,
    )
    active_classes = tuple(args.active_classes or CLASSES)
    missing_classes = _missing_training_classes(
        loaders["train"].dataset.records,
        active_classes,
    )
    if missing_classes:
        print(
            "Training stopped because the training split has no positive examples "
            "for: "
            + ", ".join(missing_classes)
            + ". Add labeled images for every output class before training.",
            file=sys.stderr,
        )
        return 2

    validation_dataset = loaders["validation"].dataset
    save_preprocessed_preview(
        validation_dataset,
        args.processed_dir / "preprocessed_samples.png",
        count=4,
    )

    sample_images, sample_targets = next(iter(loaders["validation"]))
    print(
        f"Batch shapes: images={tuple(sample_images.shape)}, "
        f"labels={tuple(sample_targets.shape)}"
    )
    if args.preview_only:
        print(f"Preprocessed sample sheet saved to: {args.processed_dir / 'preprocessed_samples.png'}")
        return 0

    print("Training on CPU.")

    model = MobileNetV2MultiLabel(pretrained=not args.no_pretrained)
    history = train_model(
        model,
        loaders["train"],
        loaders["validation"],
        args.checkpoint,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        patience=args.patience,
        device="cpu",
        active_classes=active_classes,
    )
    test_metrics = evaluate_model(
        model,
        loaders["test"],
        device="cpu",
        active_classes=active_classes,
        threshold=args.evaluation_threshold,
    )
    print("Held-out test metrics:", test_metrics)
    train_evaluation_dataset = IngredientDataset(
        args.processed_dir / "train.csv",
        args.data_root,
        augment=False,
    )
    train_evaluation_loader = DataLoader(
        train_evaluation_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )
    train_metrics = evaluate_model(
        model,
        train_evaluation_loader,
        device="cpu",
        active_classes=active_classes,
        threshold=args.evaluation_threshold,
    )
    validation_metrics = evaluate_model(
        model,
        loaders["validation"],
        device="cpu",
        active_classes=active_classes,
        threshold=args.evaluation_threshold,
    )
    total_parameters = sum(parameter.numel() for parameter in model.parameters())
    trainable_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )
    training_report = {
        "architecture": "Torchvision MobileNetV2",
        "output_count": len(CLASS_TO_INDEX),
        "supported_classes": list(active_classes),
        "total_parameters": total_parameters,
        "trainable_parameters": trainable_parameters,
        "frozen_parameters": total_parameters - trainable_parameters,
        "device": "cpu",
        "seed": args.seed,
        "batch_size": args.batch_size,
        "epochs_requested": args.epochs,
        "epochs_completed": len(history),
        "learning_rate": args.learning_rate,
        "patience": args.patience,
        "evaluation_threshold": args.evaluation_threshold,
        "pretrained_weights": not args.no_pretrained,
        "split_counts": {
            "train": len(loaders["train"].dataset),
            "validation": len(loaders["validation"].dataset),
            "test": len(loaders["test"].dataset),
        },
        "split_metrics": {
            "train": train_metrics,
            "validation": validation_metrics,
            "test": test_metrics,
        },
        "history": history,
        "evaluation_note": (
            "Metrics are for the provided held-out dataset and supported classes; "
            "they do not establish multi-ingredient countertop performance."
        ),
    }
    report_path = args.checkpoint.with_name("training_report.json")
    with report_path.open("w", encoding="utf-8") as stream:
        json.dump(training_report, stream, indent=2)
        stream.write("\n")
    print(f"Training report saved to: {report_path}")
    print(f"Best checkpoint saved to: {args.checkpoint}")
    print(f"Preprocessed sample sheet saved to: {args.processed_dir / 'preprocessed_samples.png'}")
    print(f"Completed epochs: {len(history)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
