"""MobileNetV2 model and metric helpers for multi-label ingredient detection."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

from khana_ai.prepare_dataset import CLASS_TO_INDEX, CLASSES


class MobileNetV2MultiLabel(nn.Module):
    """MobileNetV2 with a 12-logit head; sigmoid is applied only for inference."""

    def __init__(
        self,
        pretrained: bool = True,
        freeze_features: bool = True,
        num_classes: int = len(CLASSES),
    ) -> None:
        super().__init__()
        if num_classes != len(CLASSES):
            raise ValueError(f"Khana AI expects exactly {len(CLASSES)} ingredient outputs.")

        weights = MobileNet_V2_Weights.DEFAULT if pretrained else None
        self.network = mobilenet_v2(weights=weights)
        input_features = self.network.classifier[-1].in_features
        self.network.classifier[-1] = nn.Linear(input_features, num_classes)

        if freeze_features:
            for parameter in self.network.features.parameters():
                parameter.requires_grad = False
            for layer in self.network.features[-2:]:
                for parameter in layer.parameters():
                    parameter.requires_grad = True

    def forward(self, images: Tensor) -> Tensor:
        return self.network(images)

    @torch.inference_mode()
    def predict_probabilities(self, images: Tensor) -> Tensor:
        was_training = self.training
        self.eval()
        try:
            return torch.sigmoid(self(images))
        finally:
            self.train(was_training)


class MultilabelMetricAccumulator:
    """Accumulate per-class and macro precision, recall, and F1."""

    def __init__(
        self,
        threshold: float = 0.5,
        class_names: tuple[str, ...] = CLASSES,
    ) -> None:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be between 0 and 1.")
        if (
            not class_names
            or any(not isinstance(name, str) for name in class_names)
            or len(set(class_names)) != len(class_names)
            or any(name not in CLASS_TO_INDEX for name in class_names)
        ):
            raise ValueError("class_names must be a non-empty subset of Khana AI classes.")
        self.threshold = threshold
        self.class_names = class_names
        self.class_indices = [CLASS_TO_INDEX[name] for name in class_names]
        self.true_positive = torch.zeros(len(class_names), dtype=torch.float64)
        self.false_positive = torch.zeros(len(class_names), dtype=torch.float64)
        self.false_negative = torch.zeros(len(class_names), dtype=torch.float64)
        self.correct_labels = 0
        self.total_labels = 0
        self.exact_match_samples = 0
        self.total_samples = 0

    def update(self, logits: Tensor, targets: Tensor) -> None:
        if logits.ndim != 2 or logits.shape != targets.shape:
            raise ValueError(
                f"Expected matching [batch, {len(CLASSES)}] logits and targets; "
                f"got {tuple(logits.shape)} and {tuple(targets.shape)}."
            )
        if logits.shape[1] != len(CLASSES):
            raise ValueError(f"Expected {len(CLASSES)} output classes.")

        predictions = torch.sigmoid(logits.detach()[:, self.class_indices]).ge(
            self.threshold
        )
        expected = targets.detach()[:, self.class_indices].ge(0.5)
        self.correct_labels += int((predictions == expected).sum().item())
        self.total_labels += expected.numel()
        self.exact_match_samples += int(predictions.eq(expected).all(dim=1).sum().item())
        self.total_samples += expected.shape[0]
        self.true_positive += (predictions & expected).sum(dim=0).cpu()
        self.false_positive += (predictions & ~expected).sum(dim=0).cpu()
        self.false_negative += (~predictions & expected).sum(dim=0).cpu()

    def compute(self) -> dict:
        precision = self.true_positive / (self.true_positive + self.false_positive).clamp_min(1)
        recall = self.true_positive / (self.true_positive + self.false_negative).clamp_min(1)
        f1 = 2 * precision * recall / (precision + recall).clamp_min(1e-12)
        per_class = {
            label: {
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
            }
            for index, label in enumerate(self.class_names)
        }
        return {
            "precision": float(precision.mean()),
            "recall": float(recall.mean()),
            "f1": float(f1.mean()),
            "label_accuracy": self.correct_labels / self.total_labels,
            "exact_match_accuracy": self.exact_match_samples / self.total_samples,
            "per_class": per_class,
        }
