"""CPU-friendly inference for saved Khana AI MobileNetV2 checkpoints."""

from __future__ import annotations

from pathlib import Path
from typing import TypeAlias

import cv2
import numpy as np
import torch
from torch import Tensor

from khana_ai.dataset import preprocess_bgr_image
from khana_ai.model import MobileNetV2MultiLabel
from khana_ai.prepare_dataset import CLASSES, CLASS_TO_INDEX


ImageInput: TypeAlias = str | Path | np.ndarray


class InvalidImageError(ValueError):
    """Raised when an image path or OpenCV image cannot be preprocessed."""


class IngredientPredictor:
    def __init__(
        self,
        checkpoint_path: Path,
        threshold: float = 0.5,
        device: torch.device | str = "cpu",
    ) -> None:
        self.threshold = self._validate_threshold(threshold)
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available.")

        checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Model checkpoint does not exist: {checkpoint_path}")

        checkpoint = torch.load(
            checkpoint_path,
            map_location=self.device,
            weights_only=True,
        )
        if not isinstance(checkpoint, dict):
            raise ValueError("Checkpoint must contain a model state dictionary.")

        stored_mapping = checkpoint.get("class_to_index")
        if stored_mapping is not None and stored_mapping != CLASS_TO_INDEX:
            raise ValueError("Checkpoint class mapping does not match the 12 ingredient classes.")
        supported_classes = checkpoint.get("supported_classes", list(CLASSES))
        if (
            not isinstance(supported_classes, list)
            or not supported_classes
            or any(not isinstance(name, str) for name in supported_classes)
            or len(set(supported_classes)) != len(supported_classes)
            or any(name not in CLASS_TO_INDEX for name in supported_classes)
        ):
            raise ValueError("Checkpoint supported_classes must be a non-empty subset of classes.")
        self.supported_classes = tuple(supported_classes)
        state_dict = checkpoint.get("model_state_dict", checkpoint)

        self.model = MobileNetV2MultiLabel(
            pretrained=False,
            freeze_features=False,
        )
        try:
            self.model.load_state_dict(state_dict, strict=True)
        except RuntimeError as error:
            raise ValueError(
                f"Checkpoint is incompatible with the Khana AI MobileNetV2 model: {error}"
            ) from error
        self.model.to(self.device)
        self.model.eval()

    @staticmethod
    def _validate_threshold(threshold: float) -> float:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("Confidence threshold must be between 0 and 1.")
        return threshold

    def _load_bgr_image(self, image: ImageInput) -> np.ndarray:
        if isinstance(image, (str, Path)):
            image_path = Path(image)
            if not image_path.is_file():
                raise FileNotFoundError(f"Image file does not exist: {image_path}")
            try:
                bgr_image = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
            except cv2.error as error:
                raise InvalidImageError(f"OpenCV could not decode image: {image_path}") from error
            if bgr_image is None:
                raise InvalidImageError(f"OpenCV could not decode image: {image_path}")
            return bgr_image
        if isinstance(image, np.ndarray):
            return image
        raise TypeError("Image input must be a filesystem path or an OpenCV NumPy array.")

    def _probabilities(self, image: ImageInput) -> Tensor:
        bgr_image = self._load_bgr_image(image)
        try:
            image_tensor = preprocess_bgr_image(bgr_image)
        except (TypeError, ValueError, cv2.error) as error:
            raise InvalidImageError(f"Invalid image: {error}") from error

        with torch.inference_mode():
            logits = self.model(image_tensor.unsqueeze(0).to(self.device))
            if tuple(logits.shape) != (1, len(CLASSES)):
                raise RuntimeError(
                    f"Model returned shape {tuple(logits.shape)}; "
                    f"expected (1, {len(CLASSES)})."
                )
            return torch.sigmoid(logits[0]).cpu()

    def predict_all(self, image: ImageInput) -> dict[str, float]:
        """Return percentage scores for the classes supported by this checkpoint."""
        probabilities = self._probabilities(image).tolist()
        return {
            name: round(probability * 100.0, 1)
            for name, probability in zip(CLASSES, probabilities)
            if name in self.supported_classes
        }

    def predict(
        self,
        image: ImageInput,
        threshold: float | None = None,
    ) -> dict[str, list[dict[str, str | float]]]:
        """Return distinct detected ingredients ranked by confidence."""
        confidence_threshold = self.threshold if threshold is None else self._validate_threshold(threshold)
        probabilities = self._probabilities(image).tolist()
        ranked = sorted(
            (
                (name, probability)
                for name, probability in zip(CLASSES, probabilities)
                if name in self.supported_classes
            ),
            key=lambda item: item[1],
            reverse=True,
        )
        ingredients = []
        seen: set[str] = set()
        for name, probability in ranked:
            if probability >= confidence_threshold and name not in seen:
                ingredients.append(
                    {"name": name, "confidence": round(probability * 100.0, 1)}
                )
                seen.add(name)
        return {"ingredients": ingredients}
