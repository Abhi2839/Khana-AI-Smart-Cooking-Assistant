"""PyTorch image loading, preprocessing, augmentation, and preview helpers."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Callable, TypeAlias

import cv2
import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from khana_ai.prepare_dataset import CLASSES


IMAGE_SIZE = 224
DEFAULT_BATCH_SIZE = 8
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
DatasetItem: TypeAlias = tuple[Tensor, Tensor]


def build_image_transform(augment: bool = False) -> transforms.Compose:
    """Build RGB tensor transforms; augmentation is reserved for training."""
    operations: list[Callable[[Any], Any]] = [transforms.ToPILImage()]
    if augment:
        operations.extend(
            [
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=10),
                transforms.ColorJitter(
                    brightness=0.15,
                    contrast=0.15,
                    saturation=0.15,
                    hue=0.03,
                ),
            ]
        )
    operations.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return transforms.Compose(operations)


def preprocess_bgr_image(
    bgr_image: np.ndarray,
    transform: Callable[[Any], Any] | None = None,
) -> Tensor:
    """Apply the shared non-augmented RGB, resize, tensor, and normalization steps."""
    if not isinstance(bgr_image, np.ndarray) or bgr_image.size == 0:
        raise ValueError("Expected a non-empty OpenCV image array.")
    if bgr_image.dtype != np.uint8:
        raise ValueError(f"Expected an 8-bit image, got {bgr_image.dtype}.")

    if bgr_image.ndim == 2:
        bgr_image = cv2.cvtColor(bgr_image, cv2.COLOR_GRAY2BGR)
    elif bgr_image.ndim == 3 and bgr_image.shape[2] == 4:
        bgr_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGRA2BGR)
    elif bgr_image.ndim != 3 or bgr_image.shape[2] != 3:
        raise ValueError(
            "Expected an image with 1, 3 (BGR), or 4 (BGRA) channels; "
            f"got shape {bgr_image.shape}."
        )

    rgb_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
    resized_image = cv2.resize(
        rgb_image,
        (IMAGE_SIZE, IMAGE_SIZE),
        interpolation=cv2.INTER_AREA,
    )
    transformed = (transform or build_image_transform(augment=False))(resized_image)
    if not isinstance(transformed, Tensor):
        raise RuntimeError("The image transform did not return a PyTorch tensor.")
    return transformed


class IngredientDataset(Dataset[DatasetItem]):
    """Load prepared image manifests and return normalized image/label tensors."""

    def __init__(
        self,
        manifest_path: Path,
        image_root: Path,
        augment: bool = False,
    ) -> None:
        self.manifest_path = Path(manifest_path)
        self.image_root = Path(image_root).resolve()
        self.transform = build_image_transform(augment=augment)

        if not self.manifest_path.is_file():
            raise FileNotFoundError(f"Dataset manifest does not exist: {self.manifest_path}")

        with self.manifest_path.open("r", encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            if not reader.fieldnames or "image" not in reader.fieldnames:
                raise ValueError(f"Manifest must contain an 'image' column: {self.manifest_path}")
            self.records = list(reader)

        if not self.records:
            raise ValueError(f"Dataset manifest contains no rows: {self.manifest_path}")

    def __len__(self) -> int:
        return len(self.records)

    def _target_from_record(self, record: dict[str, str]) -> Tensor:
        raw_target = record.get("target", "")
        if raw_target:
            try:
                values = json.loads(raw_target)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid target vector in {self.manifest_path}: {raw_target}"
                ) from error
        else:
            columns = [f"target_{index}" for index in range(len(CLASSES))]
            if not all(column in record for column in columns):
                raise ValueError(
                    f"Manifest needs a JSON 'target' or all {len(CLASSES)} target columns."
                )
            try:
                values = [int(record[column]) for column in columns]
            except (TypeError, ValueError) as error:
                raise ValueError("Target columns must contain binary 0/1 values.") from error

        if (
            not isinstance(values, list)
            or len(values) != len(CLASSES)
            or any(value not in (0, 1, 0.0, 1.0, False, True) for value in values)
        ):
            raise ValueError(
                f"Each target must contain {len(CLASSES)} binary values; "
                f"got {values!r}."
            )
        return torch.tensor(values, dtype=torch.float32)

    def __getitem__(self, index: int) -> DatasetItem:
        record = self.records[index]
        image_value = (record.get("image") or "").strip()
        if not image_value:
            raise ValueError(f"Missing image path at row {index} in {self.manifest_path}")

        image_path = (self.image_root / image_value).resolve()
        try:
            image_path.relative_to(self.image_root)
        except ValueError as error:
            raise ValueError(f"Image path escapes dataset directory: {image_value}") from error

        bgr_image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if bgr_image is None:
            raise ValueError(f"OpenCV could not read image: {image_path}")

        image = preprocess_bgr_image(bgr_image, self.transform)
        target = self._target_from_record(record)

        if tuple(image.shape) != (3, IMAGE_SIZE, IMAGE_SIZE):
            raise RuntimeError(f"Unexpected image tensor shape: {tuple(image.shape)}")
        if tuple(target.shape) != (len(CLASSES),):
            raise RuntimeError(f"Unexpected target tensor shape: {tuple(target.shape)}")
        return image, target


def create_data_loaders(
    processed_dir: Path,
    image_root: Path,
    batch_size: int = DEFAULT_BATCH_SIZE,
    seed: int = 42,
    num_workers: int = 0,
) -> dict[str, DataLoader[DatasetItem]]:
    """Create deterministic loaders with a small, CPU-friendly default batch."""
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1.")
    if num_workers < 0:
        raise ValueError("num_workers cannot be negative.")

    processed_dir = Path(processed_dir)
    split_settings = {
        "train": (True, True),
        "validation": (False, False),
        "test": (False, False),
    }
    loaders: dict[str, DataLoader[DatasetItem]] = {}
    for offset, (split, (augment, shuffle)) in enumerate(split_settings.items()):
        dataset = IngredientDataset(
            processed_dir / f"{split}.csv",
            image_root,
            augment=augment,
        )
        generator = torch.Generator().manual_seed(seed + offset)
        loaders[split] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=False,
            generator=generator,
        )
    return loaders


def save_preprocessed_preview(
    dataset: IngredientDataset,
    output_path: Path,
    count: int = 4,
) -> Path:
    """Save a contact sheet of normalized images with their positive labels."""
    if count < 1:
        raise ValueError("count must be at least 1.")
    if len(dataset) == 0:
        raise ValueError("Cannot preview an empty dataset.")

    sample_count = min(count, len(dataset))
    columns = min(2, sample_count)
    cell_width, cell_height = 320, 280
    image_height = 190
    rows = (sample_count + columns - 1) // columns
    sheet = np.full(
        (rows * cell_height, columns * cell_width, 3),
        248,
        dtype=np.uint8,
    )
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)

    for index in range(sample_count):
        image_tensor, target = dataset[index]
        rgb = ((image_tensor * std + mean).clamp(0, 1) * 255).byte()
        rgb_array = rgb.permute(1, 2, 0).cpu().numpy()
        bgr = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR)

        height, width = bgr.shape[:2]
        scale = min((cell_width - 16) / width, image_height / height)
        resized = cv2.resize(
            bgr,
            (max(1, round(width * scale)), max(1, round(height * scale))),
        )
        row, column = divmod(index, columns)
        x_offset = column * cell_width + (cell_width - resized.shape[1]) // 2
        y_offset = row * cell_height + (image_height - resized.shape[0]) // 2
        sheet[
            y_offset : y_offset + resized.shape[0],
            x_offset : x_offset + resized.shape[1],
        ] = resized

        positive_labels = [
            label
            for label, value in zip(CLASSES, target.tolist())
            if value == 1
        ]
        if not positive_labels:
            positive_labels = ["(no ingredients)"]
        lines: list[str] = []
        current_line = ""
        for label in positive_labels:
            candidate = f"{current_line}, {label}" if current_line else label
            if len(candidate) > 38 and current_line:
                lines.append(current_line)
                current_line = label
            else:
                current_line = candidate
        if current_line:
            lines.append(current_line)

        for line_index, line in enumerate(lines[:4]):
            cv2.putText(
                sheet,
                line,
                (
                    column * cell_width + 8,
                    row * cell_height + image_height + 22 + line_index * 18,
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (25, 45, 35),
                1,
                cv2.LINE_AA,
            )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), sheet):
        raise OSError(f"Could not write preprocessed preview: {output_path}")
    return output_path
