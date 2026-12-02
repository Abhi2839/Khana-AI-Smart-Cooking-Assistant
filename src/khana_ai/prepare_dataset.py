"""Inspect and prepare ingredient image datasets for multi-label training."""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


CLASSES = (
    "tomato",
    "potato",
    "onion",
    "carrot",
    "cucumber",
    "apple",
    "banana",
    "lemon",
    "chickpeas",
    "kidney beans",
    "green peas",
    "capsicum",
)
CLASS_TO_INDEX = {label: index for index, label in enumerate(CLASSES)}
IMAGE_EXTENSIONS = {
    ".bmp",
    ".gif",
    ".jpeg",
    ".jpg",
    ".png",
    ".tif",
    ".tiff",
    ".webp",
}
EXCLUDED_SCAN_DIRECTORY_NAMES = {".git", ".venv", "__pycache__"}
IGNORED_DIRECTORY_NAMES = {
    ".git",
    ".venv",
    "__pycache__",
    "data",
    "images",
    "image",
    "train",
    "training",
    "val",
    "valid",
    "validation",
    "test",
    "testing",
}
SPLIT_RATIOS = {"train": 0.70, "validation": 0.15, "test": 0.15}


class DatasetError(ValueError):
    """Raised when a dataset cannot be safely converted to ingredient labels."""


@dataclass(frozen=True)
class ImageRecord:
    image: str
    labels: tuple[str, ...]


def _normalize_label(value: str) -> str:
    return " ".join(value.strip().lower().replace("_", " ").replace("-", " ").split())


def _image_files(root: Path) -> list[Path]:
    if not root.is_dir():
        raise DatasetError(f"Dataset directory does not exist: {root}")

    return sorted(
        path
        for path in root.rglob("*")
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
        and not any(
            part.lower() in EXCLUDED_SCAN_DIRECTORY_NAMES
            for part in path.relative_to(root).parts[:-1]
        )
    )


def _folder_label(image: Path, root: Path) -> str | None:
    relative_parent = image.relative_to(root).parent
    meaningful_parts = [
        part
        for part in relative_parent.parts
        if _normalize_label(part) not in IGNORED_DIRECTORY_NAMES
    ]
    return _normalize_label(meaningful_parts[-1]) if meaningful_parts else None


def _parse_label_list(value: str) -> tuple[str, ...]:
    value = value.strip()
    if not value:
        return ()

    if value.startswith("["):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError as error:
            raise DatasetError(f"Invalid JSON label list: {value}") from error
        if not isinstance(parsed, list) or not all(isinstance(item, str) for item in parsed):
            raise DatasetError("JSON labels must be a list of ingredient names.")
        values = parsed
    else:
        values = re.split(r"[|;]", value)

    labels = tuple(dict.fromkeys(_normalize_label(item) for item in values if item.strip()))
    if len(labels) != len([item for item in values if item.strip()]):
        raise DatasetError(f"Duplicate labels in annotation: {value}")
    return labels


def _parse_binary(value: str, column: str, image: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes"}:
        return True
    if normalized in {"0", "false", "no"}:
        return False
    raise DatasetError(
        f"Expected a binary value in column '{column}' for '{image}', got {value!r}."
    )


def _annotation_path(root: Path, annotations: Path | None) -> Path | None:
    if annotations is None:
        candidate = root / "labels.csv"
    else:
        candidate = annotations if annotations.is_absolute() else root / annotations
    if candidate.is_file():
        return candidate
    if annotations is not None:
        raise DatasetError(f"Annotation file does not exist: {candidate}")
    return None


def _read_annotation_csv(root: Path, annotation_file: Path) -> list[ImageRecord]:
    records: list[ImageRecord] = []
    seen_images: set[str] = set()

    with annotation_file.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            raise DatasetError(f"Annotation file has no header: {annotation_file}")

        headers = {_normalize_label(name): name for name in reader.fieldnames if name}
        image_column = next(
            (headers[name] for name in ("image", "path", "filename") if name in headers),
            None,
        )
        if image_column is None:
            raise DatasetError(
                "labels.csv must have an 'image' column (or 'path'/'filename')."
            )

        indicator_columns = {
            label: headers[label]
            for label in CLASSES
            if label in headers
        }
        labels_column = next(
            (headers[name] for name in ("labels", "label") if name in headers),
            None,
        )
        if len(indicator_columns) == len(CLASSES):
            label_mode = "indicators"
        elif indicator_columns:
            missing = sorted(set(CLASSES) - set(indicator_columns))
            raise DatasetError(
                "Binary annotation columns must include all 12 ingredients; "
                f"missing: {', '.join(missing)}."
            )
        elif labels_column is not None:
            label_mode = "labels"
        else:
            raise DatasetError(
                "labels.csv needs a 'labels' column (pipe-separated names) or all "
                "12 ingredient columns with 0/1 values."
            )

        for line_number, row in enumerate(reader, start=2):
            image_value = (row.get(image_column) or "").strip()
            if not image_value:
                raise DatasetError(f"Missing image path on CSV line {line_number}.")

            image_path = Path(image_value)
            resolved_path = (image_path if image_path.is_absolute() else root / image_path).resolve()
            try:
                relative_image = resolved_path.relative_to(root.resolve()).as_posix()
            except ValueError as error:
                raise DatasetError(
                    f"Image path must be inside the dataset directory: {image_value}"
                ) from error

            if not resolved_path.is_file():
                raise DatasetError(
                    f"Annotated image does not exist on CSV line {line_number}: {image_value}"
                )
            if resolved_path.suffix.lower() not in IMAGE_EXTENSIONS:
                raise DatasetError(
                    f"Unsupported image extension on CSV line {line_number}: {image_value}"
                )
            if relative_image in seen_images:
                raise DatasetError(f"Duplicate image annotation: {relative_image}")
            seen_images.add(relative_image)

            if label_mode == "indicators":
                labels = tuple(
                    label
                    for label in CLASSES
                    if _parse_binary(
                        row.get(indicator_columns[label], "") or "",
                        label,
                        image_value,
                    )
                )
            else:
                labels = _parse_label_list(row.get(labels_column, "") or "")
            records.append(ImageRecord(relative_image, labels))

    return records


def _read_folder_records(root: Path, images: Iterable[Path]) -> list[ImageRecord]:
    records = []
    unknown_folders: set[str] = set()

    for image in images:
        label = _folder_label(image, root)
        if label not in CLASS_TO_INDEX:
            unknown_folders.add(label or "(no class folder)")
            continue
        records.append(ImageRecord(image.relative_to(root).as_posix(), (label,)))

    if unknown_folders:
        names = ", ".join(sorted(unknown_folders))
        raise DatasetError(
            "Could not derive supported ingredient labels from every image folder. "
            f"Unrecognized folder labels: {names}. Use a labels.csv with explicit "
            "ingredient annotations instead of treating dish/category names as ingredients."
        )
    if not records:
        raise DatasetError(
            "No supported ingredient-labeled images found. Add class folders named "
            "for the 12 ingredients or provide an explicit labels.csv."
        )
    return records


def _validate_labels(records: Iterable[ImageRecord]) -> None:
    unknown = sorted(
        {
            label
            for record in records
            for label in record.labels
            if label not in CLASS_TO_INDEX
        }
    )
    if unknown:
        raise DatasetError(
            "Unsupported annotation labels: "
            + ", ".join(unknown)
            + ". Labels must match the 12 supported ingredient names."
        )


def load_records(dataset_dir: Path, annotations: Path | None = None) -> list[ImageRecord]:
    root = dataset_dir.resolve()
    images = _image_files(root)
    if not images:
        raise DatasetError(f"No supported image files found under: {root}")

    annotation_file = _annotation_path(root, annotations)
    records = (
        _read_annotation_csv(root, annotation_file)
        if annotation_file is not None
        else _read_folder_records(root, images)
    )
    _validate_labels(records)
    if not records:
        raise DatasetError("No annotated images found.")
    return records


def _annotation_labels(root: Path, images: list[Path]) -> list[str]:
    return sorted(
        {
            label
            for image in images
            if (label := _folder_label(image, root)) is not None
        }
    )


def inspect_dataset(dataset_dir: Path, annotations: Path | None = None) -> dict:
    root = dataset_dir.resolve()
    images = _image_files(root)
    image_formats = Counter(path.suffix.lower() for path in images)
    tree_counts = Counter(path.parent.relative_to(root).as_posix() or "." for path in images)
    annotation_file = _annotation_path(root, annotations)
    folder_labeled_images = sum(_folder_label(image, root) is not None for image in images)

    report = {
        "dataset_dir": str(root),
        "image_count": len(images),
        "image_formats": dict(sorted(image_formats.items())),
        "image_directories": dict(sorted(tree_counts.items())),
        "label_source": "labels.csv" if annotation_file else "class_folders",
        "folder_labels": _annotation_labels(root, images),
        "folder_labeled_images": folder_labeled_images,
        "annotation_labels": [],
        "multi_label_images": None,
        "annotation_count": 0,
        "unannotated_images": len(images) - folder_labeled_images,
    }

    if annotation_file:
        records = _read_annotation_csv(root, annotation_file)
        annotated_images = {record.image for record in records}
        discovered_images = {image.relative_to(root).as_posix() for image in images}
        report["annotation_count"] = len(records)
        report["annotation_labels"] = sorted(
            {label for record in records for label in record.labels}
        )
        report["multi_label_images"] = sum(len(record.labels) > 1 for record in records)
        report["unannotated_images"] = len(discovered_images - annotated_images)
    elif images and folder_labeled_images == len(images):
        report["multi_label_images"] = 0

    return report


def _target_vector(labels: Iterable[str]) -> list[int]:
    selected = set(labels)
    return [int(label in selected) for label in CLASSES]


def _split_records(records: list[ImageRecord], seed: int) -> dict[str, list[ImageRecord]]:
    rng = random.Random(seed)
    shuffled = list(records)
    rng.shuffle(shuffled)
    count = len(shuffled)

    if count == 1:
        train_count, validation_count = 1, 0
    elif count == 2:
        train_count, validation_count = 1, 1
    else:
        train_count = min(count - 2, max(1, round(count * SPLIT_RATIOS["train"])))
        validation_count = min(
            count - train_count - 1,
            max(1, round(count * SPLIT_RATIOS["validation"])),
        )

    return {
        "train": shuffled[:train_count],
        "validation": shuffled[train_count : train_count + validation_count],
        "test": shuffled[train_count + validation_count :],
    }


def _write_manifest(
    path: Path,
    records: list[ImageRecord],
    split: str,
    split_by_image: dict[str, str] | None = None,
) -> None:
    target_columns = [f"target_{index}" for index in range(len(CLASSES))]
    fieldnames = ["image", "labels", "split", "target", *target_columns]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            vector = _target_vector(record.labels)
            row = {
                "image": record.image,
                "labels": "|".join(record.labels),
                "split": split_by_image[record.image] if split_by_image else split,
                "target": json.dumps(vector, separators=(",", ":")),
            }
            row.update(
                {column: value for column, value in zip(target_columns, vector)}
            )
            writer.writerow(row)


def _write_contact_sheet(
    root: Path,
    output_path: Path,
    records: list[ImageRecord],
    seed: int,
    sample_count: int,
) -> None:
    try:
        import cv2
        import numpy as np
    except ImportError as error:
        raise DatasetError(
            "OpenCV and NumPy are required to create the image preview. "
            "Install the project requirements and try again."
        ) from error

    rng = random.Random(seed)
    samples = list(records)
    rng.shuffle(samples)
    samples = samples[:sample_count]

    columns = 4
    cell_width, cell_height = 240, 220
    image_height = 170
    rows = (len(samples) + columns - 1) // columns
    sheet = np.full((rows * cell_height, columns * cell_width, 3), 248, dtype=np.uint8)

    for index, record in enumerate(samples):
        image_path = root / record.image
        image = cv2.imread(str(image_path))
        if image is None:
            raise DatasetError(f"Could not decode sample image: {image_path}")

        height, width = image.shape[:2]
        scale = min((cell_width - 16) / width, image_height / height)
        resized = cv2.resize(
            image,
            (max(1, round(width * scale)), max(1, round(height * scale))),
        )
        row, column = divmod(index, columns)
        x_offset = column * cell_width + (cell_width - resized.shape[1]) // 2
        y_offset = row * cell_height + (image_height - resized.shape[0]) // 2
        sheet[
            y_offset : y_offset + resized.shape[0],
            x_offset : x_offset + resized.shape[1],
        ] = resized

        caption = ", ".join(record.labels) if record.labels else "(no target ingredients)"
        text_y = row * cell_height + image_height + 24
        cv2.putText(
            sheet,
            caption[:32],
            (column * cell_width + 8, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (25, 45, 35),
            1,
            cv2.LINE_AA,
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), sheet):
        raise DatasetError(f"Could not write sample image preview: {output_path}")


def prepare_dataset(
    dataset_dir: Path,
    output_dir: Path,
    seed: int = 42,
    annotations: Path | None = None,
    preview_count: int = 12,
) -> dict:
    root = dataset_dir.resolve()
    resolved_output = output_dir.resolve()
    try:
        resolved_output.relative_to(root)
    except ValueError:
        pass
    else:
        raise DatasetError("Output directory must be outside the dataset directory.")

    records = load_records(root, annotations)
    if len(records) < 3:
        raise DatasetError(
            "At least 3 annotated images are needed to create non-empty "
            "training, validation, and testing splits."
        )
    splits = _split_records(records, seed)
    output_dir.mkdir(parents=True, exist_ok=True)

    with (output_dir / "class_to_index.json").open("w", encoding="utf-8") as stream:
        json.dump(CLASS_TO_INDEX, stream, indent=2)
        stream.write("\n")

    split_by_image = {
        record.image: split_name
        for split_name, split_records in splits.items()
        for record in split_records
    }
    _write_manifest(
        output_dir / "manifest.csv",
        records,
        "train",
        split_by_image,
    )

    for split_name, split_records in splits.items():
        _write_manifest(output_dir / f"{split_name}.csv", split_records, split_name)

    label_counts = {
        split_name: {
            label: sum(label in record.labels for record in split_records)
            for label in CLASSES
        }
        for split_name, split_records in splits.items()
    }
    annotation_file = _annotation_path(root, annotations)
    report = {
        "dataset_dir": str(root),
        "seed": seed,
        "class_count": len(CLASSES),
        "class_to_index": CLASS_TO_INDEX,
        "image_count": len(records),
        "multi_label_images": sum(len(record.labels) > 1 for record in records),
        "split_counts": {
            split_name: len(split_records)
            for split_name, split_records in splits.items()
        },
        "label_counts_by_split": label_counts,
        "split_ratios": SPLIT_RATIOS,
        "annotation_source": str(annotation_file) if annotation_file else "class_folders",
        "annotation_format": (
            "explicit_csv" if annotation_file else "single_label_class_folders"
        ),
    }
    with (output_dir / "dataset_report.json").open("w", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")

    if preview_count > 0:
        _write_contact_sheet(
            root,
            output_dir / "samples.png",
            records,
            seed,
            preview_count,
        )

    return report


def _print_inspection(report: dict) -> None:
    print(f"Dataset directory: {report['dataset_dir']}")
    print(f"Image count: {report['image_count']}")
    print(f"Image formats: {report['image_formats']}")
    print(f"Image directories: {report['image_directories']}")
    print(f"Label source: {report['label_source']}")
    print(f"Folder labels: {report['folder_labels']}")
    if report["label_source"] == "labels.csv":
        print(f"Annotated labels: {report['annotation_labels']}")
        print(f"Multi-label images: {report['multi_label_images']}")
        print(f"Annotated images: {report['annotation_count']}")
        print(f"Images without annotations: {report['unannotated_images']}")
    elif report["multi_label_images"] is not None:
        print("Multi-label annotations: 0 (class folders provide one label per image)")
        print("Other ingredients are not confirmed absent; co-occurrence is unknown.")
    elif report["image_count"]:
        print("Multi-label status: unknown; images do not have recognizable class folders.")
    else:
        print("Labels: none found")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--annotations", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--inspect-only", action="store_true")
    parser.add_argument("--preview-count", type=int, default=12)
    args = parser.parse_args(argv)

    try:
        inspection = inspect_dataset(args.dataset_dir, args.annotations)
        _print_inspection(inspection)
        if args.inspect_only:
            return 0
        report = prepare_dataset(
            args.dataset_dir,
            args.output_dir,
            seed=args.seed,
            annotations=args.annotations,
            preview_count=args.preview_count,
        )
    except DatasetError as error:
        print(f"Dataset preparation error: {error}", file=sys.stderr)
        return 2

    print(f"Prepared {report['image_count']} images with {report['class_count']}-element targets.")
    print(f"Split counts: {report['split_counts']}")
    print(f"Class mapping: {args.output_dir / 'class_to_index.json'}")
    print(f"Sample image preview: {args.output_dir / 'samples.png'}")
    if report["annotation_format"] == "single_label_class_folders":
        print(
            "Warning: folder labels become one-hot targets; they do not prove "
            "other ingredients are absent."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
