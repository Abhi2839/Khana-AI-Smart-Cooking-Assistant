"""Import the compatible produce subset from a Kaggle ingredient dataset."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from collections import Counter
from pathlib import Path

from khana_ai.prepare_dataset import IMAGE_EXTENSIONS


DATASET_HANDLE = "sunnyagarwal427444/food-ingredient-dataset-51"
DATASET_URL = "https://www.kaggle.com/datasets/sunnyagarwal427444/food-ingredient-dataset-51"
DATASET_LICENSE = "MIT (as listed in Kaggle dataset metadata)"

SOURCE_TO_INGREDIENT = {
    "apple": "apple",
    "banana": "banana",
    "bell pepper": "capsicum",
    "capsicum": "capsicum",
    "carrot": "carrot",
    "cucumber": "cucumber",
    "lemon": "lemon",
    "onion": "onion",
    "peas": "green peas",
    "potato": "potato",
    "tomato": "tomato",
}

MISSING_INGREDIENTS = ("chickpeas", "kidney beans")


class KaggleDatasetError(ValueError):
    """Raised when the downloaded Kaggle dataset has an unsupported layout."""


def _normalize(value: str) -> str:
    return " ".join(re.sub(r"[_-]+", " ", value.strip().lower()).split())


def _source_root(dataset_path: Path) -> Path:
    nested = dataset_path / "huggingface"
    return nested if nested.is_dir() else dataset_path


def import_dataset_subset(dataset_path: Path, output_dir: Path) -> dict:
    """Copy supported class folders into a 10-class single-label dataset."""
    dataset_path = Path(dataset_path).resolve()
    output_dir = Path(output_dir).resolve()
    if not dataset_path.is_dir():
        raise KaggleDatasetError(f"Kaggle dataset directory does not exist: {dataset_path}")
    try:
        output_dir.relative_to(dataset_path)
    except ValueError:
        pass
    else:
        raise KaggleDatasetError("Output directory cannot be inside the Kaggle source dataset.")

    source_root = _source_root(dataset_path)
    split_directories = [
        child
        for child in source_root.iterdir()
        if child.is_dir() and _normalize(child.name) in {"train", "val", "validation"}
    ]
    if not split_directories:
        raise KaggleDatasetError(
            f"Could not find Train/val image folders under: {source_root}"
        )

    source_class_directories: dict[str, list[tuple[Path, Path]]] = {}
    for split_dir in split_directories:
        for class_dir in split_dir.iterdir():
            if class_dir.is_dir():
                source_class_directories.setdefault(_normalize(class_dir.name), []).append(
                    (split_dir, class_dir)
                )

    counts: Counter[str] = Counter()
    used_source_classes: set[str] = set()
    output_dir.mkdir(parents=True, exist_ok=True)
    for source_class, ingredient in SOURCE_TO_INGREDIENT.items():
        for split_dir, class_dir in source_class_directories.get(source_class, []):
            used_source_classes.add(source_class)
            for image_path in sorted(class_dir.iterdir()):
                if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                    continue
                destination_dir = output_dir / ingredient / split_dir.name
                destination_dir.mkdir(parents=True, exist_ok=True)
                destination_name = (
                    f"{class_dir.name}_{split_dir.name}_{image_path.name}"
                )
                shutil.copy2(image_path, destination_dir / destination_name)
                counts[ingredient] += 1

    if not counts:
        raise KaggleDatasetError(
            "No supported ingredient images were found. Expected folders for "
            + ", ".join(SOURCE_TO_INGREDIENT)
            + "."
        )

    metadata = {
        "dataset_handle": DATASET_HANDLE,
        "dataset_url": DATASET_URL,
        "dataset_license": DATASET_LICENSE,
        "source_path": str(dataset_path),
        "label_type": "single-label class folders; not multi-ingredient scenes",
        "source_to_ingredient": {
            source: ingredient
            for source, ingredient in SOURCE_TO_INGREDIENT.items()
            if source in used_source_classes
        },
        "images_per_ingredient": dict(sorted(counts.items())),
        "ingredients_not_in_source": list(MISSING_INGREDIENTS),
        "caveat": (
            "Class-folder labels are one-hot targets and do not provide "
            "multi-label countertop supervision."
        ),
    }
    with (output_dir / "kaggle_dataset_metadata.json").open(
        "w", encoding="utf-8"
    ) as stream:
        json.dump(metadata, stream, indent=2)
        stream.write("\n")
    return metadata


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        help="Already downloaded Kaggle dataset directory. Downloads it if omitted.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/raw/kaggle_food_ingredient_51"),
    )
    args = parser.parse_args(argv)

    dataset_path = args.dataset_dir
    if dataset_path is None:
        try:
            import kagglehub
        except ImportError as error:
            raise SystemExit(
                "Install dependencies with `python -m pip install -r requirements.txt` "
                "to download the Kaggle dataset."
            ) from error
        dataset_path = Path(kagglehub.dataset_download(DATASET_HANDLE))

    try:
        report = import_dataset_subset(dataset_path, args.output_dir)
    except KaggleDatasetError as error:
        print(f"Kaggle dataset import error: {error}", file=sys.stderr)
        return 2

    print(f"Imported {sum(report['images_per_ingredient'].values())} images.")
    print(f"Output directory: {args.output_dir.resolve()}")
    print(f"Images by ingredient: {report['images_per_ingredient']}")
    print(
        "Not present in this dataset: "
        + ", ".join(report["ingredients_not_in_source"])
    )
    print("Labels are single-class folders, not multi-label countertop annotations.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
