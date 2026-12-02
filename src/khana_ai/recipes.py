"""Local, rule-based recipe recommendations for detected ingredients."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


DEFAULT_RECIPE_DATABASE = (
    Path(__file__).resolve().parents[2] / "data" / "recipes.json"
)
DEFAULT_PANTRY_STAPLES = (
    "salt",
    "water",
    "cooking oil",
    "turmeric",
    "cumin seeds",
    "cumin powder",
    "coriander powder",
    "red chili powder",
    "garam masala",
)


def _normalize_ingredient(value: str) -> str:
    return " ".join(
        re.sub(r"[_-]+", " ", value.strip().lower()).split()
    )


def _detected_names(value: Any) -> set[str]:
    if isinstance(value, Mapping):
        value = value.get("ingredients", [])
    if isinstance(value, str):
        values: Sequence[Any] = [value]
    elif isinstance(value, Sequence):
        values = value
    else:
        raise TypeError("Ingredients must be a sequence or a prediction result.")

    names = set()
    for item in values:
        if isinstance(item, str):
            name = item
        elif isinstance(item, Mapping) and isinstance(item.get("name"), str):
            name = item["name"]
        else:
            raise ValueError(f"Invalid detected ingredient entry: {item!r}")
        normalized = _normalize_ingredient(name)
        if not normalized:
            raise ValueError("Ingredient names cannot be empty.")
        names.add(normalized)
    return names


class RecipeRecommender:
    def __init__(
        self,
        database_path: Path | None = None,
        pantry_staples: Sequence[str] = DEFAULT_PANTRY_STAPLES,
        max_additional_ingredients: int = 3,
    ) -> None:
        if max_additional_ingredients < 0:
            raise ValueError("max_additional_ingredients cannot be negative.")
        self.database_path = Path(database_path or DEFAULT_RECIPE_DATABASE)
        self.pantry_staples = {
            _normalize_ingredient(item) for item in pantry_staples
        }
        self.max_additional_ingredients = max_additional_ingredients
        self.recipes = self._load_recipes()

    def _load_recipes(self) -> list[dict[str, Any]]:
        if not self.database_path.is_file():
            raise FileNotFoundError(f"Recipe database does not exist: {self.database_path}")
        with self.database_path.open("r", encoding="utf-8") as stream:
            payload = json.load(stream)

        recipes = payload.get("recipes") if isinstance(payload, dict) else None
        if not isinstance(recipes, list) or not recipes:
            raise ValueError("Recipe database must contain a non-empty 'recipes' list.")

        seen_names: set[str] = set()
        required_fields = {
            "name",
            "required_ingredients",
            "optional_ingredients",
            "preparation_time_minutes",
            "cooking_instructions",
            "servings",
            "serving_size",
        }
        for recipe in recipes:
            if not isinstance(recipe, dict) or not required_fields.issubset(recipe):
                raise ValueError("Each recipe is missing one or more required fields.")
            if not isinstance(recipe["name"], str) or not recipe["name"].strip():
                raise ValueError("Every recipe must have a non-empty name.")
            normalized_name = _normalize_ingredient(recipe["name"])
            if normalized_name in seen_names:
                raise ValueError(f"Duplicate recipe name: {recipe['name']}")
            seen_names.add(normalized_name)

            required = recipe["required_ingredients"]
            optional = recipe["optional_ingredients"]
            if (
                not isinstance(required, list)
                or not required
                or not all(isinstance(item, str) and item.strip() for item in required)
                or not isinstance(optional, list)
                or not all(isinstance(item, str) and item.strip() for item in optional)
            ):
                raise ValueError(f"Invalid ingredient lists for recipe: {recipe['name']}")
            if not isinstance(recipe["cooking_instructions"], list) or not recipe["cooking_instructions"]:
                raise ValueError(f"Recipe needs instructions: {recipe['name']}")
        return recipes

    def recommend(
        self,
        ingredients: Any,
        max_additional_ingredients: int | None = None,
        limit: int | None = None,
    ) -> dict[str, list[dict[str, Any]]]:
        """Rank recipes by required-ingredient coverage and return two groups."""
        extra_limit = (
            self.max_additional_ingredients
            if max_additional_ingredients is None
            else max_additional_ingredients
        )
        if extra_limit < 0:
            raise ValueError("max_additional_ingredients cannot be negative.")
        if limit is not None and limit < 1:
            raise ValueError("limit must be at least 1 when provided.")

        detected = _detected_names(ingredients)
        available = detected | self.pantry_staples
        assumed_pantry = self.pantry_staples - detected
        ready_now: list[dict[str, Any]] = []
        needs_more: list[dict[str, Any]] = []

        for recipe in self.recipes:
            required = [_normalize_ingredient(item) for item in recipe["required_ingredients"]]
            matched = [item for item in required if item in available]
            missing = [item for item in required if item not in available]
            coverage = round(100.0 * len(matched) / len(required), 1)
            if not matched:
                continue

            recommendation = dict(recipe)
            recommendation.update(
                {
                    "required_ingredient_coverage_percentage": coverage,
                    "matched_required_ingredients": matched,
                    "missing_ingredients": missing,
                    "assumed_pantry_ingredients": [
                        item for item in matched if item in assumed_pantry
                    ],
                }
            )
            if not missing:
                ready_now.append(recommendation)
            elif len(missing) <= extra_limit:
                needs_more.append(recommendation)

        sort_key = lambda recipe: (
            -recipe["required_ingredient_coverage_percentage"],
            len(recipe["missing_ingredients"]),
            recipe["preparation_time_minutes"],
            recipe["name"].lower(),
        )
        ready_now.sort(key=sort_key)
        needs_more.sort(key=sort_key)
        if limit is not None:
            ready_now = ready_now[:limit]
            needs_more = needs_more[:limit]
        return {"ready_now": ready_now, "needs_few_ingredients": needs_more}


def recommend_recipes(
    ingredients: Any,
    database_path: Path | None = None,
    pantry_staples: Sequence[str] = DEFAULT_PANTRY_STAPLES,
    max_additional_ingredients: int = 3,
) -> dict[str, list[dict[str, Any]]]:
    recommender = RecipeRecommender(
        database_path=database_path,
        pantry_staples=pantry_staples,
        max_additional_ingredients=max_additional_ingredients,
    )
    return recommender.recommend(ingredients)
