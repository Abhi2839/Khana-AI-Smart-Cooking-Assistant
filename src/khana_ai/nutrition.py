"""Ingredient-based recipe nutrition estimates using local USDA data."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_NUTRITION_DATABASE = PROJECT_ROOT / "data" / "nutrition_per_100g.json"
DEFAULT_RECIPE_QUANTITIES = PROJECT_ROOT / "data" / "recipe_quantities.json"
NUTRIENTS = (
    "calories_kcal",
    "protein_g",
    "carbohydrates_g",
    "fat_g",
    "fiber_g",
)


def _normalize(value: str) -> str:
    return " ".join(re.sub(r"[_-]+", " ", value.strip().lower()).split())


class NutritionEstimator:
    """Calculate per-serving nutrition from ingredient weights and local data."""

    def __init__(
        self,
        database_path: Path | None = None,
        quantities_path: Path | None = None,
    ) -> None:
        self.database_path = Path(database_path or DEFAULT_NUTRITION_DATABASE)
        self.quantities_path = Path(quantities_path or DEFAULT_RECIPE_QUANTITIES)
        self.nutrition_data = self._load_nutrition_data()
        self.recipe_quantities = self._load_recipe_quantities()

    def _read_json(self, path: Path, label: str) -> dict[str, Any]:
        if not path.is_file():
            raise FileNotFoundError(f"{label} does not exist: {path}")
        with path.open("r", encoding="utf-8") as stream:
            payload = json.load(stream)
        if not isinstance(payload, dict):
            raise ValueError(f"{label} must contain a JSON object.")
        return payload

    def _load_nutrition_data(self) -> dict[str, Any]:
        payload = self._read_json(self.database_path, "Nutrition database")
        ingredients = payload.get("ingredients")
        if not isinstance(ingredients, dict):
            raise ValueError("Nutrition database needs an 'ingredients' object.")
        unavailable = payload.get("unavailable_ingredients", {})
        if not isinstance(unavailable, dict) or any(
            not isinstance(name, str)
            or not isinstance(record, dict)
            or not isinstance(record.get("reason"), str)
            or not record["reason"].strip()
            for name, record in unavailable.items()
        ):
            raise ValueError("Unavailable ingredients need a non-empty reason.")

        for name, record in ingredients.items():
            if not isinstance(name, str) or not isinstance(record, dict):
                raise ValueError("Nutrition database ingredient records must be objects.")
            values = record.get("values_per_100g")
            if not isinstance(values, dict):
                raise ValueError(f"Missing values_per_100g for ingredient: {name}")
            for nutrient, value in values.items():
                if nutrient not in NUTRIENTS:
                    raise ValueError(f"Unknown nutrient {nutrient!r} for {name}.")
                if value is not None and (
                    not isinstance(value, (int, float))
                    or isinstance(value, bool)
                    or not math.isfinite(value)
                    or value < 0
                ):
                    raise ValueError(f"Invalid {nutrient} value for {name}.")
        return payload

    def _load_recipe_quantities(self) -> dict[str, Any]:
        payload = self._read_json(self.quantities_path, "Recipe quantity database")
        recipes = payload.get("recipes")
        if not isinstance(recipes, dict) or not recipes:
            raise ValueError("Recipe quantity database needs a non-empty 'recipes' object.")

        normalized: dict[str, Any] = {}
        for recipe_name, recipe_data in recipes.items():
            if not isinstance(recipe_name, str) or not isinstance(recipe_data, dict):
                raise ValueError("Recipe quantity entries must be objects.")
            ingredients = recipe_data.get("ingredients_g")
            if not isinstance(ingredients, dict) or not ingredients:
                raise ValueError(f"Recipe has no ingredient quantities: {recipe_name}")
            notes = recipe_data.get("notes", [])
            if not isinstance(notes, list) or not all(
                isinstance(note, str) and note.strip() for note in notes
            ):
                raise ValueError(f"Invalid notes for recipe quantities: {recipe_name}")
            for name, grams in ingredients.items():
                if (
                    not isinstance(name, str)
                    or not name.strip()
                    or not isinstance(grams, (int, float))
                    or isinstance(grams, bool)
                    or not math.isfinite(grams)
                    or grams < 0
                ):
                    raise ValueError(
                        f"Invalid ingredient quantity for {recipe_name}: {name}={grams!r}"
                    )
            key = _normalize(recipe_name)
            if key in normalized:
                raise ValueError(f"Duplicate recipe quantity entry: {recipe_name}")
            normalized[key] = recipe_data
        return normalized

    def estimate_recipe(self, recipe: dict[str, Any]) -> dict[str, Any]:
        """Return totals and per-serving estimates, flagging all unavailable data."""
        if not isinstance(recipe, dict) or not isinstance(recipe.get("name"), str):
            raise TypeError("recipe must be an object with a string 'name'.")
        recipe_name = recipe["name"]
        quantity_record = self.recipe_quantities.get(_normalize(recipe_name))
        if quantity_record is None:
            raise KeyError(f"No ingredient quantities are defined for {recipe_name!r}.")

        servings = recipe.get("servings")
        if (
            not isinstance(servings, (int, float))
            or isinstance(servings, bool)
            or not math.isfinite(servings)
            or servings <= 0
        ):
            raise ValueError(f"Recipe has an invalid serving count: {recipe_name}")

        ingredient_data = self.nutrition_data["ingredients"]
        unavailable = self.nutrition_data.get("unavailable_ingredients", {})
        totals = {nutrient: 0.0 for nutrient in NUTRIENTS}
        missing_by_nutrient: dict[str, set[str]] = {
            nutrient: set() for nutrient in NUTRIENTS
        }
        missing_ingredients: set[str] = set()
        notes: set[str] = set(quantity_record.get("notes", []))

        for ingredient, grams in quantity_record["ingredients_g"].items():
            record = ingredient_data.get(ingredient)
            if record is None:
                missing_ingredients.add(ingredient)
                for nutrient in NUTRIENTS:
                    missing_by_nutrient[nutrient].add(ingredient)
                unavailable_record = unavailable.get(ingredient, {})
                reason = unavailable_record.get("reason")
                if reason:
                    notes.add(f"{ingredient}: {reason}")
                continue

            if record.get("mapping_note"):
                notes.add(f"{ingredient}: {record['mapping_note']}")
            values = record["values_per_100g"]
            for nutrient in NUTRIENTS:
                value = values.get(nutrient)
                if value is None:
                    missing_by_nutrient[nutrient].add(ingredient)
                else:
                    totals[nutrient] += value * grams / 100.0

        complete_totals = {
            nutrient: (
                round(total, 1)
                if not missing_by_nutrient[nutrient]
                else None
            )
            for nutrient, total in totals.items()
        }
        per_serving = {
            nutrient: (
                round(total / servings, 1)
                if total is not None
                else None
            )
            for nutrient, total in complete_totals.items()
        }
        missing_nutrients = {
            nutrient: sorted(names)
            for nutrient, names in missing_by_nutrient.items()
            if names
        }
        return {
            "recipe_name": recipe_name,
            "servings": servings,
            "total_nutrition": complete_totals,
            "nutrition_per_serving": per_serving,
            "complete": not missing_nutrients,
            "missing_ingredients": sorted(missing_ingredients),
            "missing_nutrients": missing_nutrients,
            "notes": sorted(notes),
            "ingredient_quantities_g": dict(quantity_record["ingredients_g"]),
        }
