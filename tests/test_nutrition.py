import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from khana_ai.nutrition import NUTRIENTS, NutritionEstimator  # noqa: E402
from khana_ai.recipes import RecipeRecommender  # noqa: E402


class NutritionEstimatorTests(unittest.TestCase):
    def setUp(self):
        self.estimator = NutritionEstimator()
        self.recipes = RecipeRecommender(pantry_staples=[]).recipes
        self.recipes_by_name = {recipe["name"]: recipe for recipe in self.recipes}

    def test_recipe_totals_and_serving_division_use_local_100g_values(self):
        recipe = self.recipes_by_name["Aloo Gobi"]
        estimate = self.estimator.estimate_recipe(recipe)

        self.assertTrue(estimate["complete"])
        self.assertEqual(estimate["total_nutrition"]["calories_kcal"], 767.4)
        self.assertEqual(estimate["nutrition_per_serving"]["calories_kcal"], 191.8)
        self.assertEqual(estimate["servings"], 4)
        self.assertEqual(estimate["missing_ingredients"], [])

    def test_missing_food_data_is_not_reported_as_zero(self):
        recipe = self.recipes_by_name["Paneer Bhurji"]
        estimate = self.estimator.estimate_recipe(recipe)

        self.assertFalse(estimate["complete"])
        self.assertEqual(estimate["missing_ingredients"], ["paneer"])
        self.assertTrue(
            all(estimate["nutrition_per_serving"][nutrient] is None for nutrient in NUTRIENTS)
        )
        self.assertIn("paneer", estimate["missing_nutrients"]["protein_g"])

    def test_quantities_cover_all_local_recipes(self):
        self.assertEqual(len(self.recipes), 25)
        self.assertEqual(
            {name.lower().replace("-", " ") for name in self.recipes_by_name},
            {name for name in self.estimator.recipe_quantities},
        )
        for recipe in self.recipes:
            estimate = self.estimator.estimate_recipe(recipe)
            self.assertEqual(estimate["servings"], recipe["servings"])
            self.assertTrue(
                all(
                    amount >= 0
                    for amount in estimate["ingredient_quantities_g"].values()
                )
            )

    def test_unknown_recipe_has_an_explicit_error(self):
        with self.assertRaisesRegex(KeyError, "No ingredient quantities"):
            self.estimator.estimate_recipe({"name": "Unlisted Recipe", "servings": 2})

    def test_unavailable_food_is_documented_in_estimate(self):
        recipe = self.recipes_by_name["Masala Dosa"]
        estimate = self.estimator.estimate_recipe(recipe)

        self.assertIn("urad dal", estimate["missing_ingredients"])
        self.assertTrue(any("urad dal" in note for note in estimate["notes"]))


if __name__ == "__main__":
    unittest.main()
