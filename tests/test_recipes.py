import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from khana_ai.recipes import RecipeRecommender  # noqa: E402


class RecipeRecommenderTests(unittest.TestCase):
    def setUp(self):
        self.recommender = RecipeRecommender(pantry_staples=["salt"])

    def test_local_database_contains_required_indian_recipes_and_fields(self):
        recipes = self.recommender.recipes
        names = {recipe["name"] for recipe in recipes}
        required_names = {
            "Aloo Gobi",
            "Chana Masala",
            "Aloo Paratha",
            "Mixed Vegetable Curry",
            "Vegetable Pulao",
            "Rajma Masala",
            "Chole Salad",
            "Vegetable Sandwich",
            "Tomato Soup",
            "Cucumber Salad",
            "Dal Tadka",
            "Vegetable Khichdi",
        }

        self.assertGreaterEqual(len(recipes), 20)
        self.assertTrue(required_names.issubset(names))
        for recipe in recipes:
            self.assertTrue(recipe["required_ingredients"])
            self.assertTrue(recipe["optional_ingredients"] is not None)
            self.assertGreater(recipe["preparation_time_minutes"], 0)
            self.assertTrue(recipe["cooking_instructions"])
            self.assertGreater(recipe["servings"], 0)
            self.assertTrue(recipe["serving_size"])

    def test_ranked_recommendations_have_coverage_and_missing_ingredients(self):
        result = self.recommender.recommend(
            {
                "ingredients": [
                    {"name": "tomato", "confidence": 95.0},
                    {"name": "cucumber", "confidence": 87.0},
                    {"name": "onion", "confidence": 82.0},
                ]
            },
            max_additional_ingredients=1,
        )

        self.assertEqual(result["ready_now"], [])
        self.assertTrue(result["needs_few_ingredients"])
        top = result["needs_few_ingredients"][0]
        self.assertIn(top["name"], {"Cucumber Salad", "Tomato Cucumber Kachumber"})
        self.assertEqual(top["required_ingredient_coverage_percentage"], 80.0)
        self.assertEqual(top["missing_ingredients"], ["lemon"])

    def test_ready_recipe_and_ingredient_normalization(self):
        result = self.recommender.recommend(
            ["tomato", "cucumber", "onion", "lemon", "salt", "green_peas"],
            max_additional_ingredients=1,
        )
        ready_names = {recipe["name"] for recipe in result["ready_now"]}

        self.assertIn("Cucumber Salad", ready_names)
        self.assertIn("Tomato Cucumber Kachumber", ready_names)
        self.assertTrue(
            all(
                recipe["required_ingredient_coverage_percentage"] == 100.0
                for recipe in result["ready_now"]
            )
        )


if __name__ == "__main__":
    unittest.main()
