from __future__ import annotations

import hashlib
import html
import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import plotly.graph_objects as go
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parent
SOURCE_ROOT = PROJECT_ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from khana_ai.nutrition import NUTRIENTS, NutritionEstimator  # noqa: E402
from khana_ai.prediction import IngredientPredictor, InvalidImageError  # noqa: E402
from khana_ai.prepare_dataset import CLASSES  # noqa: E402
from khana_ai.recipes import RecipeRecommender  # noqa: E402


CHECKPOINT_PATH = PROJECT_ROOT / "models" / "best_mobilenetv2.pt"
NUTRIENT_LABELS = {
    "calories_kcal": ("Calories", "kcal"),
    "protein_g": ("Protein", "g"),
    "carbohydrates_g": ("Carbohydrates", "g"),
    "fat_g": ("Fat", "g"),
    "fiber_g": ("Fiber", "g"),
}

st.set_page_config(
    page_title="Khana AI - Smart Cooking Assistant",
    page_icon="🍲",
    layout="wide",
    initial_sidebar_state="collapsed",
)
st.markdown(
    """
    <style>
    .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
        background: #f5f7f2 !important; color: #263d30 !important;
    }
    [data-testid="stHeader"] { background: rgba(245,247,242,.85); }
    h1, h2, h3, h4, label, [data-testid="stMarkdownContainer"] p,
    [data-testid="stWidgetLabel"], [data-testid="stMetricLabel"],
    [data-testid="stMetricValue"] { color: #263d30 !important; }
    [data-testid="stCaptionContainer"] p { color: #5f7568 !important; }
    .hero {
        padding: 1.15rem 1.4rem; border-radius: 18px; margin: .2rem 0 1.2rem;
        color: #173c2b; background: linear-gradient(115deg,#e1f1df,#f0f5dd);
        border: 1px solid #d5e7d0;
    }
    .hero p { margin: 0; color: #4b6657; }
    .ingredient-chip {
        display: inline-block; margin: .2rem .35rem .2rem 0; padding: .38rem .72rem;
        border-radius: 999px; background: #e4f2e7; color: #20583a;
        border: 1px solid #c9e2d0; font-size: .9rem; font-weight: 600;
    }
    .section-label {
        color: #527060; text-transform: uppercase; letter-spacing: .08em;
        font-size: .78rem; font-weight: 700;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading the trained CPU model...")
def load_predictor(
    checkpoint_path: str,
    checkpoint_mtime_ns: int,
) -> IngredientPredictor:
    if Path(checkpoint_path).stat().st_mtime_ns != checkpoint_mtime_ns:
        raise RuntimeError("The model checkpoint changed while it was loading. Retry detection.")
    return IngredientPredictor(
        Path(checkpoint_path),
        device="cpu",
    )


@st.cache_resource
def load_recommender(recipe_path: str, recipe_mtime_ns: int) -> RecipeRecommender:
    if Path(recipe_path).stat().st_mtime_ns != recipe_mtime_ns:
        raise RuntimeError("The recipe database changed while it was loading. Retry the search.")
    return RecipeRecommender(database_path=Path(recipe_path))


@st.cache_resource
def load_nutrition_estimator() -> NutritionEstimator:
    return NutritionEstimator()


def decode_image(image_bytes: bytes) -> np.ndarray | None:
    if not image_bytes:
        return None
    encoded = np.frombuffer(image_bytes, dtype=np.uint8)
    return cv2.imdecode(encoded, cv2.IMREAD_COLOR)


def render_nutrition(estimate: dict[str, Any], chart_key: str) -> None:
    st.markdown('<p class="section-label">Estimated nutrition per serving</p>', unsafe_allow_html=True)
    values = estimate["nutrition_per_serving"]
    first_row = st.columns(3)
    second_row = st.columns(2)
    columns = first_row + second_row
    for column, nutrient in zip(columns, NUTRIENTS):
        label, unit = NUTRIENT_LABELS[nutrient]
        value = values[nutrient]
        displayed = "N/A" if value is None else f"{value:.1f} {unit}"
        column.metric(label, displayed)

    chart_values = [
        (NUTRIENT_LABELS[nutrient][0], values[nutrient])
        for nutrient in NUTRIENTS
        if nutrient != "calories_kcal" and values[nutrient] is not None
    ]
    if chart_values:
        figure = go.Figure(
            go.Bar(
                x=[value for _, value in chart_values],
                y=[label for label, _ in chart_values],
                orientation="h",
                marker_color="#4b9b70",
                text=[f"{value:.1f}" for _, value in chart_values],
                textposition="outside",
            )
        )
        figure.update_layout(
            height=235,
            margin=dict(l=8, r=28, t=8, b=8),
            xaxis_title="Grams per serving",
            yaxis_title="",
            showlegend=False,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#334b3c"),
        )
        st.plotly_chart(figure, width="stretch", key=chart_key)

    if estimate["complete"]:
        st.caption(
            "Estimated per serving from this recipe's ingredient weights and local USDA data; "
            "calories are not inferred directly from the photo."
        )
    else:
        missing = ", ".join(estimate["missing_ingredients"]) or "some nutrient values"
        st.warning(
            f"Incomplete estimate: source values are unavailable for {missing}. "
            "Unavailable totals are shown as N/A, not as zero."
        )
    for note in estimate["notes"]:
        st.caption(note)
    st.caption(
        "Nutrition is an estimate. Actual values vary with portion size, cooking method, "
        "ingredient varieties, brands, and substitutions."
    )


def render_recipe_card(
    recipe: dict[str, Any],
    estimator: NutritionEstimator,
    card_index: int,
    section: str,
) -> None:
    with st.container(border=True):
        title_col, match_col, time_col = st.columns([5, 1.4, 1.4])
        title_col.subheader(recipe["name"])
        match_col.metric("Ingredient match", f'{recipe["required_ingredient_coverage_percentage"]:.0f}%')
        time_col.metric("Prep time", f'{recipe["preparation_time_minutes"]} min')
        title_col.caption(f'{recipe["serving_size"]} · {recipe["servings"]} servings')

        missing = recipe["missing_ingredients"]
        if missing:
            st.markdown("**Still needed:** " + ", ".join(missing))
        else:
            st.success("All required recipe ingredients are available.")
        if recipe["assumed_pantry_ingredients"]:
            st.caption(
                "Assumed pantry staples: "
                + ", ".join(recipe["assumed_pantry_ingredients"])
            )

        with st.expander("Cooking instructions"):
            for step_number, instruction in enumerate(recipe["cooking_instructions"], start=1):
                st.markdown(f"{step_number}. {instruction}")

        try:
            estimate = estimator.estimate_recipe(recipe)
        except (KeyError, TypeError, ValueError) as error:
            st.error(f"Could not estimate nutrition for {recipe['name']}: {error}")
        else:
            render_nutrition(
                estimate,
                f"nutrition-{section}-{card_index}-{recipe['name'].lower().replace(' ', '-')}",
            )


st.title("Khana AI - Smart Cooking Assistant")
st.markdown(
    '<div class="hero"><p>Take a top-down countertop photo, detect visible ingredients, '
    "confirm the list, then find recipes with estimated calories per serving. "
    "Calories are estimated from recipe quantities, not directly from image pixels.</p></div>",
    unsafe_allow_html=True,
)

training_report_path = PROJECT_ROOT / "models" / "training_report.json"
with st.expander("Model size, dataset splits & accuracy", expanded=True):
    if not training_report_path.is_file():
        st.info(
            "Training and held-out evaluation details are not available yet. "
            "Train the model to create models/training_report.json."
        )
    else:
        try:
            with training_report_path.open("r", encoding="utf-8") as report_file:
                training_report = json.load(report_file)
        except (OSError, json.JSONDecodeError) as error:
            st.error(f"Could not read the model training report: {error}")
        else:
            model_columns = st.columns(4)
            model_columns[0].metric(
                "Model",
                training_report.get("architecture", "MobileNetV2"),
            )
            model_columns[1].metric(
                "Total parameters",
                f'{training_report.get("total_parameters", 0):,}',
            )
            model_columns[2].metric(
                "Trainable parameters",
                f'{training_report.get("trainable_parameters", 0):,}',
            )
            model_columns[3].metric(
                "Epochs completed",
                str(training_report.get("epochs_completed", "N/A")),
            )
            st.caption(
                f'{len(training_report.get("supported_classes", []))} supported classes · '
                f'batch size {training_report.get("batch_size", "N/A")} · '
                f'seed {training_report.get("seed", "N/A")} · '
                f'threshold {training_report.get("evaluation_threshold", 0.3):.2f}'
            )
            split_counts = training_report.get("split_counts", {})
            split_metrics = training_report.get("split_metrics", {})
            split_rows = []
            total_split_images = sum(split_counts.values())
            for split_name in ("train", "validation", "test"):
                metrics = split_metrics.get(split_name, {})
                count = split_counts.get(split_name, 0)
                split_rows.append(
                    {
                        "Split": split_name.title(),
                        "Images": count,
                        "Share": (
                            f"{100 * count / total_split_images:.1f}%"
                            if total_split_images
                            else "N/A"
                        ),
                        "Label accuracy": f'{metrics.get("label_accuracy", 0):.1%}',
                        "Exact-match accuracy": (
                            f'{metrics.get("exact_match_accuracy", 0):.1%}'
                        ),
                        "Macro F1": f'{metrics.get("f1", 0):.3f}',
                    }
                )
            st.dataframe(split_rows, hide_index=True, width="stretch")
            test_metrics = split_metrics.get("test")
            if test_metrics:
                st.caption(
                    "Test split · Macro precision "
                    f'{test_metrics.get("precision", 0):.3f} · Macro recall '
                    f'{test_metrics.get("recall", 0):.3f} · Macro F1 '
                    f'{test_metrics.get("f1", 0):.3f}'
                )
                with st.expander("Test F1 by ingredient"):
                    per_class = test_metrics.get("per_class", {})
                    st.dataframe(
                        [
                            {"Ingredient": name, **values}
                            for name, values in per_class.items()
                        ],
                        hide_index=True,
                        width="stretch",
                    )
            st.warning(
                training_report.get(
                    "evaluation_note",
                    "Metrics apply only to the evaluated dataset; they do not prove "
                    "performance on mixed countertop photos.",
                )
            )

if not CHECKPOINT_PATH.is_file():
    st.warning(
        "Ingredient detection is unavailable: no trained checkpoint exists at "
        f"`{CHECKPOINT_PATH.relative_to(PROJECT_ROOT)}`. The imported Kaggle subset "
        "has only single-item labels for 10 of 12 ingredients; chickpeas, kidney "
        "beans, and mixed-countertop annotations are missing. Add ingredients "
        "manually to explore recipes and estimated nutrition."
    )
    with st.expander("What is needed to enable ingredient recognition?"):
        st.markdown(
            "The integrated Kaggle produce subset is useful for single-item "
            "classification, but does not contain all 12 classes or mixed-scene labels. "
            "The training command intentionally stops if any output class has no "
            "positive training examples. For this assistant, add images labeled for "
            "every ingredient visible in mixed countertop scenes."
        )
        st.code(
            "image,labels\n"
            "countertop/photo_001.jpg,tomato|onion|potato\n"
            "countertop/photo_002.jpg,apple|banana",
            language="csv",
        )
        st.caption(
            "See README.md for the CPU training steps. Use an ingredient dataset "
            "whose labels and license permit this project, or annotate suitable "
            "countertop images."
        )

left_column, right_column = st.columns([1.05, 0.95], gap="large")
with left_column:
    st.subheader("1 · Add a countertop image")
    st.caption(
        "For best results, use a well-lit top-down photo with raw ingredients spread "
        "in one visible layer and little overlap. The model cannot identify hidden items "
        "or measure ingredient quantities."
    )
    image_source = st.radio(
        "Image source",
        ("Upload image", "Use camera"),
        horizontal=True,
        label_visibility="collapsed",
    )
    image_file = None
    if image_source == "Upload image":
        image_file = st.file_uploader(
            "Choose a countertop photo",
            type=("jpg", "jpeg", "png", "bmp", "webp", "tif", "tiff"),
            help="Use a clear top-down photo; the image is processed locally by the Khana AI model.",
        )
    else:
        image_file = st.camera_input("Take a countertop photo")
        if image_file is None:
            st.info(
                "No camera photo captured. Allow camera access in your browser, or switch "
                "to Upload image."
            )

    image_bytes = image_file.getvalue() if image_file is not None else b""
    image_bgr = decode_image(image_bytes)
    image_signature = hashlib.sha256(image_bytes).hexdigest() if image_bytes else None
    previous_signature = st.session_state.get("image_signature")
    if image_signature != previous_signature:
        st.session_state["image_signature"] = image_signature
        st.session_state["detected_predictions"] = []
        st.session_state["detected_confidence"] = {}
        st.session_state["selected_ingredients"] = []
        st.session_state.pop("recipe_result", None)
        st.session_state.pop("recipe_signature", None)
    if image_file is not None and image_bgr is None:
        st.error("This file is not a readable image. Try another JPG, PNG, or WebP image.")
    elif image_bgr is not None:
        st.image(
            cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB),
            caption="Countertop image",
            width="stretch",
        )

    threshold = st.slider(
        "Detection confidence threshold",
        min_value=0.05,
        max_value=0.95,
        value=0.2,
        step=0.05,
        help=(
            "Lower values show more possible ingredients but may increase false positives. "
            "This prototype was trained only on single-item images."
        ),
    )
    detect_clicked = st.button(
        "Detect Ingredients",
        type="primary",
        width="stretch",
        disabled=image_bgr is None or not CHECKPOINT_PATH.is_file(),
    )

    if detect_clicked and image_bgr is not None:
        try:
            checkpoint_mtime = CHECKPOINT_PATH.stat().st_mtime_ns
            predictor = load_predictor(
                str(CHECKPOINT_PATH),
                checkpoint_mtime,
            )
            result = predictor.predict(image_bgr, threshold=threshold)
            all_scores = predictor.predict_all(image_bgr)
        except (FileNotFoundError, InvalidImageError, OSError, RuntimeError, ValueError) as error:
            st.error(f"Ingredient detection failed: {error}")
        else:
            predictions = result["ingredients"]
            ranked_scores = sorted(
                all_scores.items(),
                key=lambda item: item[1],
                reverse=True,
            )
            if len(predictor.supported_classes) < len(CLASSES):
                unsupported = sorted(set(CLASSES) - set(predictor.supported_classes))
                st.warning(
                    "Prototype model: "
                    + ", ".join(predictor.supported_classes)
                    + ". It was trained on single-item photos and has not been "
                    "validated on mixed countertop scenes. Not available: "
                    + ", ".join(unsupported)
                    + "."
                )
            st.session_state["detected_predictions"] = predictions
            st.session_state["detected_confidence"] = {
                item["name"]: item["confidence"] for item in predictions
            }
            st.session_state["selected_ingredients"] = [
                item["name"] for item in predictions
            ]
            st.session_state.pop("recipe_result", None)
            st.session_state.pop("recipe_signature", None)
            if not predictions:
                st.info(
                    "No ingredients exceeded this threshold. Lower it or add ingredients "
                    "manually below."
                )
            if ranked_scores:
                with st.expander("View model confidence scores", expanded=not predictions):
                    top_scores = ranked_scores[:5]
                    st.caption(
                        "These are model probabilities, not confirmed detections. "
                        "The app only selects classes shown above the detection threshold."
                    )
                    for name, score in top_scores:
                        st.progress(
                            min(score / 100.0, 1.0),
                            text=f"{name}: {score:.1f}%"
                        )

with right_column:
    st.subheader("2 · Review ingredients")
    predictions = st.session_state.get("detected_predictions", [])
    selected_for_display = st.session_state.get("selected_ingredients", [])
    if selected_for_display:
        confidence_by_name = st.session_state.get("detected_confidence", {})

        def render_ingredient_chip(name: str) -> str:
            confidence = confidence_by_name.get(name)
            suffix = f" · {confidence:.1f}%" if confidence is not None else " · added"
            return (
                f'<span class="ingredient-chip">{html.escape(name)}{suffix}</span>'
            )

        chips = "".join(
            render_ingredient_chip(name) for name in selected_for_display
        )
        st.markdown(chips, unsafe_allow_html=True)
    elif predictions:
        st.caption("Remove all detections or add ingredients from the selector below.")
    else:
        st.caption("Detected ingredients will appear here after model inference.")

    if "selected_ingredients" not in st.session_state:
        st.session_state["selected_ingredients"] = []
    selected_ingredients = st.multiselect(
        "Add or remove ingredients",
        options=list(CLASSES),
        key="selected_ingredients",
        help="Remove a selected item with ×, or choose another ingredient from the list.",
    )
    st.caption("You can remove detected items or add ingredients that the model missed.")
    find_clicked = st.button(
        "Find Recipes",
        type="primary",
        width="stretch",
        disabled=not selected_ingredients,
    )

    if find_clicked and selected_ingredients:
        try:
            recipes_path = PROJECT_ROOT / "data" / "recipes.json"
            recommender = load_recommender(
                str(recipes_path),
                recipes_path.stat().st_mtime_ns,
            )
            st.session_state["recipe_result"] = recommender.recommend(
                selected_ingredients,
                limit=4,
            )
            st.session_state["recipe_signature"] = tuple(sorted(selected_ingredients))
        except (FileNotFoundError, OSError, ValueError) as error:
            st.error(f"Recipe search failed: {error}")

recipe_result = st.session_state.get("recipe_result")
recipe_signature = st.session_state.get("recipe_signature")
if recipe_result is not None:
    if recipe_signature != tuple(sorted(st.session_state.get("selected_ingredients", []))):
        st.info("Ingredient selection changed. Select Find Recipes to refresh these results.")
    else:
        st.divider()
        st.subheader("3 · Recipes for your ingredients")
        st.caption(
            "Match percentage uses required ingredients. Salt, water, oil, and common "
            "spices may be treated as pantry staples by the recipe matcher."
        )
        try:
            estimator = load_nutrition_estimator()
        except (FileNotFoundError, OSError, ValueError) as error:
            st.error(f"Nutrition estimates are unavailable: {error}")
            estimator = None

        groups = (
            ("Ready to cook", "ready_now"),
            ("A few ingredients to go", "needs_few_ingredients"),
        )
        for heading, group_key in groups:
            recipes = recipe_result[group_key]
            st.markdown(f"### {heading}")
            if not recipes:
                st.info("No recipes in this group yet. Try adding another ingredient.")
            elif estimator is not None:
                for index, recipe in enumerate(recipes):
                    render_recipe_card(recipe, estimator, index, group_key)

st.divider()
st.caption(
    "Khana AI is a demonstration assistant, not a medical nutrition service. "
    "Nutrition totals are only as complete as the locally available ingredient data."
)
