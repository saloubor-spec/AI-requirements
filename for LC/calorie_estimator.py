"""
calorie_estimator.py
────────────────────
Calorie estimation module for the Food Instance Segmentation pipeline.

Workflow:
    Image → YOLOv8-seg inference → mask area extraction
         → portion weight heuristic → nutrition DB lookup → kcal output

Usage:
    from calorie_estimator import CalorieEstimator
    estimator = CalorieEstimator("food_nutrition.csv", "x45.yaml")
    report    = estimator.estimate_from_image("meal.jpg", model)
"""

import csv
import yaml
import numpy as np
from pathlib import Path
from ultralytics import YOLO
from PIL import Image


# ─────────────────────────────────────────────
# 1. Nutrition Database Loader
# ─────────────────────────────────────────────

class NutritionDB:
    """
    Loads the nutrition CSV into a dict keyed by class name.

    CSV format (food_nutrition.csv):
        id, class_name, kcal_per_100g, protein_g, carbs_g, fat_g,
        fiber_g, serving_size_g, notes
    """

    def __init__(self, csv_path: str):
        self.db = {}
        with open(csv_path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                name = row["class_name"].strip().lower()
                self.db[name] = {
                    "kcal":    float(row["kcal_per_100g"]),
                    "protein": float(row["protein_g"]),
                    "carbs":   float(row["carbs_g"]),
                    "fat":     float(row["fat_g"]),
                    "fiber":   float(row["fiber_g"]),
                    "serving": float(row["serving_size_g"]),
                }

    def get(self, class_name: str) -> dict:
        key = class_name.strip().lower()
        # exact match first, then fallback to "other ingredients"
        return self.db.get(key, self.db["other ingredients"])


# ─────────────────────────────────────────────
# 2. Portion Weight Heuristic
# ─────────────────────────────────────────────

# Empirical scale factor: maps (mask_area / image_area) → estimated grams.
# Calibration logic:
#   A "typical" single serving fills ~15-25% of a plate-framed photo.
#   Average serving ≈ 150 g  →  factor ≈ 150 / 0.20 = 750
#   Clamped to [10 g, 600 g] to suppress outliers.
#
# Class-specific density multipliers refine estimates for
# foods that look larger or smaller than their actual weight.

DENSITY_MULTIPLIER = {
    # lighter / low-density foods
    "french fries":        1.0,
    "lettuce":             0.5,   # very voluminous, low weight
    "broccoli":            0.8,
    "cauliflower":         0.8,
    "cilantro mint":       0.3,   # small garnish
    "spring onion":        0.4,
    # denser / heavier foods
    "steak":               1.4,
    "pork":                1.3,
    "chicken duck":        1.3,
    "rice":                1.5,   # compact when cooked
    "pasta":               1.4,
    "noodles":             1.3,
    "potato":              1.5,
    "bread":               0.9,
    # default for everything else → 1.0
}

BASE_FACTOR  = 750    # grams per unit image-fraction
MIN_GRAMS    = 10
MAX_GRAMS    = 600


def estimate_grams(mask_np: np.ndarray, class_name: str) -> float:
    """
    Estimate the portion weight in grams from a binary mask.

    Parameters
    ----------
    mask_np    : 2-D binary numpy array (0/1), same H×W as original image
    class_name : food class name string

    Returns
    -------
    float : estimated grams
    """
    total_pixels = mask_np.shape[0] * mask_np.shape[1]
    if total_pixels == 0:
        return 0.0

    mask_fraction = float(mask_np.sum()) / total_pixels
    multiplier    = DENSITY_MULTIPLIER.get(class_name.lower(), 1.0)
    grams         = mask_fraction * BASE_FACTOR * multiplier
    return float(np.clip(grams, MIN_GRAMS, MAX_GRAMS))


# ─────────────────────────────────────────────
# 3. Main Estimator Class
# ─────────────────────────────────────────────

class CalorieEstimator:
    """
    End-to-end calorie estimation from a food image using a trained
    YOLOv8-seg model and the nutrition CSV database.

    Parameters
    ----------
    csv_path  : path to food_nutrition.csv
    yaml_path : path to x45.yaml (contains id→name mapping)
    """

    def __init__(self, csv_path: str, yaml_path: str):
        self.db = NutritionDB(csv_path)

        with open(yaml_path) as f:
            cfg = yaml.safe_load(f)
        # {0: 'french fries', 1: 'biscuit', ...}
        self.id_to_name: dict = cfg["names"]

    # ------------------------------------------------------------------
    def estimate_from_result(self, result) -> dict:
        """
        Given a single YOLOv8 result object, return a structured report.

        Parameters
        ----------
        result : ultralytics.engine.results.Results

        Returns
        -------
        dict with keys:
            items      – list of per-food-item dicts
            total_kcal – float
            total_protein_g, total_carbs_g, total_fat_g – floats
        """
        items      = []
        total_kcal = 0.0
        total_prot = 0.0
        total_carb = 0.0
        total_fat  = 0.0

        if result.masks is None:
            return {
                "items": [], "total_kcal": 0.0,
                "total_protein_g": 0.0, "total_carbs_g": 0.0,
                "total_fat_g": 0.0, "warning": "No masks detected"
            }

        for i, mask_tensor in enumerate(result.masks.data):
            cls_id     = int(result.boxes.cls[i].item())
            confidence = float(result.boxes.conf[i].item())
            cls_name   = self.id_to_name.get(cls_id, "other ingredients")
            nutrition  = self.db.get(cls_name)

            mask_np    = mask_tensor.cpu().numpy().astype(np.uint8)
            grams      = estimate_grams(mask_np, cls_name)

            kcal    = (nutrition["kcal"]    / 100) * grams
            protein = (nutrition["protein"] / 100) * grams
            carbs   = (nutrition["carbs"]   / 100) * grams
            fat     = (nutrition["fat"]     / 100) * grams

            total_kcal += kcal
            total_prot += protein
            total_carb += carbs
            total_fat  += fat

            items.append({
                "class_id":    cls_id,
                "class_name":  cls_name,
                "confidence":  round(confidence, 3),
                "est_grams":   round(grams, 1),
                "kcal":        round(kcal, 1),
                "protein_g":   round(protein, 2),
                "carbs_g":     round(carbs, 2),
                "fat_g":       round(fat, 2),
            })

        return {
            "items":          items,
            "total_kcal":     round(total_kcal, 1),
            "total_protein_g": round(total_prot, 2),
            "total_carbs_g":  round(total_carb, 2),
            "total_fat_g":    round(total_fat, 2),
        }

    # ------------------------------------------------------------------
    def estimate_from_image(self, image_path: str, model: YOLO,
                            imgsz: int = 640, conf: float = 0.25) -> dict:
        """
        Run full inference + estimation on a single image file.

        Returns the same structured report as estimate_from_result(),
        plus an 'image_path' key.
        """
        results = model.predict(image_path, imgsz=imgsz, conf=conf, verbose=False)
        report  = self.estimate_from_result(results[0])
        report["image_path"] = str(image_path)
        return report

    # ------------------------------------------------------------------
    @staticmethod
    def print_report(report: dict):
        """Pretty-print a calorie estimation report."""
        print("\n" + "═" * 60)
        print(f"  CALORIE ESTIMATION REPORT")
        if "image_path" in report:
            print(f"  Image : {Path(report['image_path']).name}")
        print("═" * 60)

        if not report["items"]:
            print("  ⚠  No food items detected.")
        else:
            header = f"  {'Food Item':<22} {'Grams':>7} {'kcal':>7} {'Prot':>7} {'Carbs':>7} {'Fat':>6}"
            print(header)
            print("  " + "─" * 58)
            for item in report["items"]:
                print(
                    f"  {item['class_name']:<22} "
                    f"{item['est_grams']:>6.0f}g "
                    f"{item['kcal']:>6.0f}  "
                    f"{item['protein_g']:>5.1f}g "
                    f"{item['carbs_g']:>5.1f}g "
                    f"{item['fat_g']:>5.1f}g"
                )

        print("  " + "─" * 58)
        print(
            f"  {'TOTAL':<22} "
            f"{'':>7} "
            f"{report['total_kcal']:>6.0f}  "
            f"{report['total_protein_g']:>5.1f}g "
            f"{report['total_carbs_g']:>5.1f}g "
            f"{report['total_fat_g']:>5.1f}g"
        )
        print("═" * 60 + "\n")


# ─────────────────────────────────────────────
# 4. Batch Evaluation on Test Set
# ─────────────────────────────────────────────

# def evaluate_on_test_set(model_path: str, csv_path: str,
#                          yaml_path: str, test_images_dir: str,
#                          max_images: int = None):
#     """
#     Run calorie estimation across the entire test split and
#     print aggregated statistics.

#     Parameters
#     ----------
#     model_path      : path to best.pt
#     csv_path        : path to food_nutrition.csv
#     yaml_path       : path to x45.yaml
#     test_images_dir : path to images/test folder
#     max_images      : cap number of images (None = all)
#     """
#     model     = YOLO(model_path)
#     estimator = CalorieEstimator(csv_path, yaml_path)

#     image_paths = list(Path(test_images_dir).glob("*.jpg")) + \
#                   list(Path(test_images_dir).glob("*.png"))
#     if max_images:
#         image_paths = image_paths[:max_images]

#     all_kcal   = []
#     no_det     = 0

#     for img_path in image_paths:
#         report = estimator.estimate_from_image(str(img_path), model)
#         if not report["items"]:
#             no_det += 1
#             continue
#         all_kcal.append(report["total_kcal"])
#         estimator.print_report(report)

#     print("\n" + "═" * 60)
#     print("  BATCH STATISTICS")
#     print("═" * 60)
#     print(f"  Images processed : {len(image_paths)}")
#     print(f"  No detection     : {no_det}")
#     if all_kcal:
#         print(f"  Mean kcal/image  : {np.mean(all_kcal):.1f}")
#         print(f"  Min  kcal/image  : {np.min(all_kcal):.1f}")
#         print(f"  Max  kcal/image  : {np.max(all_kcal):.1f}")
#     print("═" * 60)


# ─────────────────────────────────────────────
# 5. Quick Demo (run as script)
# ─────────────────────────────────────────────

# if __name__ == "__main__":
#     import sys

#     MODEL_PATH  = "/kaggle/working/detection_model/yolo_food_seg/weights/best.pt"
#     CSV_PATH    = "food_nutrition.csv"
#     YAML_PATH   = "/kaggle/working/dataset_45/x45.yaml"
#     TEST_DIR    = "/kaggle/working/dataset_45/images/test"

#     # ── single image demo ──────────────────────────────────────────
#     if len(sys.argv) > 1:
#         img = sys.argv[1]
#         model     = YOLO(MODEL_PATH)
#         estimator = CalorieEstimator(CSV_PATH, YAML_PATH)
#         report    = estimator.estimate_from_image(img, model)
#         CalorieEstimator.print_report(report)

#     # ── batch test-set eval ────────────────────────────────────────
#     else:
#         evaluate_on_test_set(
#             model_path      = MODEL_PATH,
#             csv_path        = CSV_PATH,
#             yaml_path       = YAML_PATH,
#             test_images_dir = TEST_DIR,
#             max_images      = 20,   # set None for full test set
#         )
