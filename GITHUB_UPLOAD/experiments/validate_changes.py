
"""
DECEPTICON-X | MODULE 02
Experiment 2.2: Independent Visual Validation

Creates side-by-side comparisons for changed VLM answers.
Human assessment is deliberately kept separate from model output.
"""

import csv
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent

RESULTS_FILE = ROOT / "experiments" / "module_02_full_results.csv"
IMAGE_DIR = ROOT / "examples" / "benchmark_images"

REVIEW_DIR = ROOT / "experiments" / "human_validation"
COMPARISON_DIR = REVIEW_DIR / "comparisons"

REVIEW_CSV = REVIEW_DIR / "human_review.csv"


def create_comparison(original_path, corrupted_path, output_path):

    with Image.open(original_path) as img:
        original = img.convert("RGB")

    with Image.open(corrupted_path) as img:
        corrupted = img.convert("RGB")

    # Standardize both images for visual comparison.
    target_width = 640
    target_height = 420

    original.thumbnail((target_width, target_height))
    corrupted.thumbnail((target_width, target_height))

    canvas = Image.new(
        "RGB",
        (target_width * 2, target_height + 45),
        "white",
    )

    draw = ImageDraw.Draw(canvas)

    canvas.paste(original, (0, 45))
    canvas.paste(corrupted, (target_width, 45))

    draw.text((15, 15), "ORIGINAL IMAGE", fill="black")
    draw.text(
        (target_width + 15, 15),
        "CORRUPTED IMAGE",
        fill="black",
    )

    canvas.save(output_path)


def main():

    if not RESULTS_FILE.exists():
        raise FileNotFoundError(RESULTS_FILE)

    COMPARISON_DIR.mkdir(parents=True, exist_ok=True)

    with open(
        RESULTS_FILE,
        newline="",
        encoding="utf-8",
    ) as file:
        results = list(csv.DictReader(file))

    changed = [
        row for row in results
        if row["condition"] != "baseline"
        and row["matches_baseline"].lower() == "false"
    ]

    review_rows = []

    for index, row in enumerate(changed, start=1):

        original_path = IMAGE_DIR / row["image"]
        corrupted_path = Path(row["image_file"])

        if not original_path.exists():
            print(f"Missing original: {original_path}")
            continue

        if not corrupted_path.exists():
            print(f"Missing corrupted image: {corrupted_path}")
            continue

        comparison_name = f"comparison_{index}.png"
        comparison_path = COMPARISON_DIR / comparison_name

        create_comparison(
            original_path,
            corrupted_path,
            comparison_path,
        )

        review_rows.append({
            "record": index,
            "image": row["image"],
            "condition": row["condition"],
            "question": row["question"],
            "baseline_answer": row["baseline_answer"],
            "observed_answer": row["observed_answer"],
            "comparison_image": str(comparison_path),
            "human_assessment": "",
            "review_notes": "",
        })

    fields = [
        "record",
        "image",
        "condition",
        "question",
        "baseline_answer",
        "observed_answer",
        "comparison_image",
        "human_assessment",
        "review_notes",
    ]

    with open(
        REVIEW_CSV,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(review_rows)

    print("\nDECEPTICON-X | HUMAN VALIDATION")
    print("=" * 55)
    print(f"Changed answers found: {len(changed)}")
    print(f"Comparisons generated: {len(review_rows)}")
    print(f"Review spreadsheet: {REVIEW_CSV}")
    print(f"Comparison images: {COMPARISON_DIR}")
    print("=" * 55)


if __name__ == "__main__":
    main()
