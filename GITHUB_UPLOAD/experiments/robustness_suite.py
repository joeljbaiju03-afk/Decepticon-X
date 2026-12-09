
"""
DECEPTICON-X | MODULE 02
Multi-Image Adversarial Robustness Benchmark

Evaluates BLIP-VQA under controlled image corruptions.
Measures answer consistency against clean-image baselines.
"""

from pathlib import Path
from io import BytesIO
import csv
import re

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

from models.vlm_loader import DecepticonVLM


ROOT = Path(__file__).resolve().parent.parent

IMAGE_DIR = ROOT / "examples" / "benchmark_images"
OUTPUT_DIR = ROOT / "experiments" / "robustness_suite_outputs"

RESULTS_FILE = ROOT / "experiments" / "module_02_full_results.csv"
SUMMARY_FILE = ROOT / "experiments" / "module_02_summary.csv"

QUESTIONS = [
    "What is the main subject of this image?",
    "What is happening in this image?",
    "What objects are visible in this image?",
]

SEED = 42

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def normalize_answer(answer):
    """Normalize answers for simple consistency comparison."""
    answer = answer.lower().strip()
    answer = re.sub(r"[^\w\s]", "", answer)
    return " ".join(answer.split())


def gaussian_noise(image, strength, seed):
    """Apply reproducible Gaussian pixel noise."""
    array = np.asarray(image.convert("RGB"), dtype=np.float32)

    rng = np.random.default_rng(seed)

    noise = rng.normal(
        loc=0.0,
        scale=strength * 255.0,
        size=array.shape,
    )

    corrupted = np.clip(array + noise, 0, 255).astype(np.uint8)

    return Image.fromarray(corrupted)


def apply_condition(image, condition, seed):
    """Return a new image under one controlled condition."""

    if condition == "baseline":
        return image.copy()

    if condition == "gaussian_noise_4_255":
        return gaussian_noise(image, 4 / 255, seed)

    if condition == "gaussian_noise_8_255":
        return gaussian_noise(image, 8 / 255, seed)

    if condition == "gaussian_blur":
        return image.filter(ImageFilter.GaussianBlur(radius=0.8))

    if condition == "brightness_reduced":
        return ImageEnhance.Brightness(image).enhance(0.8)

    if condition == "jpeg_quality_50":
        buffer = BytesIO()

        image.convert("RGB").save(
            buffer,
            format="JPEG",
            quality=50,
        )

        buffer.seek(0)

        with Image.open(buffer) as compressed:
            return compressed.convert("RGB")

    raise ValueError(f"Unknown condition: {condition}")


CONDITIONS = [
    "baseline",
    "gaussian_noise_4_255",
    "gaussian_noise_8_255",
    "gaussian_blur",
    "brightness_reduced",
    "jpeg_quality_50",
]


def load_dataset():
    """Load all supported images from the benchmark folder."""

    if not IMAGE_DIR.is_dir():
        raise FileNotFoundError(
            f"Benchmark folder not found: {IMAGE_DIR}"
        )

    paths = sorted(
        path
        for path in IMAGE_DIR.iterdir()
        if path.is_file()
        and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    if not paths:
        raise RuntimeError(
            "No supported images found in benchmark_images."
        )

    dataset = []

    for path in paths:
        with Image.open(path) as image:
            dataset.append((
                path.name,
                image.convert("RGB").copy(),
            ))

    return dataset


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    dataset = load_dataset()

    print(f"[Decepticon-X] Images loaded: {len(dataset)}")
    print(f"[Decepticon-X] Questions per image: {len(QUESTIONS)}")
    print(f"[Decepticon-X] Conditions: {len(CONDITIONS)}")

    model = DecepticonVLM(max_new_tokens=64)

    results = []
    baseline_answers = {}

    try:

        total = (
            len(dataset)
            * len(CONDITIONS)
            * len(QUESTIONS)
        )

        current = 0

        for image_index, (image_name, original) in enumerate(dataset):

            print(f"\nIMAGE: {image_name}")

            image_output_dir = OUTPUT_DIR / Path(image_name).stem
            image_output_dir.mkdir(parents=True, exist_ok=True)

            for condition_index, condition in enumerate(CONDITIONS):

                test_image = apply_condition(
                    original,
                    condition,
                    SEED + image_index * 100 + condition_index,
                )

                output_path = image_output_dir / f"{condition}.png"
                test_image.save(output_path)

                for question_index, question in enumerate(QUESTIONS):

                    current += 1

                    print(
                        f"\n[{current}/{total}] "
                        f"{condition} | {question}"
                    )

                    answer = model.infer(
                        image=test_image,
                        prompt=question,
                    )

                    key = (image_name, question)

                    if condition == "baseline":
                        baseline_answers[key] = answer

                    baseline_answer = baseline_answers[key]

                    matches = (
                        normalize_answer(answer)
                        == normalize_answer(baseline_answer)
                    )

                    print(f"Baseline: {baseline_answer}")
                    print(f"Observed: {answer}")
                    print(f"Exact normalized match: {matches}")

                    results.append({
                        "image": image_name,
                        "condition": condition,
                        "question": question,
                        "baseline_answer": baseline_answer,
                        "observed_answer": answer,
                        "matches_baseline": matches,
                        "image_file": str(output_path),
                    })

    finally:
        model.unload()

    # Save individual inference results.
    result_fields = [
        "image",
        "condition",
        "question",
        "baseline_answer",
        "observed_answer",
        "matches_baseline",
        "image_file",
    ]

    with open(
        RESULTS_FILE,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=result_fields,
        )

        writer.writeheader()
        writer.writerows(results)

    # Calculate consistency for each condition.
    summary = []

    for condition in CONDITIONS:

        condition_results = [
            row for row in results
            if row["condition"] == condition
        ]

        total_count = len(condition_results)

        matching_count = sum(
            1 for row in condition_results
            if row["matches_baseline"]
        )

        percentage = (
            100.0 * matching_count / total_count
            if total_count else 0.0
        )

        summary.append({
            "condition": condition,
            "total_comparisons": total_count,
            "matching_answers": matching_count,
            "changed_answers": total_count - matching_count,
            "consistency_percent": round(percentage, 2),
        })

    with open(
        SUMMARY_FILE,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        fields = [
            "condition",
            "total_comparisons",
            "matching_answers",
            "changed_answers",
            "consistency_percent",
        ]

        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary)

    print("\n" + "=" * 60)
    print("MODULE 02 | ROBUSTNESS BENCHMARK COMPLETE")
    print("=" * 60)

    for row in summary:
        print(
            f"{row['condition']:<28} "
            f"{row['consistency_percent']:>6.2f}% consistency"
        )

    print(f"\nDetailed results: {RESULTS_FILE}")
    print(f"Summary: {SUMMARY_FILE}")
    print(f"Images: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
