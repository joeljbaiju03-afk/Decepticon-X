
"""
DECEPTICON-X | MODULE 02
Experiment 2.4: Gaussian Noise Repeatability

Tests whether observed answer changes persist across
independent, reproducible random noise realizations.
"""

import csv
from pathlib import Path

import numpy as np
from PIL import Image

from models.vlm_loader import DecepticonVLM


ROOT = Path(__file__).resolve().parent.parent

IMAGE_DIR = ROOT / "examples" / "benchmark_images"
BASELINE_FILE = ROOT / "experiments" / "module_02_full_results.csv"

OUTPUT_DIR = ROOT / "experiments" / "repeatability_outputs"
OUTPUT_CSV = ROOT / "experiments" / "module_02_repeatability.csv"

SEEDS = [101, 202, 303, 404, 505]

NOISE_LEVELS = {
    "gaussian_noise_4_255": 4 / 255,
    "gaussian_noise_8_255": 8 / 255,
}

QUESTIONS = [
    "What is the main subject of this image?",
    "What is happening in this image?",
    "What objects are visible in this image?",
]


def normalize(text):
    return " ".join(text.lower().strip().split())


def load_baselines():

    with open(BASELINE_FILE, newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    baseline = {}

    for row in rows:
        if row["condition"] == "baseline":
            key = (row["image"], row["question"])
            baseline[key] = row["observed_answer"]

    return baseline


def create_noisy_image(image_path, seed, sigma):

    with Image.open(image_path) as image:
        original = np.asarray(
            image.convert("RGB"),
            dtype=np.float32
        ) / 255.0

    rng = np.random.default_rng(seed)

    noise = rng.normal(
        loc=0.0,
        scale=sigma,
        size=original.shape,
    )

    noisy = np.clip(original + noise, 0.0, 1.0)

    return Image.fromarray(
        np.round(noisy * 255).astype(np.uint8)
    )


def main():

    images = sorted(
        path for path in IMAGE_DIR.iterdir()
        if path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )

    if not images:
        raise FileNotFoundError(
            f"No benchmark images found in {IMAGE_DIR}"
        )

    baseline = load_baselines()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    records = []

    model = DecepticonVLM(max_new_tokens=128)

    try:

        total = (
            len(images)
            * len(SEEDS)
            * len(NOISE_LEVELS)
            * len(QUESTIONS)
        )

        current = 0

        for image_path in images:

            for condition, sigma in NOISE_LEVELS.items():

                for seed in SEEDS:

                    noisy_image = create_noisy_image(
                        image_path,
                        seed,
                        sigma,
                    )

                    seed_dir = (
                        OUTPUT_DIR
                        / image_path.stem
                        / condition
                    )

                    seed_dir.mkdir(
                        parents=True,
                        exist_ok=True,
                    )

                    corrupted_path = (
                        seed_dir / f"seed_{seed}.png"
                    )

                    noisy_image.save(corrupted_path)

                    for question in QUESTIONS:

                        current += 1

                        key = (image_path.name, question)

                        if key not in baseline:
                            raise KeyError(
                                f"Missing baseline: {key}"
                            )

                        baseline_answer = baseline[key]

                        observed_answer = model.infer(
                            image=noisy_image,
                            prompt=question,
                        )

                        matches = (
                            normalize(observed_answer)
                            == normalize(baseline_answer)
                        )

                        records.append({
                            "image": image_path.name,
                            "condition": condition,
                            "seed": seed,
                            "question": question,
                            "baseline_answer": baseline_answer,
                            "observed_answer": observed_answer,
                            "matches_baseline": matches,
                            "image_file": str(corrupted_path),
                        })

                        print(
                            f"[{current}/{total}] "
                            f"{image_path.name} | "
                            f"{condition} | seed={seed} | "
                            f"match={matches}"
                        )

    finally:
        model.unload()

    fields = list(records[0].keys())

    with open(
        OUTPUT_CSV,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields,
        )

        writer.writeheader()
        writer.writerows(records)

    print("\n" + "=" * 60)
    print("EXPERIMENT 2.4 COMPLETE")
    print("=" * 60)
    print(f"Images: {len(images)}")
    print(f"Random seeds: {len(SEEDS)}")
    print(f"New inference records: {len(records)}")
    print(f"Results: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
