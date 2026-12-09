
"""
DECEPTICON-X | MODULE 02
Controlled Adversarial Robustness Benchmark

Tests how bounded random pixel perturbations affect
BLIP-VQA responses to the same image and question.
"""

from pathlib import Path
import csv

import torch
import numpy as np
from PIL import Image

from models.vlm_loader import DecepticonVLM


PROJECT_ROOT = Path(__file__).resolve().parent.parent
IMAGE_PATH = PROJECT_ROOT / "examples" / "test_image.jpg"
OUTPUT_DIR = PROJECT_ROOT / "experiments" / "robustness_outputs"
RESULTS_FILE = PROJECT_ROOT / "experiments" / "module_02_results.csv"

QUESTION = "What is the man doing?"

# Pixel noise strengths, measured on a [0, 1] image scale.
NOISE_LEVELS = [0.0, 2 / 255, 4 / 255, 8 / 255]

RANDOM_SEED = 42


def add_controlled_noise(image, noise_level):
    """Add reproducible, bounded random Gaussian pixel noise."""

    image_array = np.asarray(image.convert("RGB")).copy()

    image_tensor = (
        torch.from_numpy(image_array)
        .permute(2, 0, 1)
        .float()
        / 255.0
    )

    # This is a fixed random corruption, not an optimized attack.
    generator = torch.Generator(device="cpu")
    generator.manual_seed(RANDOM_SEED)

    noise = torch.randn(
        image_tensor.shape,
        generator=generator,
    ) * noise_level

    corrupted = torch.clamp(
        image_tensor + noise,
        min=0.0,
        max=1.0,
    )

    corrupted_array = (
        corrupted.permute(1, 2, 0)
        .mul(255)
        .round()
        .byte()
        .numpy()
    )

    return Image.fromarray(corrupted_array)


def main():

    if not IMAGE_PATH.is_file():
        raise FileNotFoundError(
            f"Test image not found: {IMAGE_PATH}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    original_image = Image.open(IMAGE_PATH).convert("RGB")

    model = DecepticonVLM(max_new_tokens=64)

    results = []

    try:
        print("\nDECEPTICON-X | MODULE 02")
        print("CONTROLLED ROBUSTNESS EXPERIMENT")
        print("=" * 55)

        for noise_level in NOISE_LEVELS:

            if noise_level == 0:
                test_image = original_image.copy()
                label = "baseline"
            else:
                test_image = add_controlled_noise(
                    original_image,
                    noise_level,
                )
                label = f"noise_{noise_level:.5f}"

            image_output = OUTPUT_DIR / f"{label}.png"
            test_image.save(image_output)

            print(f"\nTesting: {label}")

            answer = model.infer(
                image=test_image,
                prompt=QUESTION,
            )

            print(f"Question: {QUESTION}")
            print(f"Answer: {answer}")

            results.append({
                "condition": label,
                "noise_level": noise_level,
                "question": QUESTION,
                "answer": answer,
                "image_file": str(image_output),
            })

    finally:
        model.unload()

    with open(
        RESULTS_FILE,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "condition",
                "noise_level",
                "question",
                "answer",
                "image_file",
            ],
        )

        writer.writeheader()
        writer.writerows(results)

    print("\n" + "=" * 55)
    print("EXPERIMENT COMPLETED")
    print(f"Results: {RESULTS_FILE}")
    print(f"Images: {OUTPUT_DIR}")
    print("=" * 55)


if __name__ == "__main__":
    main()
