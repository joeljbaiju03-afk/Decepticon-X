
"""
DECEPTICON-X | MODULE 02
Experiment 2.6: Vision Encoder Gradient Diagnostics

Measures input-gradient propagation through the BLIP vision encoder.
Does not optimize perturbations or target generated answers.
"""

import csv
from pathlib import Path

import numpy as np
import torch

from models.vlm_loader import DecepticonVLM


ROOT = Path(__file__).resolve().parent.parent
IMAGE_DIR = ROOT / "examples" / "benchmark_images"

OUTPUT_CSV = ROOT / "experiments" / "module_02_gradient_diagnostics.csv"

QUESTIONS = [
    "What is the main subject of this image?",
    "What is happening in this image?",
    "What objects are visible in this image?",
]


def main():

    images = sorted(
        path for path in IMAGE_DIR.iterdir()
        if path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )

    if not images:
        raise FileNotFoundError("No benchmark images found.")

    model = DecepticonVLM(max_new_tokens=64)

    # Enable parameter gradients for diagnostic analysis.
    model.model.requires_grad_(True)

    records = []

    try:

        for image_path in images:

            image = model.load_image(image_path)

            for question in QUESTIONS:

                inputs = model.processor(
                    images=image,
                    text=question,
                    return_tensors="pt",
                )

                pixel_values = (
                    inputs["pixel_values"]
                    .to(model.device)
                    .detach()
                    .requires_grad_(True)
                )

                model.model.zero_grad(set_to_none=True)

                # Forward through the vision encoder.
                with torch.enable_grad():

                    vision_output = model.model.vision_model(
                        pixel_values=pixel_values,
                        return_dict=True,
                    )

                    features = vision_output.last_hidden_state

                    # Diagnostic scalar: mean squared encoder activation.
                    diagnostic_score = features.float().pow(2).mean()

                    diagnostic_score.backward()

                gradient = pixel_values.grad

                if gradient is None:
                    raise RuntimeError(
                        "Input gradients were not propagated."
                    )

                gradient_values = gradient.detach().float()

                record = {
                    "image": image_path.name,
                    "question": question,
                    "feature_shape": str(tuple(features.shape)),
                    "gradient_available": True,
                    "gradient_mean_absolute": gradient_values.abs().mean().item(),
                    "gradient_std": gradient_values.std().item(),
                    "gradient_max_absolute": gradient_values.abs().max().item(),
                    "gradient_finite": bool(torch.isfinite(gradient_values).all()),
                    "diagnostic_score": diagnostic_score.item(),
                }

                records.append(record)

                print(
                    f"{image_path.name} | "
                    f"{question} | "
                    f"gradient_mean_abs="
                    f"{record['gradient_mean_absolute']:.8e}"
                )

    finally:
        model.unload()

    with open(
        OUTPUT_CSV,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(records[0].keys()),
        )

        writer.writeheader()
        writer.writerows(records)

    print("\n" + "=" * 60)
    print("EXPERIMENT 2.6 COMPLETE")
    print("=" * 60)
    print(f"Images: {len(images)}")
    print(f"Gradient records: {len(records)}")
    print(f"Output: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
