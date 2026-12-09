
"""
DECEPTICON-X | MODULE 02
Random Noise Control Experiment

Compares random bounded pixel noise against clean predictions.
Uses the same ResNet-18 model and benchmark images as FGSM.
"""

import csv
from pathlib import Path

import torch
from torchvision import models, transforms
from PIL import Image, ImageOps


ROOT = Path(__file__).resolve().parent.parent
IMAGE_DIR = ROOT / "examples" / "benchmark_images"
OUTPUT_DIR = ROOT / "experiments" / "control_outputs"
CSV_PATH = ROOT / "experiments" / "module_02_control_results.csv"

EPSILONS = (1 / 255, 2 / 255, 4 / 255, 8 / 255)
SEED = 42

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

TO_TENSOR = transforms.ToTensor()

MEAN = torch.tensor(
    [0.485, 0.456, 0.406], device=DEVICE
).view(1, 3, 1, 1)

STD = torch.tensor(
    [0.229, 0.224, 0.225], device=DEVICE
).view(1, 3, 1, 1)


def load_image(path):
    with Image.open(path) as image:
        image = image.convert("RGB")
        image = ImageOps.fit(image, (224, 224))
        return TO_TENSOR(image).unsqueeze(0)


def classify(model, pixels):
    return model((pixels - MEAN) / STD)


def main():

    torch.manual_seed(SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    image_paths = sorted(
        p for p in IMAGE_DIR.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    weights = models.ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights).to(DEVICE)
    model.eval()

    categories = weights.meta["categories"]
    rows = []

    print("DECEPTICON-X | RANDOM NOISE CONTROL")
    print("Device:", DEVICE)
    print("Seed:", SEED)

    try:

        for image_path in image_paths:

            clean = load_image(image_path).to(DEVICE)

            with torch.no_grad():
                clean_logits = classify(model, clean)
                clean_class = clean_logits.argmax(dim=1).item()

            print("\nImage:", image_path.name)
            print("Clean prediction:", categories[clean_class])

            for epsilon in EPSILONS:

                noise = torch.empty_like(clean).uniform_(
                    -epsilon, epsilon
                )

                with torch.no_grad():

                    modified = (clean + noise).clamp(0, 1)

                    logits = classify(model, modified)
                    probabilities = torch.softmax(logits, dim=1)

                    predicted_class = logits.argmax(dim=1).item()
                    confidence = probabilities.max(dim=1).values.item()

                    max_delta = (
                        modified - clean
                    ).abs().max().item()

                changed = predicted_class != clean_class

                output_path = OUTPUT_DIR / (
                    f"{image_path.stem}_epsilon_{epsilon:.6f}.png"
                )

                transforms.ToPILImage()(
                    modified.squeeze(0).cpu()
                ).save(output_path)

                rows.append({
                    "image": image_path.name,
                    "epsilon": epsilon,
                    "clean_prediction": categories[clean_class],
                    "perturbed_prediction": categories[predicted_class],
                    "perturbed_confidence": confidence,
                    "prediction_changed": changed,
                    "max_pixel_difference": max_delta,
                    "output_image": str(output_path.relative_to(ROOT)),
                })

                print(
                    f"  epsilon={epsilon:.6f} | "
                    f"prediction={categories[predicted_class]} | "
                    f"changed={changed} | "
                    f"max_delta={max_delta:.6f}"
                )

        with CSV_PATH.open(
            "w", newline="", encoding="utf-8"
        ) as file:

            writer = csv.DictWriter(
                file, fieldnames=rows[0].keys()
            )
            writer.writeheader()
            writer.writerows(rows)

        changed_count = sum(
            row["prediction_changed"] for row in rows
        )

        print("\n" + "=" * 60)
        print("CONTROL EXPERIMENT COMPLETE")
        print("=" * 60)
        print("Evaluations:", len(rows))
        print("Changed predictions:", changed_count)
        print(
            "Prediction-change rate:",
            f"{changed_count / len(rows) * 100:.2f}%"
        )
        print("CSV:", CSV_PATH)

    finally:
        del model

        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
