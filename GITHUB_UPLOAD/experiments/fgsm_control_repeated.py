
"""
DECEPTICON-X | MODULE 02
Repeated Random-Noise Control
"""

import csv
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torchvision import models, transforms


ROOT = Path(__file__).resolve().parent.parent
IMAGE_DIR = ROOT / "examples" / "benchmark_images"
CSV_PATH = ROOT / "experiments" / "module_02_control_repeated.csv"

EPSILONS = (1/255, 2/255, 4/255, 8/255)
SEEDS = list(range(101, 121))

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MEAN = torch.tensor(
    [0.485, 0.456, 0.406], device=DEVICE
).view(1, 3, 1, 1)

STD = torch.tensor(
    [0.229, 0.224, 0.225], device=DEVICE
).view(1, 3, 1, 1)


def load_image(path):
    with Image.open(path) as image:
        image = ImageOps.fit(image.convert("RGB"), (224, 224))
        return transforms.ToTensor()(image).unsqueeze(0)


def classify(model, pixels):
    return model((pixels - MEAN) / STD)


def main():

    paths = sorted(
        p for p in IMAGE_DIR.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )

    weights = models.ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights).to(DEVICE)
    model.eval()

    rows = []

    try:
        for path in paths:

            clean = load_image(path).to(DEVICE)

            with torch.no_grad():
                clean_class = classify(model, clean).argmax(1).item()

            for seed in SEEDS:

                generator = torch.Generator(device=DEVICE)
                generator.manual_seed(seed)

                for epsilon in EPSILONS:

                    noise = torch.empty(
                        clean.shape,
                        device=DEVICE
                    ).uniform_(
                        -epsilon,
                        epsilon,
                        generator=generator
                    )

                    modified = (clean + noise).clamp(0, 1)

                    with torch.no_grad():
                        logits = classify(model, modified)
                        predicted = logits.argmax(1).item()

                    rows.append({
                        "image": path.name,
                        "seed": seed,
                        "epsilon": epsilon,
                        "prediction_changed": predicted != clean_class,
                    })

        with CSV_PATH.open(
            "w", newline="", encoding="utf-8"
        ) as file:

            writer = csv.DictWriter(
                file, fieldnames=rows[0].keys()
            )
            writer.writeheader()
            writer.writerows(rows)

        print("\nREPEATED CONTROL SUMMARY")
        print("Total evaluations:", len(rows))

        for epsilon in EPSILONS:
            subset = [
                r for r in rows if r["epsilon"] == epsilon
            ]

            changed = sum(r["prediction_changed"] for r in subset)

            print(
                f"{epsilon:.6f}: "
                f"{changed}/{len(subset)} changed "
                f"({changed / len(subset) * 100:.2f}%)"
            )

        print("Saved:", CSV_PATH)

    finally:
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
