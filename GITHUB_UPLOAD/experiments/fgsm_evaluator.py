
"""
DECEPTICON-X | MODULE 02
FGSM Image Classification Robustness Evaluator

Standard non-targeted FGSM evaluation on ImageNet-pretrained
ResNet-18. Uses clean predictions as pseudo-labels because
the benchmark images have no verified ImageNet annotations.
"""

import csv
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from torchvision import models, transforms


ROOT = Path(__file__).resolve().parent.parent
IMAGE_DIR = ROOT / "examples" / "benchmark_images"
OUTPUT_DIR = ROOT / "experiments" / "fgsm_outputs"
CSV_PATH = ROOT / "experiments" / "module_02_fgsm_results.csv"

EPSILONS = (1 / 255, 2 / 255, 4 / 255, 8 / 255)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

TO_TENSOR = transforms.ToTensor()

MEAN = torch.tensor(
    [0.485, 0.456, 0.406],
    device=DEVICE
).view(1, 3, 1, 1)

STD = torch.tensor(
    [0.229, 0.224, 0.225],
    device=DEVICE
).view(1, 3, 1, 1)


def load_image(path):
    with Image.open(path) as image:
        image = image.convert("RGB")
        image = ImageOps.fit(image, (224, 224))
        return TO_TENSOR(image).unsqueeze(0)


def classify(model, pixels):
    normalized = (pixels - MEAN) / STD
    return model(normalized)


def main():

    if not IMAGE_DIR.is_dir():
        raise FileNotFoundError(IMAGE_DIR)

    image_paths = sorted(
        path for path in IMAGE_DIR.iterdir()
        if path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )

    if not image_paths:
        raise RuntimeError("No benchmark images found.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    weights = models.ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights).to(DEVICE)
    model.eval()

    categories = weights.meta["categories"]
    rows = []

    print("DECEPTICON-X | FGSM ROBUSTNESS EVALUATION")
    print("Device:", DEVICE)
    print("Images:", len(image_paths))
    print("Epsilon values:", EPSILONS)

    try:

        for image_path in image_paths:

            clean_pixels = load_image(image_path).to(DEVICE)

            # Obtain the clean prediction.
            with torch.no_grad():
                clean_logits = classify(model, clean_pixels)
                pseudo_label = clean_logits.argmax(dim=1)

                clean_probability = (
                    torch.softmax(clean_logits, dim=1)
                    .max(dim=1).values.item()
                )

            # Calculate the input gradient using the clean
            # prediction as a pseudo-label.
            input_pixels = (
                clean_pixels.detach().clone().requires_grad_(True)
            )

            logits = classify(model, input_pixels)

            loss = F.cross_entropy(logits, pseudo_label)

            gradient = torch.autograd.grad(
                loss,
                input_pixels
            )[0]

            if not torch.isfinite(gradient).all():
                raise RuntimeError(
                    f"Non-finite gradient: {image_path.name}"
                )

            clean_class = pseudo_label.item()
            clean_name = categories[clean_class]

            print("\nImage:", image_path.name)
            print("Clean prediction:", clean_name)
            print("Clean confidence:", round(clean_probability, 5))

            for epsilon in EPSILONS:

                # Standard non-targeted FGSM:
                # move pixels in the sign-gradient direction.
                with torch.no_grad():

                    perturbed = (
                        clean_pixels + epsilon * gradient.sign()
                    ).clamp(0.0, 1.0)

                    perturbed_logits = classify(model, perturbed)

                    probabilities = torch.softmax(
                        perturbed_logits,
                        dim=1
                    )

                    predicted_class = (
                        perturbed_logits.argmax(dim=1).item()
                    )

                    confidence = probabilities.max(dim=1).values.item()

                    actual_delta = (
                        perturbed - clean_pixels
                    ).abs().max().item()

                changed = predicted_class != clean_class

                output_name = (
                    f"{image_path.stem}_epsilon_{epsilon:.6f}.png"
                )

                output_path = OUTPUT_DIR / output_name

                transforms.ToPILImage()(
                    perturbed.squeeze(0).cpu()
                ).save(output_path)

                rows.append({
                    "image": image_path.name,
                    "epsilon": epsilon,
                    "clean_prediction": clean_name,
                    "perturbed_prediction": categories[predicted_class],
                    "clean_confidence": clean_probability,
                    "perturbed_confidence": confidence,
                    "prediction_changed": changed,
                    "max_pixel_difference": actual_delta,
                    "gradient_mean_absolute": (
                        gradient.abs().mean().item()
                    ),
                    "output_image": str(output_path.relative_to(ROOT)),
                })

                print(
                    f"  epsilon={epsilon:.6f} | "
                    f"prediction={categories[predicted_class]} | "
                    f"changed={changed} | "
                    f"max_delta={actual_delta:.6f}"
                )

        with CSV_PATH.open(
            "w",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=rows[0].keys()
            )

            writer.writeheader()
            writer.writerows(rows)

        changed_count = sum(
            row["prediction_changed"] for row in rows
        )

        print("\n" + "=" * 60)
        print("FGSM EVALUATION COMPLETE")
        print("=" * 60)
        print("Total evaluations:", len(rows))
        print("Changed predictions:", changed_count)
        print("Prediction-change rate:",
              f"{changed_count / len(rows) * 100:.2f}%")
        print("CSV:", CSV_PATH)
        print("Images:", OUTPUT_DIR)

    finally:
        del model

        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
