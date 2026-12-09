
"""
DECEPTICON-X | MODULE 02
Experiment 2.3: Quantitative Visual-Difference Analysis

Metrics:
- PSNR: Pixel-level reconstruction difference.
- SSIM: Structural similarity.
- Answer consistency: Imported from the existing benchmark.

Uses the already-installed PyTorch and Pillow.
"""

import csv
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image


ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = ROOT / "experiments" / "module_02_full_results.csv"
OUTPUT_CSV = ROOT / "experiments" / "module_02_visual_metrics.csv"
OUTPUT_REPORT = ROOT / "experiments" / "module_02_visual_metrics_report.txt"

IMAGE_DIR = ROOT / "examples" / "benchmark_images"


def load_tensor(path):

    with Image.open(path) as image:
        image = image.convert("RGB")

    import numpy as np

    array = np.asarray(image, dtype=np.float32) / 255.0

    return torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)


def calculate_psnr(original, corrupted):

    mse = torch.mean((original - corrupted) ** 2).item()

    if mse == 0:
        return float("inf")

    return 10 * math.log10(1.0 / mse)


def gaussian_kernel(size=11, sigma=1.5):

    coordinates = torch.arange(size, dtype=torch.float32)
    coordinates -= (size - 1) / 2

    kernel = torch.exp(
        -(coordinates ** 2) / (2 * sigma ** 2)
    )

    kernel /= kernel.sum()

    kernel_2d = kernel[:, None] * kernel[None, :]

    return kernel_2d.expand(3, 1, size, size).contiguous()


def calculate_ssim(original, corrupted):

    kernel = gaussian_kernel().to(original.device)

    original = F.pad(original, (5, 5, 5, 5), mode="reflect")
    corrupted = F.pad(corrupted, (5, 5, 5, 5), mode="reflect")

    mu_x = F.conv2d(original, kernel, groups=3)
    mu_y = F.conv2d(corrupted, kernel, groups=3)

    mu_x_sq = mu_x ** 2
    mu_y_sq = mu_y ** 2
    mu_xy = mu_x * mu_y

    sigma_x_sq = F.conv2d(
        original ** 2, kernel, groups=3
    ) - mu_x_sq

    sigma_y_sq = F.conv2d(
        corrupted ** 2, kernel, groups=3
    ) - mu_y_sq

    sigma_xy = F.conv2d(
        original * corrupted, kernel, groups=3
    ) - mu_xy

    c1 = 0.01 ** 2
    c2 = 0.03 ** 2

    numerator = (
        (2 * mu_xy + c1)
        * (2 * sigma_xy + c2)
    )

    denominator = (
        (mu_x_sq + mu_y_sq + c1)
        * (sigma_x_sq + sigma_y_sq + c2)
    )

    return (numerator / denominator).mean().item()


def resolve_path(value):

    path = Path(value)

    if not path.is_absolute():
        path = ROOT / path

    return path


def main():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    with open(INPUT_FILE, newline="", encoding="utf-8") as file:
        records = list(csv.DictReader(file))

    if not records:
        raise ValueError("Input CSV is empty.")

    output_rows = []

    print("DECEPTICON-X | VISUAL METRICS")
    print("=" * 60)

    for index, row in enumerate(records, start=1):

        original_path = IMAGE_DIR / row["image"]
        corrupted_path = resolve_path(row["image_file"])

        if not original_path.exists():
            raise FileNotFoundError(original_path)

        if not corrupted_path.exists():
            raise FileNotFoundError(corrupted_path)

        original = load_tensor(original_path)
        corrupted = load_tensor(corrupted_path)

        if original.shape != corrupted.shape:
            raise ValueError(
                f"Image dimensions differ: {row['image']}"
            )

        psnr = calculate_psnr(original, corrupted)
        ssim = calculate_ssim(original, corrupted)

        output_rows.append({
            "image": row["image"],
            "condition": row["condition"],
            "question": row["question"],
            "psnr_db": psnr,
            "ssim": ssim,
            "matches_baseline": row["matches_baseline"],
            "baseline_answer": row["baseline_answer"],
            "observed_answer": row["observed_answer"],
        })

        print(
            f"[{index}/{len(records)}] "
            f"{row['condition']:<24} "
            f"PSNR={psnr:8.3f} dB | "
            f"SSIM={ssim:.5f}"
        )

    fields = list(output_rows[0].keys())

    with open(
        OUTPUT_CSV,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(output_rows)

    # Aggregate metrics by condition.
    conditions = {}

    for row in output_rows:
        conditions.setdefault(row["condition"], []).append(row)

    report = [
        "=" * 70,
        "DECEPTICON-X | EXPERIMENT 2.3",
        "QUANTITATIVE VISUAL-DIFFERENCE REPORT",
        "=" * 70,
        f"Total records: {len(output_rows)}",
        "",
        "CONDITION-LEVEL METRICS",
        "-" * 70,
    ]

    for condition, rows in conditions.items():

        finite_psnr = [
            row["psnr_db"]
            for row in rows
            if math.isfinite(row["psnr_db"])
        ]

        average_psnr = (
            sum(finite_psnr) / len(finite_psnr)
            if finite_psnr else float("inf")
        )

        average_ssim = sum(
            row["ssim"] for row in rows
        ) / len(rows)

        changed = sum(
            row["matches_baseline"].lower() == "false"
            for row in rows
        )

        report.append(
            f"{condition:<26} "
            f"PSNR={average_psnr:8.3f} dB | "
            f"SSIM={average_ssim:.5f} | "
            f"Changed answers={changed}/{len(rows)}"
        )

    report.extend([
        "",
        "INTERPRETATION",
        "-" * 70,
        "Higher PSNR indicates smaller pixel-level differences.",
        "SSIM closer to 1 indicates greater structural similarity.",
        "Neither metric establishes whether a VLM answer is correct.",
        "Results describe this dataset and these specific transformations.",
        "",
        "END OF REPORT",
        "=" * 70,
    ])

    OUTPUT_REPORT.write_text(
        "\n".join(report),
        encoding="utf-8",
    )

    print("\n" + "\n".join(report))
    print(f"\nCSV saved: {OUTPUT_CSV}")
    print(f"Report saved: {OUTPUT_REPORT}")


if __name__ == "__main__":
    main()
