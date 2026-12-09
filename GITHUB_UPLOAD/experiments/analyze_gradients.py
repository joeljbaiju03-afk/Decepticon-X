
"""
DECEPTICON-X | MODULE 02
Experiment 2.7: Gradient Diagnostics Analysis
"""

import csv
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = ROOT / "experiments" / "module_02_gradient_diagnostics.csv"
OUTPUT_FILE = ROOT / "experiments" / "module_02_gradient_report.txt"


def main():

    with open(INPUT_FILE, newline="", encoding="utf-8") as file:
        records = list(csv.DictReader(file))

    if not records:
        raise ValueError("No gradient records found.")

    grouped = defaultdict(list)

    for row in records:
        grouped[row["image"]].append(row)

    lines = []

    def write(message=""):
        print(message)
        lines.append(message)

    write("=" * 70)
    write("DECEPTICON-X | EXPERIMENT 2.7")
    write("GRADIENT DIAGNOSTICS ANALYSIS")
    write("=" * 70)

    write(f"Total records: {len(records)}")
    write(f"Unique images: {len(grouped)}")

    reference = None

    write()
    write("SECTION 1: IMAGE-LEVEL GRADIENT STATISTICS")
    write("-" * 70)

    for image, rows in grouped.items():

        values = {
            "mean": float(rows[0]["gradient_mean_absolute"]),
            "std": float(rows[0]["gradient_std"]),
            "max": float(rows[0]["gradient_max_absolute"]),
            "score": float(rows[0]["diagnostic_score"]),
        }

        write(f"\nImage: {image}")
        write(f"Mean absolute gradient: {values['mean']:.10e}")
        write(f"Gradient standard deviation: {values['std']:.10e}")
        write(f"Maximum absolute gradient: {values['max']:.10e}")
        write(f"Diagnostic score: {values['score']:.8f}")

        consistent = all(
            float(row["gradient_mean_absolute"]) == values["mean"]
            and float(row["gradient_std"]) == values["std"]
            and float(row["gradient_max_absolute"]) == values["max"]
            for row in rows
        )

        write(f"Question-independent measurements: {consistent}")

        if reference is None:
            reference = values["mean"]

        write(
            f"Mean-gradient ratio to first image: "
            f"{values['mean'] / reference:.4f}x"
        )

    write()
    write("SECTION 2: COMPUTATIONAL VALIDATION")
    write("-" * 70)

    finite_count = sum(
        row["gradient_finite"].lower() == "true"
        for row in records
    )

    available_count = sum(
        row["gradient_available"].lower() == "true"
        for row in records
    )

    write(f"Finite gradient records: {finite_count}/{len(records)}")
    write(f"Available gradient records: {available_count}/{len(records)}")

    write()
    write("SECTION 3: SCIENTIFIC LIMITATIONS")
    write("-" * 70)

    write(
        "The diagnostic score is the mean squared vision-encoder activation."
    )

    write(
        "The question text is not used in the vision encoder calculation. "
        "Identical measurements across questions are therefore expected."
    )

    write(
        "Gradient magnitude alone does not establish model vulnerability, "
        "prediction instability, or factual error."
    )

    write(
        "Only three images were tested. Larger and more diverse datasets "
        "are required for general conclusions."
    )

    write()
    write("END OF REPORT")
    write("=" * 70)

    OUTPUT_FILE.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    print(f"\nReport saved: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
