
"""
DECEPTICON-X | MODULE 02
Experiment 2.5: Repeatability Analysis
"""

import csv
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = ROOT / "experiments" / "module_02_repeatability.csv"
OUTPUT_FILE = ROOT / "experiments" / "module_02_repeatability_report.txt"


def main():

    with open(INPUT_FILE, newline="", encoding="utf-8") as file:
        records = list(csv.DictReader(file))

    if not records:
        raise ValueError("No repeatability records found.")

    groups = defaultdict(list)
    conditions = defaultdict(list)
    images = defaultdict(list)

    for row in records:

        key = (
            row["image"],
            row["condition"],
            row["question"],
        )

        groups[key].append(row)
        conditions[row["condition"]].append(row)
        images[row["image"]].append(row)

    lines = []

    def write(message=""):
        print(message)
        lines.append(message)

    write("=" * 70)
    write("DECEPTICON-X | EXPERIMENT 2.5")
    write("REPEATABILITY ANALYSIS REPORT")
    write("=" * 70)

    write(f"Total inference records: {len(records)}")
    write(f"Unique images: {len(images)}")
    write()

    write("SECTION 1: CONDITION-LEVEL RESULTS")
    write("-" * 70)

    for condition, rows in sorted(conditions.items()):

        changed = sum(
            row["matches_baseline"].lower() == "false"
            for row in rows
        )

        total = len(rows)

        write(
            f"{condition:<26} "
            f"Changes: {changed}/{total} "
            f"({changed / total * 100:.2f}%)"
        )

    write()
    write("SECTION 2: IMAGE-QUESTION REPEATABILITY")
    write("-" * 70)

    for key, rows in sorted(groups.items()):

        image, condition, question = key

        changed_seeds = [
            row["seed"]
            for row in rows
            if row["matches_baseline"].lower() == "false"
        ]

        total = len(rows)

        write(f"\nImage: {image}")
        write(f"Condition: {condition}")
        write(f"Question: {question}")
        write(
            f"Changed answers: "
            f"{len(changed_seeds)}/{total}"
        )

        if changed_seeds:
            write(f"Changed seeds: {changed_seeds}")
        else:
            write("Changed seeds: None")

    write()
    write("SECTION 3: INTERPRETATION")
    write("-" * 70)

    write(
        "Repeated answer changes across independent noise seeds "
        "indicate repeatable sensitivity for the tested image-question pair."
    )

    write(
        "Exact string differences do not establish factual errors "
        "or semantic differences."
    )

    write(
        "The experiment covers only three images and two noise levels. "
        "Results cannot establish general VLM robustness."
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
