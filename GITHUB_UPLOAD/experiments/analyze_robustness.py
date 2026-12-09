
"""
DECEPTICON-X | MODULE 02
Robustness Results Analyzer

Analyzes benchmark outputs without rerunning inference.
"""

import csv
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = ROOT / "experiments" / "module_02_full_results.csv"
OUTPUT_FILE = ROOT / "experiments" / "module_02_research_report.txt"


def main():

    if not INPUT_FILE.is_file():
        raise FileNotFoundError(INPUT_FILE)

    with open(INPUT_FILE, newline="", encoding="utf-8") as file:
        results = list(csv.DictReader(file))

    if not results:
        raise ValueError("Results CSV is empty.")

    # Group measurements by corruption condition and image.
    conditions = defaultdict(list)
    image_results = defaultdict(list)
    changes = []

    for row in results:

        condition = row["condition"]
        image = row["image"]

        conditions[condition].append(row)
        image_results[(image, condition)].append(row)

        if (
            condition != "baseline"
            and row["matches_baseline"].lower() == "false"
        ):
            changes.append(row)

    lines = []

    def write(message=""):
        print(message)
        lines.append(message)

    write("=" * 70)
    write("DECEPTICON-X | MODULE 02 RESEARCH REPORT")
    write("CONTROLLED VLM ROBUSTNESS ANALYSIS")
    write("=" * 70)

    write(f"Total inference records: {len(results)}")
    write(f"Unique images: {len(set(r['image'] for r in results))}")
    write()

    write("SECTION 1: CONDITION-LEVEL RESULTS")
    write("-" * 70)

    for condition, rows in conditions.items():

        total = len(rows)

        matches = sum(
            row["matches_baseline"].lower() == "true"
            for row in rows
        )

        changed = total - matches
        percentage = matches / total * 100 if total else 0

        write(
            f"{condition:<28} "
            f"{percentage:6.2f}% consistency "
            f"({matches}/{total}), changes: {changed}"
        )

    write()
    write("SECTION 2: PER-IMAGE RESULTS")
    write("-" * 70)

    for (image, condition), rows in sorted(image_results.items()):

        total = len(rows)

        matches = sum(
            row["matches_baseline"].lower() == "true"
            for row in rows
        )

        percentage = matches / total * 100 if total else 0

        write(
            f"{image} | {condition}: "
            f"{percentage:.2f}% ({matches}/{total})"
        )

    write()
    write("SECTION 3: CHANGED ANSWERS")
    write("-" * 70)

    if not changes:
        write("No changed answers recorded.")

    for index, row in enumerate(changes, start=1):

        write(f"\nChange {index}")
        write(f"Image: {row['image']}")
        write(f"Condition: {row['condition']}")
        write(f"Question: {row['question']}")
        write(f"Baseline answer: {row['baseline_answer']}")
        write(f"Observed answer: {row['observed_answer']}")

    write()
    write("SECTION 4: INTERPRETATION")
    write("-" * 70)

    write(
        "Answer consistency measures exact normalized answer "
        "matching against the clean-image baseline."
    )

    write(
        "It does not establish factual correctness, semantic "
        "equivalence, or general adversarial robustness."
    )

    write(
        "Changed answers require inspection against the original "
        "image before being classified as errors."
    )

    write()
    write("END OF REPORT")
    write("=" * 70)

    OUTPUT_FILE.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    print(f"\nReport saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
