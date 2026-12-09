
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

FGSM_FILE = ROOT / "experiments" / "module_02_fgsm_results.csv"
CONTROL_FILE = ROOT / "experiments" / "module_02_control_repeated.csv"

def read_csv(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))

fgsm = read_csv(FGSM_FILE)
control = read_csv(CONTROL_FILE)

epsilons = sorted({
    float(row["epsilon"]) for row in fgsm
})

print("\nDECEPTICON-X | FGSM VS RANDOM CONTROL")
print("=" * 65)

for epsilon in epsilons:

    f = [
        row for row in fgsm
        if float(row["epsilon"]) == epsilon
    ]

    c = [
        row for row in control
        if float(row["epsilon"]) == epsilon
    ]

    f_changed = sum(
        row["prediction_changed"].lower() == "true"
        for row in f
    )

    c_changed = sum(
        row["prediction_changed"].lower() == "true"
        for row in c
    )

    f_rate = 100 * f_changed / len(f)
    c_rate = 100 * c_changed / len(c)

    print(f"\nEpsilon: {epsilon:.6f}")
    print(f"FGSM: {f_changed}/{len(f)} ({f_rate:.2f}%)")
    print(f"Random: {c_changed}/{len(c)} ({c_rate:.2f}%)")
    print(f"Difference: {f_rate - c_rate:.2f} percentage points")

print("\nLimitations:")
print("- Only three images were used for FGSM.")
print("- Random controls used 20 seeds per image and budget.")
print("- Clean predictions are pseudo-labels, not verified ground truth.")
print("- Results do not establish general model vulnerability.")
