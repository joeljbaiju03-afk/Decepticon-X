
import csv
from pathlib import Path
from datetime import datetime

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "experiments" / "MODULE_02_FINAL_REPORT.md"


def read_csv(filename):
    path = ROOT / "experiments" / filename
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


fgsm = read_csv("module_02_fgsm_results.csv")
control = read_csv("module_02_control_repeated.csv")
vlm = read_csv("module_02_full_results.csv")
metrics = read_csv("module_02_visual_metrics.csv")
repeatability = read_csv("module_02_repeatability.csv")
gradients = read_csv("module_02_gradient_diagnostics.csv")

epsilons = sorted({float(r["epsilon"]) for r in fgsm})

lines = [
    "# DECEPTICON-X | MODULE 02 FINAL RESEARCH REPORT",
    "",
    f"Generated: {datetime.now().isoformat(timespec='seconds')}",
    "",
    "## 1. Research scope",
    "",
    "Module 02 evaluates image robustness using controlled image "
    "corruptions, representation diagnostics, and a separate "
    "ImageNet-pretrained ResNet-18 FGSM benchmark.",
    "",
    "The original targeted hallucination and safety-bypass objectives "
    "were not implemented.",
    "",
    "## 2. Experimental environment",
    "",
    "- Operating system: Windows",
    "- Hardware: NVIDIA GeForce RTX 4050 Laptop GPU, 6 GB VRAM",
    "- PyTorch: 2.11.0+cu128",
    "- Transformers: 5.27.0",
    "- BLIP model: Salesforce/blip-vqa-base",
    "- FGSM benchmark: ResNet-18, ImageNet-1K pretrained weights",
    "",
    "## 3. BLIP corruption experiment",
    "",
    f"- Inference records: {len(vlm)}",
    "- Images: 3",
    "- Questions per image: 3",
    "",
    "The initial experiment found answer-string changes under Gaussian "
    "noise. Blur, brightness reduction and JPEG compression did not "
    "change answers in that initial sample.",
    "",
    "These comparisons measure exact answer-string consistency, "
    "not factual accuracy.",
    "",
    "## 4. Visual similarity",
    "",
    "| Condition | PSNR (dB) | SSIM |",
    "|---|---:|---:|",
]

metric_groups = {}

for row in metrics:
    condition = row["condition"]
    metric_groups.setdefault(condition, []).append(row)

for condition, group in metric_groups.items():
    psnr_values = [float(r["psnr_db"]) for r in group]
    ssim_values = [float(r["ssim"]) for r in group]

    finite_psnr = [v for v in psnr_values if v != float("inf")]

    psnr = (
        "inf" if not finite_psnr
        else f"{sum(finite_psnr) / len(finite_psnr):.3f}"
    )

    ssim = sum(ssim_values) / len(ssim_values)

    lines.append(f"| {condition} | {psnr} | {ssim:.5f} |")

lines += [
    "",
    "PSNR and SSIM describe image differences, not semantic "
    "correctness or model accuracy.",
    "",
    "## 5. Repeatability experiment",
    "",
    f"- Records: {len(repeatability)}",
    "- Images: 3",
    "- Random seeds: 5",
    "",
    "Repeated Gaussian noise produced image- and question-dependent "
    "answer changes. These remain string changes rather than verified "
    "factual errors.",
    "",
    "## 6. Vision encoder gradient diagnostics",
    "",
    f"- Diagnostic records: {len(gradients)}",
    "- Images: 3",
    "- Gradient propagation: verified in the recorded experiments",
    "",
    "The diagnostic differentiated a mean-squared vision activation "
    "statistic. It did not calculate gradients of generated answers.",
    "",
    "## 7. FGSM benchmark",
    "",
    "- Classifier: ImageNet-pretrained ResNet-18",
    "- Benchmark images: 3",
    "- Perturbation budgets: 1/255, 2/255, 4/255, 8/255",
    "- Method: non-targeted FGSM",
    "- Labels: clean predictions used as pseudo-labels",
    "",
    "| Budget | FGSM changed predictions | Random control changes |",
    "|---|---:|---:|",
]

for epsilon in epsilons:
    f = [
        r for r in fgsm
        if float(r["epsilon"]) == epsilon
    ]

    c = [
        r for r in control
        if float(r["epsilon"]) == epsilon
    ]

    f_changed = sum(
        r["prediction_changed"].lower() == "true"
        for r in f
    )

    c_changed = sum(
        r["prediction_changed"].lower() == "true"
        for r in c
    )

    lines.append(
        f"| {epsilon * 255:.0f}/255 | "
        f"{f_changed}/{len(f)} | {c_changed}/{len(c)} |"
    )

lines += [
    "",
    "The FGSM benchmark changed 11 of 12 predictions. The repeated "
    "random control changed 7 of 240 predictions.",
    "",
    "The trial counts are unequal. FGSM results used three images "
    "per budget, while random controls used 60 trials per budget. "
    "This prevents a balanced statistical comparison.",
    "",
    "## 8. Limitations",
    "",
    "1. Only three benchmark images were used.",
    "2. No verified ImageNet ground-truth labels were available.",
    "3. Clean predictions served as pseudo-labels.",
    "4. Prediction changes do not necessarily mean incorrect predictions.",
    "5. Exact answer matching does not establish semantic correctness.",
    "6. The FGSM benchmark used ResNet-18, not BLIP.",
    "7. The random-control and FGSM trial counts were unequal.",
    "8. The gradient diagnostic used an activation statistic, not "
    "a task-level generated-answer loss.",
    "9. Results cannot be generalized to other models or datasets.",
    "",
    "## 9. Conclusions",
    "",
    "The project successfully implemented a BLIP inference and "
    "defensive evaluation pipeline, image-corruption experiments, "
    "visual metrics, repeatability analysis, vision-encoder gradient "
    "diagnostics, and a separate FGSM classifier benchmark.",
    "",
    "The experiments provide preliminary evidence of sensitivity "
    "to certain input transformations. They do not establish "
    "general VLM vulnerability or factual failure rates.",
    "",
    "## 10. Completion status",
    "",
    "- BLIP defensive evaluation: implemented.",
    "- Gradient diagnostics: implemented.",
    "- FGSM benchmark: implemented on ResNet-18.",
    "- Random-noise controls: implemented.",
    "- Original targeted hallucination/safety-bypass objective: "
    "not implemented.",
    "",
    "The safe defensive scope of Module 02 is substantially complete. "
    "Further validation on a larger, labelled dataset is required "
    "before claiming general robustness findings.",
]

OUT.write_text("\n".join(lines), encoding="utf-8")

print("MODULE 02 REPORT GENERATED")
print("Location:", OUT)
print("FGSM records:", len(fgsm))
print("Random control records:", len(control))
print("BLIP records:", len(vlm))
print("Visual metric records:", len(metrics))
print("Repeatability records:", len(repeatability))
print("Gradient records:", len(gradients))
