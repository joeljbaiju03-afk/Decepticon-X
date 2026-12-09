
import statistics
import time
from datetime import datetime
from pathlib import Path

import torch

from experiments.attention_defense import (
    BASE_DIR,
    CLEAN_IMAGE_FILE,
    NOISY_IMAGE_FILE,
    QUESTION,
    DEFENSE_TEMPERATURE,
    load_images,
    load_model,
    run_inference,
    calculate_jsd,
)


# ============================================================
# DECEPTICON-X | FINAL COMPARATIVE BENCHMARK
# ============================================================

OUTPUT_FILE = Path("DECEPTICON_X_FINAL_REPORT.md")

TARGET_LAYER = 11
TARGET_LAYERS = [TARGET_LAYER]

REPEATS = 3

# Keep this identical to the defense tested in Module 04 Part 1.
TEMPERATURE = DEFENSE_TEMPERATURE


# ============================================================
# TIMING
# ============================================================

def synchronize_device(device):
    """Synchronize CUDA before measuring inference latency."""

    if device.type == "cuda":
        torch.cuda.synchronize(device)


def run_timed_inference(
    image,
    processor,
    model,
    device,
    temperature,
    target_layers,
):
    """Measure one complete inference execution."""

    synchronize_device(device)

    start_time = time.perf_counter()

    answer, attention = run_inference(
        image=image,
        processor=processor,
        model=model,
        device=device,
        temperature=temperature,
        target_layers=target_layers,
    )

    synchronize_device(device)

    elapsed_ms = (
        time.perf_counter() - start_time
    ) * 1000.0

    return answer, attention, elapsed_ms


# ============================================================
# REPEATED CONDITION EVALUATION
# ============================================================

def evaluate_condition(
    name,
    image,
    processor,
    model,
    device,
    temperature,
    target_layers,
):
    """Warm up and repeat inference for one benchmark condition."""

    print("\n" + "=" * 65)
    print(f"CONDITION: {name}")
    print("=" * 65)

    print("[Benchmark] Performing warm-up...")

    # Warm-up is excluded from reported latency.
    run_inference(
        image=image,
        processor=processor,
        model=model,
        device=device,
        temperature=temperature,
        target_layers=target_layers,
    )

    answers = []
    attention_results = []
    latencies = []

    for repetition in range(REPEATS):

        print(
            f"[Benchmark] Run "
            f"{repetition + 1}/{REPEATS}"
        )

        answer, attention, latency_ms = (
            run_timed_inference(
                image=image,
                processor=processor,
                model=model,
                device=device,
                temperature=temperature,
                target_layers=target_layers,
            )
        )

        answers.append(answer)
        attention_results.append(attention)
        latencies.append(latency_ms)

        print(f"Answer: {answer}")
        print(f"Latency: {latency_ms:.2f} ms")

    median_latency = statistics.median(latencies)

    # Use the final repetition's attention matrices.
    final_attention = attention_results[-1]

    # Determine whether answers were consistent across repetitions.
    repeatability = len(set(answers)) == 1

    print(f"\nMedian latency: {median_latency:.2f} ms")
    print(f"Repeatability: {repeatability}")

    return {
        "name": name,
        "answer": answers[-1],
        "answers": answers,
        "attention": final_attention,
        "latencies": latencies,
        "median_latency_ms": median_latency,
        "repeatability": repeatability,
        "temperature": temperature,
        "target_layers": target_layers,
    }


# ============================================================
# LAYER 11 JSD
# ============================================================

def get_layer_11_attention(result):
    """Extract Layer 11 attention from a benchmark result."""

    if TARGET_LAYER not in result["attention"]:
        raise RuntimeError(
            "Layer 11 attention was not captured."
        )

    return result["attention"][TARGET_LAYER]


def calculate_layer_11_jsd(clean_reference, result):
    """Compare Layer 11 attention against the clean baseline."""

    clean_layer = get_layer_11_attention(
        clean_reference
    )

    condition_layer = get_layer_11_attention(
        result
    )

    return calculate_jsd(
        clean_layer,
        condition_layer,
    )


# ============================================================
# REPORT GENERATION
# ============================================================

def markdown_escape(value):
    """Escape vertical bars for Markdown table cells."""

    return str(value).replace("|", "\\|").replace("\n", " ")


def format_answer(value):
    return markdown_escape(value)


def generate_report(
    results,
    clean_reference,
    device,
):
    """Generate the final Markdown research report."""

    clean_answer = clean_reference["answer"]

    for result in results:

        result["layer_11_jsd"] = (
            calculate_layer_11_jsd(
                clean_reference,
                result,
            )
        )

        result["semantic_match"] = (
            result["answer"] == clean_answer
        )

        result["latency_change_percent"] = (
            (
                result["median_latency_ms"]
                - clean_reference["median_latency_ms"]
            )
            / max(
                clean_reference["median_latency_ms"],
                1e-12,
            )
        ) * 100.0

    # Identify the primary noisy defended condition.
    defended = next(
        result
        for result in results
        if result["name"] == "Perturbed + Layer 11 Defense"
    )

    noisy_baseline = next(
        result
        for result in results
        if result["name"] == "Perturbed - No Defense"
    )

    clean_defended = next(
        result
        for result in results
        if result["name"] == "Clean + Layer 11 Defense (Control)"
    )

    baseline_jsd = noisy_baseline["layer_11_jsd"]
    defended_jsd = defended["layer_11_jsd"]

    if baseline_jsd > 1e-12:
        jsd_reduction = (
            (baseline_jsd - defended_jsd)
            / baseline_jsd
        ) * 100.0
    else:
        jsd_reduction = 0.0

    clean_answer_preserved = (
        clean_defended["semantic_match"]
    )

    noisy_answer_preserved = (
        defended["semantic_match"]
    )

    # --------------------------------------------------------
    # Markdown report
    # --------------------------------------------------------

    lines = []

    lines.append("# DECEPTICON-X: Final Benchmark Report")
    lines.append("")

    lines.append(
        f"**Generated:** {datetime.now().astimezone().isoformat()}"
    )
    lines.append("")

    lines.append("## 1. Experiment overview")
    lines.append("")

    lines.append(
        "This benchmark evaluates the BLIP VQA model under "
        "clean and Gaussian-perturbed image conditions, "
        "with and without Layer 11 attention temperature scaling."
    )
    lines.append("")

    lines.append(f"- Model: `Salesforce/blip-vqa-base`")
    lines.append(f"- Device: `{device}`")
    lines.append(f"- Question: `{QUESTION}`")
    lines.append(f"- Defense temperature: `{TEMPERATURE}`")
    lines.append(f"- Target layer: `Layer {TARGET_LAYER}`")
    lines.append(f"- Measured repetitions per condition: `{REPEATS}`")
    lines.append("- Perturbation: Gaussian noise 8/255")
    lines.append(
        "- Latency: median inference time; model loading "
        "and warm-up excluded."
    )
    lines.append("")

    lines.append("## 2. Comparative performance matrix")
    lines.append("")

    lines.append(
        "| Condition | Final VQA answer | Layer 11 JSD | Median latency (ms) | Semantic match |"
    )
    lines.append(
        "|---|---|---:|---:|---|"
    )

    for result in results:

        match_text = (
            "Yes"
            if result["semantic_match"]
            else "No"
        )

        lines.append(
            f"| {markdown_escape(result['name'])} "
            f"| {format_answer(result['answer'])} "
            f"| {result['layer_11_jsd']:.8f} "
            f"| {result['median_latency_ms']:.2f} "
            f"| {match_text} |"
        )

    lines.append("")

    lines.append(
        "Semantic match means exact answer-string equality "
        "with the clean baseline answer. It is not a measure "
        "of factual accuracy."
    )
    lines.append("")

    lines.append("## 3. Attention divergence analysis")
    lines.append("")

    lines.append(
        f"- No-defense noisy JSD: `{baseline_jsd:.8f}`"
    )
    lines.append(
        f"- Layer 11 defense noisy JSD: `{defended_jsd:.8f}`"
    )
    lines.append(
        f"- JSD reduction relative to noisy baseline: "
        f"`{jsd_reduction:.2f}%`"
    )
    lines.append("")

    if defended_jsd < baseline_jsd:
        lines.append(
            "The Layer 11 intervention reduced measured "
            "clean-versus-noisy attention divergence in this "
            "benchmark."
        )
    elif defended_jsd > baseline_jsd:
        lines.append(
            "The Layer 11 intervention increased measured "
            "clean-versus-noisy attention divergence in this "
            "benchmark."
        )
    else:
        lines.append(
            "The Layer 11 intervention produced no measurable "
            "change in the reported divergence."
        )

    lines.append("")

    lines.append("## 4. Clean-image preservation")
    lines.append("")

    lines.append(
        f"- Clean baseline answer: `{clean_answer}`"
    )
    lines.append(
        f"- Clean image with defense: "
        f"`{clean_defended['answer']}`"
    )
    lines.append(
        f"- Clean answer preserved: "
        f"`{clean_answer_preserved}`"
    )
    lines.append(
        f"- Clean-defense Layer 11 JSD: "
        f"`{clean_defended['layer_11_jsd']:.8f}`"
    )
    lines.append(
        f"- Clean-defense latency change relative to baseline: "
        f"`{clean_defended['latency_change_percent']:+.2f}%`"
    )
    lines.append("")

    lines.append(
        "The clean-image control evaluates whether temperature "
        "scaling changes the clean-image answer and attention "
        "distribution. Exact answer preservation does not "
        "establish unchanged factual accuracy."
    )
    lines.append("")

    lines.append("## 5. Semantic stability")
    lines.append("")

    lines.append(
        f"- No-defense noisy answer matches clean baseline: "
        f"`{noisy_baseline['semantic_match']}`"
    )
    lines.append(
        f"- Defended noisy answer matches clean baseline: "
        f"`{noisy_answer_preserved}`"
    )
    lines.append("")

    lines.append("## 6. Processing latency")
    lines.append("")

    lines.append(
        "| Condition | Individual runs (ms) | Median (ms) | Change vs clean baseline |"
    )
    lines.append(
        "|---|---|---:|---:|"
    )

    for result in results:

        run_values = ", ".join(
            f"{value:.2f}"
            for value in result["latencies"]
        )

        lines.append(
            f"| {markdown_escape(result['name'])} "
            f"| {run_values} "
            f"| {result['median_latency_ms']:.2f} "
            f"| {result['latency_change_percent']:+.2f}% |"
        )

    lines.append("")

    lines.append("## 7. Repeated-run consistency")
    lines.append("")

    for result in results:

        lines.append(
            f"- {result['name']}: "
            f"`{result['repeatability']}`"
        )

    lines.append("")

    lines.append("## 8. Overall assessment")
    lines.append("")

    if noisy_answer_preserved and clean_answer_preserved:
        lines.append(
            "**Observed semantic stability:** The defended "
            "noisy-image answer matches the clean baseline, "
            "and the clean-image defense control preserves "
            "the baseline answer."
        )
    elif noisy_answer_preserved:
        lines.append(
            "**Mixed result:** The defended noisy-image answer "
            "matches the clean baseline, but the clean-image "
            "defense control changes the answer."
        )
    elif clean_answer_preserved:
        lines.append(
            "**Mixed result:** The defense preserves the "
            "clean-image answer, but does not preserve the "
            "baseline answer under perturbation."
        )
    else:
        lines.append(
            "**Semantic stability not demonstrated:** The "
            "defended noisy-image answer and clean-image "
            "defense-control answer differ from the clean "
            "baseline."
        )

    lines.append("")

    lines.append(
        "A reduction in attention divergence is not sufficient "
        "to establish a successful defense. The results must "
        "also be considered alongside answer consistency, "
        "clean-image behaviour and latency."
    )
    lines.append("")

    lines.append("## 9. Limitations")
    lines.append("")

    lines.append(
        "- This benchmark uses one clean image and its "
        "corresponding Gaussian-perturbed image."
    )
    lines.append(
        "- It uses one VQA question."
    )
    lines.append(
        "- Exact answer-string equality is only a basic "
        "semantic-stability proxy."
    )
    lines.append(
        "- No human factual-accuracy assessment is included."
    )
    lines.append(
        "- Three repetitions provide a preliminary latency "
        "estimate, not a comprehensive performance study."
    )
    lines.append(
        "- The results do not establish generalization to "
        "other images, perturbations or VLM architectures."
    )
    lines.append(
        "- Layer 11 temperature scaling is an experimental "
        "intervention, not a trained defense."
    )
    lines.append("")

    lines.append("## 10. Conclusion")
    lines.append("")

    lines.append(
        "This benchmark evaluates whether runtime Layer 11 "
        "attention temperature scaling reduces perturbation-"
        "associated attention divergence while preserving "
        "the clean baseline answer and maintaining reasonable "
        "inference latency."
    )
    lines.append("")

    lines.append(
        "The findings should be treated as preliminary "
        "single-image experimental evidence rather than "
        "independent validation of a general-purpose VLM defense."
    )

    report_text = "\n".join(lines) + "\n"

    OUTPUT_FILE.write_text(
        report_text,
        encoding="utf-8",
    )

    return {
        "jsd_reduction": jsd_reduction,
        "noisy_answer_preserved": noisy_answer_preserved,
        "clean_answer_preserved": clean_answer_preserved,
        "report_path": OUTPUT_FILE.resolve(),
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n" + "=" * 70)
    print("DECEPTICON-X | FINAL COMPARATIVE BENCHMARK")
    print("=" * 70)

    print("\n[1/5] Loading images...")

    clean_image, noisy_image = load_images()

    print("\n[2/5] Loading BLIP model...")

    processor, model, device = load_model()

    # --------------------------------------------------------
    # Condition 1: Clean image, no defense.
    # --------------------------------------------------------

    clean_baseline = evaluate_condition(
        name="Clean Image - Baseline",
        image=clean_image,
        processor=processor,
        model=model,
        device=device,
        temperature=1.0,
        target_layers=[],
    )

    # --------------------------------------------------------
    # Condition 2: Perturbed image, no defense.
    # --------------------------------------------------------

    noisy_baseline = evaluate_condition(
        name="Perturbed - No Defense",
        image=noisy_image,
        processor=processor,
        model=model,
        device=device,
        temperature=1.0,
        target_layers=[],
    )

    # --------------------------------------------------------
    # Condition 3: Perturbed image, Layer 11 defense.
    # --------------------------------------------------------

    noisy_defended = evaluate_condition(
        name="Perturbed + Layer 11 Defense",
        image=noisy_image,
        processor=processor,
        model=model,
        device=device,
        temperature=TEMPERATURE,
        target_layers=TARGET_LAYERS,
    )

    # --------------------------------------------------------
    # Supplementary clean-image preservation control.
    # --------------------------------------------------------

    clean_defended = evaluate_condition(
        name="Clean + Layer 11 Defense (Control)",
        image=clean_image,
        processor=processor,
        model=model,
        device=device,
        temperature=TEMPERATURE,
        target_layers=TARGET_LAYERS,
    )

    print("\n[3/5] Calculating Layer 11 divergence...")

    results = [
        clean_baseline,
        noisy_baseline,
        noisy_defended,
        clean_defended,
    ]

    print("\n[4/5] Generating final report...")

    assessment = generate_report(
        results=results,
        clean_reference=clean_baseline,
        device=device,
    )

    print("\n[5/5] Final benchmark summary")

    print("\n" + "=" * 70)
    print("FINAL PERFORMANCE MATRIX")
    print("=" * 70)

    print(
        f"{'CONDITION':43s} "
        f"{'LAYER 11 JSD':>14s} "
        f"{'LATENCY':>12s}"
    )

    for result in results:

        print(
            f"{result['name']:43s} "
            f"{result['layer_11_jsd']:14.8f} "
            f"{result['median_latency_ms']:10.2f} ms"
        )

    print("\n" + "=" * 70)
    print("FINAL ASSESSMENT")
    print("=" * 70)

    print(
        f"JSD reduction: "
        f"{assessment['jsd_reduction']:.2f}%"
    )

    print(
        f"Noisy answer preserved: "
        f"{assessment['noisy_answer_preserved']}"
    )

    print(
        f"Clean answer preserved: "
        f"{assessment['clean_answer_preserved']}"
    )

    print(
        f"\nReport saved to: "
        f"{assessment['report_path']}"
    )

    print("\nDECEPTICON-X FINAL BENCHMARK COMPLETED.")


if __name__ == "__main__":
    main()
