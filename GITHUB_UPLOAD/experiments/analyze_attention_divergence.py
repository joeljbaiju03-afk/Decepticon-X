
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from transformers import AutoProcessor, BlipForQuestionAnswering


MODEL_ID = "Salesforce/blip-vqa-base"

BASE_DIR = Path("experiments/attention_outputs")
CLEAN_ATTENTION_FILE = BASE_DIR / "clean_attention.npz"
NOISY_ATTENTION_FILE = BASE_DIR / "noisy_attention.npz"

CLEAN_IMAGE_FILE = BASE_DIR / "clean_image.png"
NOISY_IMAGE_FILE = BASE_DIR / "gaussian_noise_8_255.png"

OUTPUT_FILE = Path("experiments/module_03_attention_divergence.csv")

DEFAULT_QUESTION = "What is happening in this image?"
EPSILON = 1e-12


def load_attention(path):
    """Load saved layer-wise attention matrices."""
    if not path.exists():
        raise FileNotFoundError(f"Attention file missing: {path}")

    with np.load(path) as data:
        return {
            key: data[key].astype(np.float64)
            for key in data.files
        }


def load_image(path):
    """Load an RGB image."""
    if not path.exists():
        raise FileNotFoundError(f"Image missing: {path}")

    return Image.open(path).convert("RGB")


def normalize_attention(attention):
    """Normalize attention rows into probability distributions."""
    attention = np.clip(attention, 0.0, None)

    row_sums = attention.sum(axis=-1, keepdims=True)

    if np.any(row_sums <= 0):
        raise ValueError("Encountered an attention row with zero sum.")

    return attention / row_sums


def calculate_jsd(clean, noisy):
    """
    Calculate mean Jensen-Shannon divergence.

    Uses base-2 logarithms.
    The theoretical range is [0, 1].
    """
    p = normalize_attention(clean)
    q = normalize_attention(noisy)

    midpoint = 0.5 * (p + q)

    kl_pm = np.sum(
        p * np.log2(np.maximum(p, EPSILON) /
                    np.maximum(midpoint, EPSILON)),
        axis=-1,
    )

    kl_qm = np.sum(
        q * np.log2(np.maximum(q, EPSILON) /
                    np.maximum(midpoint, EPSILON)),
        axis=-1,
    )

    jsd = 0.5 * (kl_pm + kl_qm)

    return float(np.mean(jsd))


def calculate_kl_divergence(clean, noisy):
    """
    Calculate directional KL divergences.

    Returns:
        KL(clean || noisy)
        KL(noisy || clean)
        Average of both directions
    """
    p = normalize_attention(clean)
    q = normalize_attention(noisy)

    kl_clean_noisy = np.sum(
        p * np.log2(
            np.maximum(p, EPSILON) /
            np.maximum(q, EPSILON)
        ),
        axis=-1,
    )

    kl_noisy_clean = np.sum(
        q * np.log2(
            np.maximum(q, EPSILON) /
            np.maximum(p, EPSILON)
        ),
        axis=-1,
    )

    forward = float(np.mean(kl_clean_noisy))
    reverse = float(np.mean(kl_noisy_clean))

    return {
        "kl_clean_to_noisy": forward,
        "kl_noisy_to_clean": reverse,
        "symmetric_kl": 0.5 * (forward + reverse),
    }


def calculate_cosine_similarity(clean, noisy):
    """Calculate mean cosine similarity across attention rows."""
    p = normalize_attention(clean).reshape(
        -1, clean.shape[-1]
    )

    q = normalize_attention(noisy).reshape(
        -1, noisy.shape[-1]
    )

    numerator = np.sum(p * q, axis=1)

    denominator = (
        np.linalg.norm(p, axis=1)
        * np.linalg.norm(q, axis=1)
    )

    similarities = numerator / np.maximum(
        denominator, EPSILON
    )

    return float(np.mean(similarities))


def calculate_mean_absolute_difference(clean, noisy):
    """Calculate mean absolute difference between attention weights."""
    p = normalize_attention(clean)
    q = normalize_attention(noisy)

    return float(np.mean(np.abs(p - q)))


def calculate_normalization_error(attention):
    """Measure maximum deviation of row sums from one."""
    row_sums = attention.sum(axis=-1)

    return float(np.max(np.abs(row_sums - 1.0)))


def load_model():
    """Load BLIP for answer comparison."""
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"[Decepticon-X] Device: {device}")
    print(f"[Decepticon-X] Loading: {MODEL_ID}")

    processor = AutoProcessor.from_pretrained(MODEL_ID)

    model = BlipForQuestionAnswering.from_pretrained(
        MODEL_ID,
        attn_implementation="eager",
    )

    model.to(device)
    model.eval()

    print("[Decepticon-X] Model loaded.")

    return processor, model, device


def generate_answer(image, question, processor, model, device):
    """Generate a VQA answer for one image."""
    inputs = processor(
        images=image,
        text=question,
        return_tensors="pt",
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=40,
        )

    answer = processor.decode(
        output_ids[0],
        skip_special_tokens=True,
    )

    return answer.strip()


def analyze_layers(clean_attention, noisy_attention):
    """Calculate attention divergence metrics for every layer."""
    if clean_attention.keys() != noisy_attention.keys():
        raise RuntimeError(
            "Clean and noisy layer keys do not match."
        )

    records = []

    for layer_name in sorted(clean_attention.keys()):
        clean = clean_attention[layer_name]
        noisy = noisy_attention[layer_name]

        if clean.shape != noisy.shape:
            raise RuntimeError(
                f"Shape mismatch in {layer_name}: "
                f"{clean.shape} versus {noisy.shape}"
            )

        if not np.isfinite(clean).all():
            raise ValueError(
                f"Non-finite values in clean {layer_name}"
            )

        if not np.isfinite(noisy).all():
            raise ValueError(
                f"Non-finite values in noisy {layer_name}"
            )

        if np.any(clean < 0) or np.any(noisy < 0):
            raise ValueError(
                f"Negative attention values in {layer_name}"
            )

        kl_metrics = calculate_kl_divergence(
            clean, noisy
        )

        record = {
            "layer": layer_name,

            # Jensen-Shannon divergence
            "mean_jsd": calculate_jsd(clean, noisy),

            # Kullback-Leibler divergence
            "kl_clean_to_noisy":
                kl_metrics["kl_clean_to_noisy"],

            "kl_noisy_to_clean":
                kl_metrics["kl_noisy_to_clean"],

            "symmetric_kl":
                kl_metrics["symmetric_kl"],

            # Additional comparison metrics
            "mean_absolute_difference":
                calculate_mean_absolute_difference(
                    clean, noisy
                ),

            "mean_cosine_similarity":
                calculate_cosine_similarity(
                    clean, noisy
                ),

            # Numerical validation
            "clean_normalization_error":
                calculate_normalization_error(clean),

            "noisy_normalization_error":
                calculate_normalization_error(noisy),

            "clean_row_sum_min":
                float(clean.sum(axis=-1).min()),

            "clean_row_sum_max":
                float(clean.sum(axis=-1).max()),

            "noisy_row_sum_min":
                float(noisy.sum(axis=-1).min()),

            "noisy_row_sum_max":
                float(noisy.sum(axis=-1).max()),

            "tensor_shape": str(clean.shape),
        }

        records.append(record)

    return records


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Compare clean and noisy BLIP attention "
            "using JSD and KL divergence."
        )
    )

    parser.add_argument(
        "--question",
        default=DEFAULT_QUESTION,
        help="Question used to compare BLIP answers.",
    )

    args = parser.parse_args()

    print("\n" + "=" * 60)
    print("DECEPTICON-X | MODULE 03 | PART 02")
    print("ATTENTION DIVERGENCE ANALYSIS")
    print("=" * 60)

    # 1. Load attention matrices.
    print("\n[1/4] Loading attention matrices...")

    clean_attention = load_attention(
        CLEAN_ATTENTION_FILE
    )

    noisy_attention = load_attention(
        NOISY_ATTENTION_FILE
    )

    print(f"Clean layers: {len(clean_attention)}")
    print(f"Noisy layers: {len(noisy_attention)}")

    # 2. Load original experiment images.
    print("\n[2/4] Loading experiment images...")

    clean_image = load_image(CLEAN_IMAGE_FILE)
    noisy_image = load_image(NOISY_IMAGE_FILE)

    # 3. Compare model answers.
    print("\n[3/4] Comparing BLIP answers...")

    processor, model, device = load_model()

    clean_answer = generate_answer(
        clean_image,
        args.question,
        processor,
        model,
        device,
    )

    noisy_answer = generate_answer(
        noisy_image,
        args.question,
        processor,
        model,
        device,
    )

    answer_changed = clean_answer != noisy_answer

    print(f"Question: {args.question}")
    print(f"Clean answer: {clean_answer}")
    print(f"Noisy answer: {noisy_answer}")
    print(f"Answer changed: {answer_changed}")

    # 4. Calculate layer-wise divergence.
    print("\n[4/4] Calculating JSD and KL divergence...")

    records = analyze_layers(
        clean_attention,
        noisy_attention,
    )

    for record in records:
        record["question"] = args.question
        record["clean_answer"] = clean_answer
        record["noisy_answer"] = noisy_answer
        record["answer_changed"] = answer_changed

    dataframe = pd.DataFrame(records)

    # Independent layer rankings.
    dataframe["jsd_rank"] = (
        dataframe["mean_jsd"]
        .rank(method="min", ascending=False)
        .astype(int)
    )

    dataframe["symmetric_kl_rank"] = (
        dataframe["symmetric_kl"]
        .rank(method="min", ascending=False)
        .astype(int)
    )

    # Sort by JSD ranking.
    dataframe = dataframe.sort_values(
        "jsd_rank"
    ).reset_index(drop=True)

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    dataframe.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    print("\n" + "=" * 75)
    print("ATTENTION DIVERGENCE RESULTS")
    print("=" * 75)

    display_columns = [
        "layer",
        "mean_jsd",
        "kl_clean_to_noisy",
        "kl_noisy_to_clean",
        "symmetric_kl",
        "mean_cosine_similarity",
        "jsd_rank",
        "symmetric_kl_rank",
    ]

    print(
        dataframe[display_columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.8f}",
        )
    )

    print("\n" + "=" * 60)
    print("EXPERIMENT SUMMARY")
    print("=" * 60)

    print(f"Layers analyzed: {len(dataframe)}")
    print(f"Question: {args.question}")
    print(f"Clean answer: {clean_answer}")
    print(f"Noisy answer: {noisy_answer}")
    print(f"Answer changed: {answer_changed}")

    print(
        "\nHighest JSD layer:",
        dataframe.iloc[0]["layer"],
    )

    highest_kl = dataframe.loc[
        dataframe["symmetric_kl"].idxmax()
    ]

    print(
        "Highest symmetric KL layer:",
        highest_kl["layer"],
    )

    print(
        f"\nCSV saved to: {OUTPUT_FILE.resolve()}"
    )

    print("\n[Decepticon-X] Part 2 analysis completed.")


if __name__ == "__main__":
    main()
