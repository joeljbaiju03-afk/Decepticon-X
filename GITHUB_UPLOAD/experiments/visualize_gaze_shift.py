
import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from PIL import Image
from transformers import AutoProcessor


# ============================================================
# DECEPTICON-X | MODULE 03 | PART 03
# ATTENTION GAZE SHIFT VISUALIZATION
# ============================================================

MODEL_ID = "Salesforce/blip-vqa-base"

BASE_DIR = Path("experiments/attention_outputs")

CLEAN_ATTENTION_FILE = BASE_DIR / "clean_attention.npz"
NOISY_ATTENTION_FILE = BASE_DIR / "noisy_attention.npz"

CLEAN_IMAGE_FILE = BASE_DIR / "clean_image.png"
NOISY_IMAGE_FILE = BASE_DIR / "gaussian_noise_8_255.png"

DIVERGENCE_FILE = Path(
    "experiments/module_03_attention_divergence.csv"
)

OUTPUT_FILE = Path(
    "experiments/module_03_gaze_shift.png"
)

GRID_SIZE = 24
EXPECTED_PATCHES = GRID_SIZE * GRID_SIZE


def validate_files():
    """Verify all required experiment files exist."""

    required_files = [
        CLEAN_ATTENTION_FILE,
        NOISY_ATTENTION_FILE,
        CLEAN_IMAGE_FILE,
        NOISY_IMAGE_FILE,
        DIVERGENCE_FILE,
    ]

    for path in required_files:
        if not path.exists():
            raise FileNotFoundError(
                f"Required file not found: {path}"
            )


def identify_highest_divergence_layer():
    """Find the layer with the highest JSD from Part 2."""

    with open(
        DIVERGENCE_FILE,
        "r",
        newline="",
        encoding="utf-8",
    ) as file:

        reader = csv.DictReader(file)
        records = list(reader)

    if not records:
        raise ValueError(
            "The divergence CSV contains no records."
        )

    highest_record = max(
        records,
        key=lambda record: float(record["mean_jsd"]),
    )

    layer_name = highest_record["layer"]
    divergence = float(highest_record["mean_jsd"])

    print(f"Selected layer: {layer_name}")
    print(f"Highest JSD: {divergence:.8f}")

    return layer_name, divergence


def load_attention_layer(file_path, layer_name):
    """Load one layer's attention tensor from an NPZ file."""

    with np.load(file_path) as data:

        if layer_name not in data.files:
            raise KeyError(
                f"{layer_name} not found in {file_path}.\n"
                f"Available keys: {data.files}"
            )

        attention = data[layer_name].astype(np.float64)

    if attention.ndim != 4:
        raise ValueError(
            f"Unexpected attention dimensions: {attention.shape}"
        )

    # Expected: batch, heads, query tokens, key tokens.
    if attention.shape[0] != 1:
        raise ValueError(
            "This visualization expects batch size 1."
        )

    if attention.shape[-2:] != (
        EXPECTED_PATCHES + 1,
        EXPECTED_PATCHES + 1,
    ):
        raise ValueError(
            f"Expected 577x577 attention matrix, "
            f"received {attention.shape[-2:]}"
        )

    if not np.isfinite(attention).all():
        raise ValueError(
            "Attention tensor contains non-finite values."
        )

    return attention


def extract_cls_to_patch_attention(attention):
    """
    Extract CLS-query attention to the 576 image patches.

    Tensor layout:
        [batch, heads, query_tokens, key_tokens]

    Query token 0 is CLS.
    Key token 0 is CLS.
    Keys 1:577 represent the 576 image patches.
    """

    # Remove batch dimension.
    attention = attention[0]

    # Select CLS query across all heads.
    cls_attention = attention[:, 0, :]

    # Remove CLS key, keeping only image patches.
    patch_attention = cls_attention[:, 1:]

    if patch_attention.shape[-1] != EXPECTED_PATCHES:
        raise ValueError(
            f"Expected 576 patch tokens, "
            f"got {patch_attention.shape[-1]}"
        )

    # Average across attention heads.
    patch_attention = np.mean(
        patch_attention,
        axis=0,
    )

    # Normalize after excluding the CLS key.
    total = patch_attention.sum()

    if total <= 0:
        raise ValueError(
            "Patch attention has a zero or invalid sum."
        )

    patch_attention = patch_attention / total

    # Reconstruct the 24x24 spatial grid.
    attention_map = patch_attention.reshape(
        GRID_SIZE,
        GRID_SIZE,
    )

    return attention_map


def load_model_input_images():
    """
    Reconstruct the exact spatial input representation
    produced by the BLIP image processor.
    """

    print("[Decepticon-X] Loading BLIP processor...")

    processor = AutoProcessor.from_pretrained(MODEL_ID)

    clean_image = Image.open(
        CLEAN_IMAGE_FILE
    ).convert("RGB")

    noisy_image = Image.open(
        NOISY_IMAGE_FILE
    ).convert("RGB")

    def preprocess_for_display(image):

        pixel_values = processor(
            images=image,
            return_tensors="pt",
        )["pixel_values"][0]

        image_array = pixel_values.cpu().numpy()

        # Reverse processor normalization.
        image_mean = np.array(
            processor.image_processor.image_mean
        ).reshape(3, 1, 1)

        image_std = np.array(
            processor.image_processor.image_std
        ).reshape(3, 1, 1)

        image_array = (
            image_array * image_std + image_mean
        )

        image_array = np.clip(
            image_array,
            0.0,
            1.0,
        )

        image_array = np.transpose(
            image_array,
            (1, 2, 0),
        )

        return image_array

    clean_display = preprocess_for_display(clean_image)
    noisy_display = preprocess_for_display(noisy_image)

    return clean_display, noisy_display


def normalize_for_overlay(attention_map):
    """Scale an attention map to [0, 1] for visualization."""

    minimum = attention_map.min()
    maximum = attention_map.max()

    if maximum - minimum < 1e-12:
        return np.zeros_like(attention_map)

    return (
        (attention_map - minimum)
        / (maximum - minimum)
    )


def create_visualization(
    clean_image,
    noisy_image,
    clean_attention,
    noisy_attention,
    layer_name,
    divergence,
):
    """Create the three-panel gaze-shift visualization."""

    # Resize attention grids to model-input image dimensions.
    height, width = clean_image.shape[:2]

    clean_heatmap = Image.fromarray(
        clean_attention.astype(np.float32),
        mode="F",
    ).resize(
        (width, height),
        resample=Image.Resampling.BICUBIC,
    )

    noisy_heatmap = Image.fromarray(
        noisy_attention.astype(np.float32),
        mode="F",
    ).resize(
        (width, height),
        resample=Image.Resampling.BICUBIC,
    )

    clean_heatmap = np.asarray(clean_heatmap)
    noisy_heatmap = np.asarray(noisy_heatmap)

    # Independent normalization for overlay visibility.
    clean_overlay = normalize_for_overlay(
        clean_heatmap
    )

    noisy_overlay = normalize_for_overlay(
        noisy_heatmap
    )

    # Signed difference in original attention probabilities.
    differential = noisy_heatmap - clean_heatmap

    max_difference = max(
        float(np.max(np.abs(differential))),
        1e-12,
    )

    # Symmetric scale around zero.
    difference_norm = TwoSlopeNorm(
        vmin=-max_difference,
        vcenter=0,
        vmax=max_difference,
    )

    # --------------------------------------------------------
    # Plot
    # --------------------------------------------------------

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(19, 7),
    )

    fig.suptitle(
        "DECEPTICON-X | SPATIAL ATTENTION REDISTRIBUTION\n"
        f"Selected layer: {layer_name} | "
        f"JSD: {divergence:.6f}",
        fontsize=15,
        fontweight="bold",
    )

    # Panel 1: Clean image and attention.
    axes[0].imshow(clean_image)

    clean_plot = axes[0].imshow(
        clean_overlay,
        cmap="jet",
        alpha=0.48,
        vmin=0,
        vmax=1,
    )

    axes[0].set_title(
        "1. CLEAN IMAGE\nCLS-to-patch attention",
        fontsize=12,
        fontweight="bold",
    )

    # Panel 2: Perturbed image and attention.
    axes[1].imshow(noisy_image)

    axes[1].imshow(
        noisy_overlay,
        cmap="jet",
        alpha=0.48,
        vmin=0,
        vmax=1,
    )

    axes[1].set_title(
        "2. PERTURBED IMAGE\nGaussian noise 8/255",
        fontsize=12,
        fontweight="bold",
    )

    # Panel 3: Signed differential attention.
    differential_plot = axes[2].imshow(
        differential,
        cmap="coolwarm",
        norm=difference_norm,
    )

    axes[2].set_title(
        "3. DIFFERENTIAL ATTENTION\nNoisy minus clean",
        fontsize=12,
        fontweight="bold",
    )

    # Individual colorbars.
    fig.colorbar(
        clean_plot,
        ax=axes[0],
        fraction=0.046,
        pad=0.04,
        label="Relative attention intensity",
    )

    fig.colorbar(
        differential_plot,
        ax=axes[2],
        fraction=0.046,
        pad=0.04,
        label="Attention probability difference",
    )

    for axis in axes:
        axis.set_xticks([])
        axis.set_yticks([])

    fig.text(
        0.5,
        0.025,
        "Positive differential values: increased noisy-image attention. "
        "Negative values: decreased noisy-image attention.",
        ha="center",
        fontsize=10,
    )

    plt.tight_layout(
        rect=[0, 0.06, 1, 0.90]
    )

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig.savefig(
        OUTPUT_FILE,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(
        f"\nVisualization saved to: "
        f"{OUTPUT_FILE.resolve()}"
    )


def main():

    print("\n" + "=" * 65)
    print("DECEPTICON-X | MODULE 03 | PART 03")
    print("SPATIAL ATTENTION GAZE SHIFT VISUALIZATION")
    print("=" * 65)

    print("\n[1/5] Validating experiment files...")

    validate_files()

    print("\n[2/5] Identifying highest-divergence layer...")

    layer_name, divergence = (
        identify_highest_divergence_layer()
    )

    print("\n[3/5] Loading attention matrices...")

    clean_raw = load_attention_layer(
        CLEAN_ATTENTION_FILE,
        layer_name,
    )

    noisy_raw = load_attention_layer(
        NOISY_ATTENTION_FILE,
        layer_name,
    )

    print(f"Clean tensor shape: {clean_raw.shape}")
    print(f"Noisy tensor shape: {noisy_raw.shape}")

    print("\n[4/5] Extracting spatial attention maps...")

    clean_attention = extract_cls_to_patch_attention(
        clean_raw
    )

    noisy_attention = extract_cls_to_patch_attention(
        noisy_raw
    )

    print(
        f"Clean spatial map: {clean_attention.shape}"
    )

    print(
        f"Noisy spatial map: {noisy_attention.shape}"
    )

    clean_display, noisy_display = (
        load_model_input_images()
    )

    print("\n[5/5] Generating visualization...")

    create_visualization(
        clean_display,
        noisy_display,
        clean_attention,
        noisy_attention,
        layer_name,
        divergence,
    )

    print("\n" + "=" * 65)
    print("MODULE 03 | PART 03 COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()
