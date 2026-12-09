
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, BlipForQuestionAnswering


MODEL_ID = "Salesforce/blip-vqa-base"
NOISE_LEVEL = 8 / 255
RANDOM_SEED = 42


def load_model():
    """Load BLIP with attention outputs enabled."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"[Decepticon-X] Device: {device}")
    print(f"[Decepticon-X] Loading: {MODEL_ID}")

    processor = AutoProcessor.from_pretrained(MODEL_ID)

    # Eager attention is requested because some optimized attention
    # implementations do not return attention matrices.
    model = BlipForQuestionAnswering.from_pretrained(
        MODEL_ID,
        attn_implementation="eager",
    )

    model.to(device)
    model.eval()

    print("[Decepticon-X] Model loaded.")
    return processor, model, device


def load_image(image_path):
    """Load an image as RGB."""
    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    return Image.open(image_path).convert("RGB")


def create_gaussian_noise(image, seed=RANDOM_SEED):
    """
    Add Gaussian noise in RGB pixel space.

    Standard deviation: 8/255.
    Pixel values are clipped to [0, 1].
    """
    image_array = np.asarray(image, dtype=np.float32) / 255.0

    rng = np.random.default_rng(seed)
    noise = rng.normal(
        loc=0.0,
        scale=NOISE_LEVEL,
        size=image_array.shape,
    ).astype(np.float32)

    noisy_array = np.clip(image_array + noise, 0.0, 1.0)
    noisy_array = (noisy_array * 255.0).round().astype(np.uint8)

    return Image.fromarray(noisy_array)


def extract_attention(image, processor, model, device):
    """
    Run the BLIP vision encoder and extract attention matrices.

    Expected attention shape per layer:
        (batch, attention_heads, tokens, tokens)
    """
    inputs = processor(
        images=image,
        return_tensors="pt",
    )

    pixel_values = inputs["pixel_values"].to(device)

    with torch.inference_mode():
        vision_outputs = model.vision_model(
            pixel_values=pixel_values,
            output_attentions=True,
            return_dict=True,
        )

    attentions = vision_outputs.attentions

    if attentions is None:
        raise RuntimeError(
            "The vision encoder returned no attention matrices. "
            "Check the Transformers attention implementation."
        )

    attention_arrays = {}

    for layer_index, attention in enumerate(attentions):
        if attention is None:
            raise RuntimeError(
                f"Attention output missing for layer {layer_index}."
            )

        attention_arrays[f"layer_{layer_index:02d}"] = (
            attention.detach().float().cpu().numpy()
        )

    return attention_arrays


def save_attention(attentions, output_path):
    """Save all layer attention matrices in a compressed NPZ file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        output_path,
        **attentions,
    )

    print(f"[Decepticon-X] Saved: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Extract BLIP vision encoder attention matrices."
    )

    parser.add_argument(
        "--image",
        required=True,
        help="Path to the input image.",
    )

    parser.add_argument(
        "--output",
        default="experiments/attention_outputs",
        help="Output directory.",
    )

    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    processor, model, device = load_model()

    clean_image = load_image(args.image)
    noisy_image = create_gaussian_noise(clean_image)

    # Save the exact images used in the experiment.
    clean_image.save(output_dir / "clean_image.png")
    noisy_image.save(output_dir / "gaussian_noise_8_255.png")

    print("\n[Decepticon-X] Extracting clean attention...")
    clean_attention = extract_attention(
        clean_image, processor, model, device
    )

    print("[Decepticon-X] Extracting transformed attention...")
    noisy_attention = extract_attention(
        noisy_image, processor, model, device
    )

    clean_path = output_dir / "clean_attention.npz"
    noisy_path = output_dir / "noisy_attention.npz"

    save_attention(clean_attention, clean_path)
    save_attention(noisy_attention, noisy_path)

    # Validate matching tensor shapes.
    if clean_attention.keys() != noisy_attention.keys():
        raise RuntimeError("Clean and noisy layer sets do not match.")

    layer_shapes = {}

    for key in clean_attention:
        clean_shape = clean_attention[key].shape
        noisy_shape = noisy_attention[key].shape

        if clean_shape != noisy_shape:
            raise RuntimeError(
                f"Shape mismatch in {key}: "
                f"{clean_shape} vs {noisy_shape}"
            )

        layer_shapes[key] = list(clean_shape)

    metadata = {
        "model": MODEL_ID,
        "image": str(Path(args.image)),
        "noise_type": "Gaussian",
        "noise_standard_deviation": NOISE_LEVEL,
        "random_seed": RANDOM_SEED,
        "attention_layers": len(clean_attention),
        "layer_shapes": layer_shapes,
        "attention_source": "BLIP vision encoder",
        "comparison": "clean versus Gaussian noise 8/255",
    }

    metadata_path = output_dir / "attention_metadata.json"

    with open(metadata_path, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

    print("\n" + "=" * 55)
    print("DECEPTICON-X | MODULE 03 | PART 01")
    print("ATTENTION EXTRACTION COMPLETE")
    print("=" * 55)

    print(f"Layers captured: {len(clean_attention)}")

    for key, shape in layer_shapes.items():
        print(f"{key}: {shape}")

    print(f"\nOutput directory: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
