
"""
DECEPTICON-X | MODULE 02
Differentiable Feature Consistency Loss Verification
"""

from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import ImageEnhance

from models.vlm_loader import DecepticonVLM


ROOT = Path(__file__).resolve().parent.parent
IMAGE_PATH = (
    ROOT
    / "examples"
    / "benchmark_images"
    / "WIN_20260911_13_19_42_Pro.jpg"
)


def get_features(model, pixel_values):

    output = model.model.vision_model(
        pixel_values=pixel_values,
        return_dict=True,
    )

    pooled = output.last_hidden_state[:, 0, :].float()

    return F.normalize(pooled, dim=-1)


def main():

    model = DecepticonVLM()

    try:

        image = model.load_image(IMAGE_PATH)

        # Create a mild brightness transformation.
        transformed_image = ImageEnhance.Brightness(image).enhance(0.95)

        clean_inputs = model.processor(
            images=image,
            return_tensors="pt",
        )

        transformed_inputs = model.processor(
            images=transformed_image,
            return_tensors="pt",
        )

        clean_pixels = clean_inputs["pixel_values"].to(model.device)
        transformed_pixels = (
            transformed_inputs["pixel_values"].to(model.device)
        )

        model.model.requires_grad_(True)

        clean_features = get_features(
            model,
            clean_pixels,
        ).detach()

        transformed_pixels = (
            transformed_pixels.detach().clone().requires_grad_(True)
        )

        transformed_features = get_features(
            model,
            transformed_pixels,
        )

        cosine_similarity = F.cosine_similarity(
            clean_features,
            transformed_features,
            dim=-1,
        )

        loss = 1.0 - cosine_similarity.mean()

        loss.backward()

        gradients = transformed_pixels.grad

        print("\n" + "=" * 60)
        print("CONSISTENCY LOSS VERIFICATION")
        print("=" * 60)

        print("Clean/modified cosine similarity:",
              cosine_similarity.item())

        print("Consistency loss:", loss.item())

        print("Gradient available:", gradients is not None)

        if gradients is not None:
            print("Gradient finite:",
                  bool(torch.isfinite(gradients).all()))

            print("Mean absolute gradient:",
                  gradients.abs().mean().item())

        print("Input gradient tracking:",
              transformed_pixels.requires_grad)

    finally:
        model.unload()


if __name__ == "__main__":
    main()
