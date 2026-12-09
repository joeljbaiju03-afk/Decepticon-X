
"""
DECEPTICON-X | MODULE 02
Feature Consistency Objective Verification

Checks whether BLIP produces usable vision representations
for clean and naturally transformed images.
"""

from pathlib import Path

import torch
import torch.nn.functional as F

from models.vlm_loader import DecepticonVLM


ROOT = Path(__file__).resolve().parent.parent
IMAGE_PATH = ROOT / "examples" / "benchmark_images" / "WIN_20260911_13_19_42_Pro.jpg"


def main():

    model = DecepticonVLM()

    try:

        image = model.load_image(IMAGE_PATH)

        inputs = model.processor(
            images=image,
            return_tensors="pt",
        )

        pixel_values = inputs["pixel_values"].to(model.device)

        with torch.inference_mode():

            output = model.model.vision_model(
                pixel_values=pixel_values,
                return_dict=True,
            )

            features = output.last_hidden_state.float()

            pooled = features[:, 0, :]

            normalized = F.normalize(pooled, dim=-1)

        print("\n" + "=" * 60)
        print("FEATURE CONSISTENCY OBJECTIVE VERIFICATION")
        print("=" * 60)

        print("Feature shape:", tuple(features.shape))
        print("Pooled shape:", tuple(pooled.shape))
        print("Normalized shape:", tuple(normalized.shape))
        print("Feature finite:", bool(torch.isfinite(features).all()))
        print("Feature norm:", pooled.norm(dim=-1).item())

    finally:
        model.unload()


if __name__ == "__main__":
    main()
