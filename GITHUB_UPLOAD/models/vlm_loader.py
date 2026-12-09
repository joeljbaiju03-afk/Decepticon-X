
"""
Decepticon-X | Module 01
Vision-Language Question Answering Engine.
"""

from pathlib import Path
from typing import Union

import torch
from PIL import Image, UnidentifiedImageError
from transformers import (
    BlipForQuestionAnswering,
    BlipProcessor,
)


class DecepticonVLM:

    MODEL_ID = "Salesforce/blip-vqa-base"

    def __init__(self, max_new_tokens: int = 64):

        if max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive")

        self.max_new_tokens = max_new_tokens

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.dtype = (
            torch.float16
            if self.device.type == "cuda"
            else torch.float32
        )

        print(f"[Decepticon-X] Device: {self.device}")
        print(f"[Decepticon-X] Loading: {self.MODEL_ID}")

        self.processor = BlipProcessor.from_pretrained(
            self.MODEL_ID
        )

        self.model = BlipForQuestionAnswering.from_pretrained(
            self.MODEL_ID,
            torch_dtype=self.dtype,
            use_safetensors=True,
        )

        self.model.to(self.device)
        self.model.eval()

        print("[Decepticon-X] Model loaded successfully.")

    @staticmethod
    def load_image(
        image: Union[str, Path, Image.Image]
    ) -> Image.Image:

        if isinstance(image, Image.Image):
            return image.convert("RGB")

        image_path = Path(image)

        if not image_path.is_file():
            raise FileNotFoundError(
                f"Image not found: {image_path}"
            )

        try:
            with Image.open(image_path) as img:
                return img.convert("RGB")

        except (OSError, UnidentifiedImageError) as exc:
            raise ValueError(
                f"Invalid image file: {image_path}"
            ) from exc

    @torch.inference_mode()
    def infer(
        self,
        image: Union[str, Path, Image.Image],
        prompt: str = "What is in this image?",
        max_new_tokens: int | None = None,
    ) -> str:

        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Question cannot be empty.")

        token_limit = (
            max_new_tokens
            if max_new_tokens is not None
            else self.max_new_tokens
        )

        if token_limit <= 0:
            raise ValueError("max_new_tokens must be positive")

        image = self.load_image(image)

        inputs = self.processor(
            images=image,
            text=prompt.strip(),
            return_tensors="pt",
        )

        inputs = {
            key: value.to(self.device)
            for key, value in inputs.items()
        }

        outputs = self.model.generate(
            **inputs,
            max_new_tokens=token_limit,
            do_sample=False,
        )

        response = self.processor.decode(
            outputs[0],
            skip_special_tokens=True,
        )

        return response.strip()

    def unload(self):

        if self.model is not None:
            del self.model
            self.model = None

        if self.processor is not None:
            del self.processor
            self.processor = None

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        print("[Decepticon-X] Model unloaded.")
