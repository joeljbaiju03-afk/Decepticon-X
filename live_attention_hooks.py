
"""
DECEPTICON-X v0.2.0
MODULE 2.3: LIVE ATTENTION HOOKS AND MONKEY-PATCH INTERVENTION

Features:
1. Passive capture of Layer-11 attention probabilities.
2. Temporary temperature intervention before softmax.
3. Original forward-method restoration after every inference.
4. Forward-hook removal after every inference.
5. CPU storage for captured attention tensors.
6. CUDA memory cleanup after each evaluation.
7. Three-condition live verification.
8. Integration with Module 2.2 tensor-level JSD calculator.

Verified BLIP target:
model.vision_model.encoder.layers[11].self_attn

Historical V1 files remain untouched.
"""

from pathlib import Path
from types import MethodType
from typing import Any, Dict, List, Optional
import gc

import numpy as np
import torch
import torch.nn.functional as F

from PIL import Image

from models.vlm_loader import DecepticonVLM
from experiments.tensor_jsd import calculate_tensor_jsd


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

IMAGE_DIRECTORY = (
    PROJECT_ROOT / "examples" / "benchmark_images"
)

SUPPORTED_FORMATS = {
    ".png",
    ".jpg",
    ".jpeg",
}

EXPECTED_ATTENTION_SHAPE = (
    1,
    12,
    577,
    577,
)

TARGET_LAYER_INDEX = 11

TEMPERATURE = 1.2

QUESTION = "What is in this image?"

MAX_NEW_TOKENS = 64

GAUSSIAN_NOISE_STD = 8.0

RANDOM_SEED = 42

CONDITIONS = [
    "Clean Baseline",
    "Perturbed (No Defense)",
    "Perturbed (With Layer-11 Defense)",
]


# ============================================================
# 2. LOGGING
# ============================================================

def print_header(title: str) -> None:

    print("\n" + "=" * 70)
    print(f"DECEPTICON-X v0.2.0 | {title}")
    print("=" * 70)


def print_status(message: str) -> None:

    print(f"[Decepticon-X] {message}")


# ============================================================
# 3. SAMPLE IMAGE DISCOVERY
# ============================================================

def find_sample_image() -> Path:

    if not IMAGE_DIRECTORY.is_dir():

        raise FileNotFoundError(
            f"Benchmark directory not found: {IMAGE_DIRECTORY}"
        )

    image_paths = sorted(
        path
        for path in IMAGE_DIRECTORY.iterdir()
        if (
            path.is_file()
            and path.suffix.lower() in SUPPORTED_FORMATS
        )
    )

    if not image_paths:

        raise FileNotFoundError(
            "No supported benchmark images were found."
        )

    for image_path in image_paths:

        try:

            with Image.open(image_path) as image:

                image.verify()

            print_status(
                f"Selected benchmark image: {image_path.name}"
            )

            return image_path

        except (OSError, ValueError):

            print_status(
                f"Skipping invalid image: {image_path.name}"
            )

    raise RuntimeError(
        "No valid benchmark images could be loaded."
    )


# ============================================================
# 4. IMAGE PERTURBATION
# ============================================================

def generate_perturbed_image(image: Image.Image) -> Image.Image:

    """
    Applies reproducible Gaussian pixel noise.

    Standard deviation:
        8 pixel values in uint8 image space.

    The same perturbed image is reused for both
    perturbed evaluation conditions.
    """

    image_array = np.asarray(
        image.convert("RGB"),
        dtype=np.float32,
    )

    rng = np.random.default_rng(
        RANDOM_SEED
    )

    noise = rng.normal(
        loc=0.0,
        scale=GAUSSIAN_NOISE_STD,
        size=image_array.shape,
    )

    perturbed_array = np.clip(
        image_array + noise,
        0,
        255,
    ).astype(np.uint8)

    perturbed_image = Image.fromarray(
        perturbed_array
    )

    del image_array
    del noise
    del perturbed_array

    gc.collect()

    return perturbed_image


# ============================================================
# 5. VERIFIED TARGET ATTENTION MODULE
# ============================================================

def get_target_attention_module(vlm):

    """
    Resolves the verified architecture:

    model.vision_model.encoder.layers[11].self_attn
    """

    model = vlm.model

    if not hasattr(model, "vision_model"):

        raise AttributeError(
            "BLIP model does not expose vision_model."
        )

    encoder = model.vision_model.encoder

    if not hasattr(encoder, "layers"):

        raise AttributeError(
            "BLIP vision encoder does not expose layers."
        )

    if len(encoder.layers) <= TARGET_LAYER_INDEX:

        raise IndexError(
            "BLIP vision encoder does not contain Layer 11."
        )

    target_layer = encoder.layers[
        TARGET_LAYER_INDEX
    ]

    if not hasattr(target_layer, "self_attn"):

        raise AttributeError(
            "Layer 11 does not expose self_attn."
        )

    attention_module = target_layer.self_attn

    print_status(
        "Verified target: "
        "model.vision_model.encoder.layers[11].self_attn"
    )

    return attention_module


# ============================================================
# 6. PASSIVE FORWARD HOOK
# ============================================================

def create_attention_capture_hook(
    capture_storage: List[torch.Tensor],
):

    """
    Captures the second element of the attention output:

        (output, attention_probs)

    The captured tensor is detached and copied to CPU
    to avoid retaining the CUDA computation graph.

    The hook does not modify the original output.
    """

    def attention_capture_hook(
        module,
        inputs,
        output,
    ):

        if not isinstance(output, tuple):

            raise TypeError(
                "Attention module did not return a tuple."
            )

        if len(output) < 2:

            raise ValueError(
                "Attention output does not contain probabilities."
            )

        attention_probs = output[1]

        if not isinstance(
            attention_probs,
            torch.Tensor,
        ):

            raise TypeError(
                "Attention probabilities are not a tensor."
            )

        actual_shape = tuple(
            attention_probs.shape
        )

        if actual_shape != EXPECTED_ATTENTION_SHAPE:

            raise ValueError(
                f"Expected {EXPECTED_ATTENTION_SHAPE}, "
                f"received {actual_shape}."
            )

        captured_tensor = (
            attention_probs
            .detach()
            .to(
                device="cpu",
                dtype=torch.float32,
            )
        )

        capture_storage.append(
            captured_tensor
        )

        print_status(
            f"Attention captured: {actual_shape}"
        )

        print_status(
            f"Captured tensor device: {captured_tensor.device}"
        )

        # Returning None leaves the original output unchanged.

    return attention_capture_hook


# ============================================================
# 7. TEMPERATURE-SCALED FORWARD METHOD
# ============================================================

def temperature_scaled_forward(
    self,
    hidden_states: torch.Tensor,
    **kwargs: Any,
):

    """
    Reproduces the verified installed BlipAttention.forward.

    Only one mathematical operation is changed:

        attention_scores = attention_scores / TEMPERATURE

    This occurs after score scaling and before softmax.
    """

    batch_size, target_length, embed_dim = (
        hidden_states.size()
    )

    # --------------------------------------------------------
    # ORIGINAL QKV PROJECTION
    # --------------------------------------------------------

    mixed_qkv = (
        self.qkv(hidden_states)
        .reshape(
            batch_size,
            target_length,
            3,
            self.num_heads,
            embed_dim // self.num_heads,
        )
        .permute(2, 0, 3, 1, 4)
    )

    query_states = mixed_qkv[0]
    key_states = mixed_qkv[1]
    value_states = mixed_qkv[2]

    # --------------------------------------------------------
    # ORIGINAL ATTENTION SCORE CALCULATION
    # --------------------------------------------------------

    attention_scores = torch.matmul(
        query_states,
        key_states.transpose(-1, -2),
    )

    attention_scores = (
        attention_scores * self.scale
    )

    # --------------------------------------------------------
    # TEMPERATURE INTERVENTION
    # --------------------------------------------------------

    attention_scores = (
        attention_scores / TEMPERATURE
    )

    # --------------------------------------------------------
    # ORIGINAL SOFTMAX
    # --------------------------------------------------------

    attention_probs = F.softmax(
        attention_scores,
        dim=-1,
    )

    # --------------------------------------------------------
    # ORIGINAL DROPOUT
    # --------------------------------------------------------

    attention_probs = self.dropout(
        attention_probs
    )

    # --------------------------------------------------------
    # ORIGINAL CONTEXT CALCULATION
    # --------------------------------------------------------

    context_layer = torch.matmul(
        attention_probs,
        value_states,
    ).permute(0, 2, 1, 3)

    new_context_layer_shape = (
        context_layer.size()[:-2]
        + (self.embed_dim,)
    )

    context_layer = context_layer.reshape(
        new_context_layer_shape
    )

    # --------------------------------------------------------
    # ORIGINAL OUTPUT PROJECTION
    # --------------------------------------------------------

    output = self.projection(
        context_layer
    )

    return output, attention_probs


# ============================================================
# 8. TEMPORARY MONKEY-PATCH CONTROLLER
# ============================================================

class AttentionIntervention:

    """
    Temporarily replaces the attention module's forward method.

    The original instance-level method state is restored
    when leaving the context manager.
    """

    def __init__(
        self,
        attention_module,
        enabled: bool,
    ):

        self.attention_module = attention_module

        self.enabled = enabled

        self.had_instance_forward = False

        self.original_instance_forward = None

    def __enter__(self):

        if not self.enabled:

            print_status(
                "Temperature intervention: DISABLED"
            )

            return self

        module = self.attention_module

        self.had_instance_forward = (
            "forward" in module.__dict__
        )

        if self.had_instance_forward:

            self.original_instance_forward = (
                module.__dict__["forward"]
            )

        module.forward = MethodType(
            temperature_scaled_forward,
            module,
        )

        print_status(
            f"Temperature intervention ENABLED: T={TEMPERATURE}"
        )

        return self

    def __exit__(
        self,
        exc_type,
        exc_value,
        traceback,
    ):

        if not self.enabled:

            return False

        module = self.attention_module

        if self.had_instance_forward:

            module.forward = (
                self.original_instance_forward
            )

        elif "forward" in module.__dict__:

            delattr(
                module,
                "forward",
            )

        print_status(
            "Original attention forward method restored."
        )

        self.original_instance_forward = None

        return False


# ============================================================
# 9. MEMORY CLEANUP
# ============================================================

def cleanup_evaluation_memory():

    """
    Releases Python garbage and unused CUDA cache.

    Captured attention tensors are stored on CPU.
    """

    gc.collect()

    if torch.cuda.is_available():

        torch.cuda.empty_cache()

        print_status(
            "CUDA cache cleared."
        )


# ============================================================
# 10. SINGLE CONDITION EVALUATION
# ============================================================

def evaluate_condition(
    vlm: DecepticonVLM,
    image: Image.Image,
    condition_name: str,
):

    """
    Runs one inference condition.

    Every condition receives:
        - A fresh passive attention hook.
        - A temporary intervention only when required.
        - Hook removal in finally.
        - CUDA cleanup after evaluation.

    Returns the answer and captured CPU attention tensor.
    """

    print_header(
        condition_name
    )

    attention_module = get_target_attention_module(
        vlm
    )

    capture_storage: List[torch.Tensor] = []

    hook_handle = None

    use_defense = (
        condition_name
        == "Perturbed (With Layer-11 Defense)"
    )

    try:

        # ----------------------------------------------------
        # REGISTER PASSIVE HOOK
        # ----------------------------------------------------

        hook_handle = (
            attention_module.register_forward_hook(
                create_attention_capture_hook(
                    capture_storage
                )
            )
        )

        print_status(
            "Passive forward hook registered."
        )

        # ----------------------------------------------------
        # RUN INFERENCE
        # ----------------------------------------------------

        with AttentionIntervention(
            attention_module,
            enabled=use_defense,
        ):

            answer = vlm.infer(
                image=image,
                prompt=QUESTION,
                max_new_tokens=MAX_NEW_TOKENS,
            )

        # ----------------------------------------------------
        # VALIDATE CAPTURE
        # ----------------------------------------------------

        if len(capture_storage) != 1:

            raise RuntimeError(
                "Expected exactly one Layer-11 capture; "
                f"received {len(capture_storage)}."
            )

        captured_attention = capture_storage[0]

        actual_shape = tuple(
            captured_attention.shape
        )

        if actual_shape != EXPECTED_ATTENTION_SHAPE:

            raise RuntimeError(
                f"Attention shape validation failed: {actual_shape}"
            )

        if not torch.isfinite(
            captured_attention
        ).all():

            raise RuntimeError(
                "Captured attention contains NaN or infinity."
            )

        print_status(
            f"VQA answer: {answer}"
        )

        print_status(
            f"Verified attention shape: {actual_shape}"
        )

        print_status(
            f"Attention dtype: {captured_attention.dtype}"
        )

        print_status(
            "Attention capture verification: PASSED"
        )

        return {
            "condition": condition_name,
            "answer": answer,
            "attention": captured_attention,
            "shape_valid": True,
        }

    finally:

        # ----------------------------------------------------
        # REMOVE FORWARD HOOK
        # ----------------------------------------------------

        if hook_handle is not None:

            hook_handle.remove()

            hook_handle = None

            print_status(
                "Forward hook removed."
            )

        # ----------------------------------------------------
        # RELEASE TEMPORARY STORAGE
        # ----------------------------------------------------

        del capture_storage

        gc.collect()

        cleanup_evaluation_memory()


# ============================================================
# 11. THREE-CONDITION FLIGHT TEST
# ============================================================

def run_module_2_3():

    print_header(
        "MODULE 2.3: LIVE ATTENTION CAPTURE AND INTERVENTION"
    )

    print_status(
        f"Expected attention shape: {EXPECTED_ATTENTION_SHAPE}"
    )

    print_status(
        f"Temperature coefficient: {TEMPERATURE}"
    )

    # --------------------------------------------------------
    # SAMPLE IMAGE
    # --------------------------------------------------------

    image_path = find_sample_image()

    original_image = DecepticonVLM.load_image(
        image_path
    )

    perturbed_image = generate_perturbed_image(
        original_image
    )

    print_status(
        "Original and perturbed images prepared."
    )

    # --------------------------------------------------------
    # MODEL INITIALIZATION
    # --------------------------------------------------------

    vlm = None

    results: Dict[str, Dict[str, Any]] = {}

    try:

        vlm = DecepticonVLM(
            max_new_tokens=MAX_NEW_TOKENS
        )

        # ----------------------------------------------------
        # CONDITION 1: CLEAN BASELINE
        # ----------------------------------------------------

        results["clean"] = evaluate_condition(
            vlm=vlm,
            image=original_image,
            condition_name=CONDITIONS[0],
        )

        # ----------------------------------------------------
        # CONDITION 2: PERTURBED, NO DEFENSE
        # ----------------------------------------------------

        results["perturbed"] = evaluate_condition(
            vlm=vlm,
            image=perturbed_image,
            condition_name=CONDITIONS[1],
        )

        # ----------------------------------------------------
        # CONDITION 3: PERTURBED, WITH DEFENSE
        # ----------------------------------------------------

        results["defense"] = evaluate_condition(
            vlm=vlm,
            image=perturbed_image,
            condition_name=CONDITIONS[2],
        )

        # ----------------------------------------------------
        # SHAPE VERIFICATION
        # ----------------------------------------------------

        print_header(
            "MODULE 2.3 SHAPE VERIFICATION"
        )

        all_valid = True

        for result in results.values():

            actual_shape = tuple(
                result["attention"].shape
            )

            valid = (
                actual_shape
                == EXPECTED_ATTENTION_SHAPE
            )

            all_valid = all_valid and valid

            print(
                f"{result['condition']}: "
                f"{actual_shape} | "
                f"{'PASSED' if valid else 'FAILED'}"
            )

        if not all_valid:

            raise RuntimeError(
                "One or more attention shape checks failed."
            )

        # ----------------------------------------------------
        # MODULE 2.2 JSD INTEGRATION
        # ----------------------------------------------------

        print_header(
            "MODULE 2.2 JSD INTEGRATION"
        )

        clean_attention = results["clean"]["attention"]

        perturbed_attention = results["perturbed"]["attention"]

        defense_attention = results["defense"]["attention"]

        jsd_without_defense = calculate_tensor_jsd(
            clean_attention,
            perturbed_attention,
            reduction="mean_heads",
        )

        jsd_with_defense = calculate_tensor_jsd(
            clean_attention,
            defense_attention,
            reduction="mean_heads",
        )

        print(
            "Clean vs Perturbed (No Defense) "
            f"Mean Head JSD: "
            f"{jsd_without_defense.item():.8f} nats"
        )

        print(
            "Clean vs Perturbed (With Defense) "
            f"Mean Head JSD: "
            f"{jsd_with_defense.item():.8f} nats"
        )

        # ----------------------------------------------------
        # RELEASE TEMPORARY JSD REFERENCES
        # ----------------------------------------------------

        del clean_attention
        del perturbed_attention
        del defense_attention

        del jsd_without_defense
        del jsd_with_defense

        cleanup_evaluation_memory()

        # ----------------------------------------------------
        # FINAL VERIFICATION
        # ----------------------------------------------------

        print_header(
            "MODULE 2.3 EXECUTION SUMMARY"
        )

        print_status(
            "Clean Baseline: PASSED"
        )

        print_status(
            "Perturbed (No Defense): PASSED"
        )

        print_status(
            "Perturbed (With Layer-11 Defense): PASSED"
        )

        print_status(
            "All three attention tensors verified."
        )

        print_status(
            "Module 2.2 JSD integration: PASSED"
        )

        print_status(
            "MODULE 2.3 SELF-TEST PASSED."
        )

    finally:

        # ----------------------------------------------------
        # MODEL CLEANUP
        # ----------------------------------------------------

        if vlm is not None:

            vlm.unload()

            vlm = None

        # ----------------------------------------------------
        # RELEASE IMAGE REFERENCES
        # ----------------------------------------------------

        del original_image
        del perturbed_image

        gc.collect()

        if torch.cuda.is_available():

            torch.cuda.empty_cache()

        print_status(
            "Final memory cleanup completed."
        )


# ============================================================
# 12. ENTRY POINT
# ============================================================

if __name__ == "__main__":

    run_module_2_3()
