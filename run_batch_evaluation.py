
"""
DECEPTICON-X v0.2.0
MODULE 2.4: MASTER LOOP INTEGRATION

Unified pipeline:
    Module 2.1: Dataset discovery and validation
    Module 2.2: Tensor-level Jensen-Shannon Divergence
    Module 2.3: Layer-11 attention capture and intervention
    Module 2.4: Sequential batch execution and streaming CSV logging

Evaluation configurations:
    1. Clean Baseline
    2. Perturbed (No Defense)
    3. Perturbed (With Layer-11 Defense)

Output:
    experiments/v020_global_metrics.csv

Hardware target:
    NVIDIA GPU with 6 GB VRAM

Important:
    - One model instance is reused across the batch.
    - Images are processed sequentially.
    - Attention captures are moved to CPU.
    - CSV rows are flushed immediately after each pass.
    - The original attention forward method is restored.
    - Forward hooks are removed after each pass.
"""

# ============================================================
# 1. IMPORTS
# ============================================================

import csv
import gc
import os
import time

from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from PIL import Image, UnidentifiedImageError

from models.vlm_loader import DecepticonVLM

from experiments.tensor_jsd import (
    calculate_tensor_jsd,
)

from experiments.live_attention_hooks import (
    get_target_attention_module,
    create_attention_capture_hook,
    AttentionIntervention,
    generate_perturbed_image,
    EXPECTED_ATTENTION_SHAPE,
    CONDITIONS,
    QUESTION,
    MAX_NEW_TOKENS,
)


# ============================================================
# 2. GLOBAL CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

IMAGE_DIRECTORY = (
    PROJECT_ROOT
    / "examples"
    / "benchmark_images"
)

OUTPUT_CSV = (
    PROJECT_ROOT
    / "experiments"
    / "v020_global_metrics.csv"
)

MAX_IMAGES = 50

SUPPORTED_FORMATS = {
    ".png",
    ".jpg",
    ".jpeg",
}

EXPECTED_CONFIGURATIONS = [
    "Clean Baseline",
    "Perturbed (No Defense)",
    "Perturbed (With Layer-11 Defense)",
]

CSV_COLUMNS = [
    "Image_Filename",
    "Configuration",
    "Layer_11_JSD",
    "Latency_ms",
    "Generated_Answer",
]


# ============================================================
# 3. CONSOLE LOGGING
# ============================================================

def print_header(title: str) -> None:

    print()
    print("=" * 76)
    print(f"DECEPTICON-X v0.2.0 | {title}")
    print("=" * 76)


def print_status(message: str) -> None:

    print(f"[Decepticon-X] {message}")


def print_progress(
    current: int,
    total: int,
    filename: str,
) -> None:

    print()
    print("-" * 76)
    print(
        f"IMAGE {current}/{total} | {filename}"
    )
    print("-" * 76)


# ============================================================
# 4. MODULE 2.1: DATASET INITIALIZATION
# ============================================================

def initialize_image_directory() -> None:

    """
    Creates the benchmark directory if it does not exist.
    """

    IMAGE_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    print_status(
        f"Benchmark directory: {IMAGE_DIRECTORY}"
    )


def generate_synthetic_image() -> Path:

    """
    Generates a deterministic synthetic RGB image.

    This fallback is used only when no valid benchmark
    images are available.
    """

    print_status(
        "No valid benchmark images found."
    )

    print_status(
        "Generating deterministic NumPy fallback image."
    )

    rng = np.random.default_rng(42)

    image_array = rng.integers(
        low=0,
        high=256,
        size=(224, 224, 3),
        dtype=np.uint8,
    )

    image = Image.fromarray(
        image_array
    )

    fallback_path = (
        IMAGE_DIRECTORY / "img_01.png"
    )

    image.save(
        fallback_path,
        format="PNG",
    )

    image.close()

    del image_array
    del image

    gc.collect()

    print_status(
        f"Synthetic fallback created: {fallback_path.name}"
    )

    return fallback_path


def is_valid_image(
    image_path: Path,
) -> bool:

    """
    Validates an image using PIL verification and decoding.
    """

    try:

        with Image.open(image_path) as image:

            image.verify()

        with Image.open(image_path) as image:

            image.load()

            if image.width <= 0 or image.height <= 0:

                return False

        return True

    except (
        OSError,
        ValueError,
        UnidentifiedImageError,
    ):

        return False


def curate_dataset() -> List[Path]:

    """
    Discovers and validates benchmark images.

    Maximum:
        50 images.

    If no valid images exist:
        Generate one synthetic fallback image.
    """

    initialize_image_directory()

    print_status(
        "Scanning benchmark directory."
    )

    candidates = sorted(
        path
        for path in IMAGE_DIRECTORY.iterdir()
        if (
            path.is_file()
            and path.suffix.lower() in SUPPORTED_FORMATS
        )
    )

    print_status(
        f"Discovered {len(candidates)} candidate image(s)."
    )

    valid_images: List[Path] = []

    for image_path in candidates:

        if len(valid_images) >= MAX_IMAGES:

            print_status(
                f"Maximum image limit reached: {MAX_IMAGES}"
            )

            break

        if is_valid_image(image_path):

            valid_images.append(
                image_path
            )

            print_status(
                f"VALID: {image_path.name}"
            )

        else:

            print_status(
                f"INVALID: {image_path.name}"
            )

    if not valid_images:

        fallback_path = generate_synthetic_image()

        if not is_valid_image(fallback_path):

            raise RuntimeError(
                "Synthetic fallback image failed validation."
            )

        valid_images.append(
            fallback_path
        )

    print_status(
        f"Dataset curation complete: "
        f"{len(valid_images)} valid image(s)."
    )

    return valid_images


# ============================================================
# 5. MODULE 2.4: STREAMING CSV LOGGER
# ============================================================

class StreamingCSVLogger:

    """
    Writes every completed configuration directly to CSV.

    Each row is flushed immediately. No batch-wide metrics
    collection is required.
    """

    def __init__(
        self,
        output_path: Path,
    ):

        self.output_path = output_path

        self.rows_logged = 0

        self.file_handle = None

        self.writer = None

    def __enter__(self):

        self.output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        # Open at the beginning of execution.
        # Existing output is intentionally replaced.

        self.file_handle = open(
            self.output_path,
            mode="w",
            newline="",
            encoding="utf-8",
        )

        self.writer = csv.DictWriter(
            self.file_handle,
            fieldnames=CSV_COLUMNS,
        )

        self.writer.writeheader()

        self.flush()

        print_status(
            f"Streaming CSV initialized: {self.output_path}"
        )

        return self

    def write_result(
        self,
        image_filename: str,
        configuration: str,
        jsd_value: Optional[float],
        latency_ms: Optional[float],
        generated_answer: str,
    ) -> None:

        """
        Writes one completed configuration result.
        """

        if self.writer is None:

            raise RuntimeError(
                "CSV logger is not initialized."
            )

        row = {
            "Image_Filename": image_filename,
            "Configuration": configuration,
            "Layer_11_JSD": (
                ""
                if jsd_value is None
                else f"{jsd_value:.10f}"
            ),
            "Latency_ms": (
                ""
                if latency_ms is None
                else f"{latency_ms:.4f}"
            ),
            "Generated_Answer": generated_answer,
        }

        self.writer.writerow(row)

        self.flush()

        self.rows_logged += 1

        print_status(
            f"CSV row committed: {self.rows_logged}"
        )

    def flush(self) -> None:

        """
        Flushes Python buffers and requests an OS-level
        file synchronization.
        """

        if self.file_handle is None:

            return

        self.file_handle.flush()

        os.fsync(
            self.file_handle.fileno()
        )

    def __exit__(
        self,
        exc_type,
        exc_value,
        traceback,
    ):

        if self.file_handle is not None:

            self.flush()

            self.file_handle.close()

            self.file_handle = None

            self.writer = None

            print_status(
                "Streaming CSV file closed."
            )

        return False


# ============================================================
# 6. MODULE 2.3: ATTENTION CAPTURE
# ============================================================

def capture_attention_for_configuration(
    vlm: DecepticonVLM,
    image: Image.Image,
    configuration: str,
) -> Dict[str, Any]:

    """
    Executes one model inference configuration.

    The attention hook is registered dynamically.

    The temperature intervention is enabled only for:

        Perturbed (With Layer-11 Defense)

    The original forward method is restored by the
    AttentionIntervention context manager.
    """

    attention_module = get_target_attention_module(
        vlm
    )

    captured_attention: List[torch.Tensor] = []

    hook_handle = None

    use_defense = (
        configuration
        == "Perturbed (With Layer-11 Defense)"
    )

    answer = ""

    latency_ms = None

    attention_tensor = None

    try:

        # ----------------------------------------------------
        # REGISTER PASSIVE FORWARD HOOK
        # ----------------------------------------------------

        hook_handle = (
            attention_module.register_forward_hook(
                create_attention_capture_hook(
                    captured_attention
                )
            )
        )

        print_status(
            f"Forward hook registered: {configuration}"
        )

        # ----------------------------------------------------
        # START CONFIGURATION TIMER
        # ----------------------------------------------------

        start_time = time.time()

        try:

            # ------------------------------------------------
            # DEFENSE OR BASELINE INFERENCE
            # ------------------------------------------------

            with AttentionIntervention(
                attention_module,
                enabled=use_defense,
            ):

                answer = vlm.infer(
                    image=image,
                    prompt=QUESTION,
                    max_new_tokens=MAX_NEW_TOKENS,
                )

        finally:

            end_time = time.time()

            latency_ms = (
                end_time - start_time
            ) * 1000.0

        # ----------------------------------------------------
        # VERIFY ATTENTION CAPTURE
        # ----------------------------------------------------

        if len(captured_attention) != 1:

            raise RuntimeError(
                "Expected exactly one Layer-11 attention capture. "
                f"Received: {len(captured_attention)}"
            )

        attention_tensor = captured_attention[0]

        actual_shape = tuple(
            attention_tensor.shape
        )

        if actual_shape != EXPECTED_ATTENTION_SHAPE:

            raise RuntimeError(
                f"Unexpected attention shape: {actual_shape}"
            )

        if not torch.isfinite(
            attention_tensor
        ).all():

            raise RuntimeError(
                "Captured attention contains NaN or infinity."
            )

        print_status(
            f"Answer: {answer}"
        )

        print_status(
            f"Latency: {latency_ms:.4f} ms"
        )

        print_status(
            f"Attention shape verified: {actual_shape}"
        )

        return {
            "answer": answer,
            "attention": attention_tensor,
            "latency_ms": latency_ms,
        }

    finally:

        # ----------------------------------------------------
        # REMOVE HOOK AFTER EVERY CONFIGURATION
        # ----------------------------------------------------

        if hook_handle is not None:

            hook_handle.remove()

            hook_handle = None

            print_status(
                "Forward hook removed."
            )

        # ----------------------------------------------------
        # RELEASE LOCAL REFERENCES
        # ----------------------------------------------------

        del captured_attention

        if torch.cuda.is_available():

            torch.cuda.empty_cache()

        gc.collect()


# ============================================================
# 7. MODULE 2.2: JSD CALCULATION
# ============================================================

def calculate_layer_11_jsd(
    clean_attention: torch.Tensor,
    current_attention: torch.Tensor,
) -> float:

    """
    Calculates mean per-head JSD between clean and
    current Layer-11 attention probabilities.

    Both tensors must be CPU tensors with matching shapes.
    """

    if tuple(clean_attention.shape) != tuple(
        current_attention.shape
    ):

        raise ValueError(
            "Clean and current attention shapes do not match."
        )

    jsd_tensor = calculate_tensor_jsd(
        clean_attention,
        current_attention,
        reduction="mean_heads",
    )

    jsd_value = float(
        jsd_tensor.item()
    )

    if not np.isfinite(jsd_value):

        raise ValueError(
            "JSD calculation returned a non-finite value."
        )

    del jsd_tensor

    return jsd_value


# ============================================================
# 8. SINGLE IMAGE: THREE-CONDITION SWEEP
# ============================================================

def evaluate_single_image(
    vlm: DecepticonVLM,
    image_path: Path,
    image_index: int,
    total_images: int,
    logger: StreamingCSVLogger,
) -> None:

    """
    Executes all three configurations for one image.

    Clean attention is retained on CPU as the reference
    distribution for both perturbed configurations.

    Every configuration is logged immediately.
    """

    print_progress(
        image_index,
        total_images,
        image_path.name,
    )

    original_image = None

    perturbed_image = None

    clean_reference_attention = None

    try:

        # ----------------------------------------------------
        # LOAD ORIGINAL IMAGE
        # ----------------------------------------------------

        original_image = DecepticonVLM.load_image(
            image_path
        )

        # ----------------------------------------------------
        # GENERATE REPRODUCIBLE PERTURBATION
        # ----------------------------------------------------

        perturbed_image = generate_perturbed_image(
            original_image
        )

        print_status(
            "Original and Gaussian-perturbed images prepared."
        )

        # ----------------------------------------------------
        # CONDITION 1: CLEAN BASELINE
        # ----------------------------------------------------

        print_header(
            "CONDITION 1/3: CLEAN BASELINE"
        )

        clean_result = capture_attention_for_configuration(
            vlm=vlm,
            image=original_image,
            configuration=EXPECTED_CONFIGURATIONS[0],
        )

        clean_reference_attention = (
            clean_result["attention"]
        )

        # Clean baseline is the reference distribution.
        clean_jsd = 0.0

        logger.write_result(
            image_filename=image_path.name,
            configuration=EXPECTED_CONFIGURATIONS[0],
            jsd_value=clean_jsd,
            latency_ms=clean_result["latency_ms"],
            generated_answer=clean_result["answer"],
        )

        print_status(
            "Clean baseline logged."
        )

        del clean_result

        # ----------------------------------------------------
        # CONDITION 2: PERTURBED WITHOUT DEFENSE
        # ----------------------------------------------------

        print_header(
            "CONDITION 2/3: PERTURBED WITHOUT DEFENSE"
        )

        perturbed_result = (
            capture_attention_for_configuration(
                vlm=vlm,
                image=perturbed_image,
                configuration=EXPECTED_CONFIGURATIONS[1],
            )
        )

        perturbed_jsd = calculate_layer_11_jsd(
            clean_reference_attention,
            perturbed_result["attention"],
        )

        logger.write_result(
            image_filename=image_path.name,
            configuration=EXPECTED_CONFIGURATIONS[1],
            jsd_value=perturbed_jsd,
            latency_ms=perturbed_result["latency_ms"],
            generated_answer=perturbed_result["answer"],
        )

        print_status(
            f"Perturbed baseline JSD: {perturbed_jsd:.10f}"
        )

        del perturbed_result

        # ----------------------------------------------------
        # CONDITION 3: PERTURBED WITH LAYER-11 DEFENSE
        # ----------------------------------------------------

        print_header(
            "CONDITION 3/3: PERTURBED WITH LAYER-11 DEFENSE"
        )

        defense_result = (
            capture_attention_for_configuration(
                vlm=vlm,
                image=perturbed_image,
                configuration=EXPECTED_CONFIGURATIONS[2],
            )
        )

        defense_jsd = calculate_layer_11_jsd(
            clean_reference_attention,
            defense_result["attention"],
        )

        logger.write_result(
            image_filename=image_path.name,
            configuration=EXPECTED_CONFIGURATIONS[2],
            jsd_value=defense_jsd,
            latency_ms=defense_result["latency_ms"],
            generated_answer=defense_result["answer"],
        )

        print_status(
            f"Defense JSD: {defense_jsd:.10f}"
        )

        del defense_result

        # ----------------------------------------------------
        # IMAGE COMPLETION
        # ----------------------------------------------------

        print_status(
            f"Completed all three configurations: {image_path.name}"
        )

    finally:

        # ----------------------------------------------------
        # IMAGE-LEVEL TEARDOWN
        # ----------------------------------------------------

        if clean_reference_attention is not None:

            del clean_reference_attention

        if original_image is not None:

            original_image.close()

            del original_image

        if perturbed_image is not None:

            perturbed_image.close()

            del perturbed_image

        gc.collect()

        if torch.cuda.is_available():

            torch.cuda.empty_cache()

        print_status(
            "Image-level memory cleanup completed."
        )


# ============================================================
# 9. MASTER BATCH EXECUTION
# ============================================================

def run_master_batch() -> None:

    """
    Main execution controller.

    CSV is opened before dataset processing and model loading.

    One model instance is reused for the entire batch.
    """

    overall_start_time = time.time()

    total_rows_logged = 0

    total_images = 0

    model = None

    print_header(
        "MODULE 2.4: MASTER BATCH EXECUTION"
    )

    print_status(
        f"PyTorch version: {torch.__version__}"
    )

    print_status(
        f"CUDA available: {torch.cuda.is_available()}"
    )

    if torch.cuda.is_available():

        print_status(
            f"GPU: {torch.cuda.get_device_name(0)}"
        )

    print_status(
        f"Maximum image count: {MAX_IMAGES}"
    )

    print_status(
        f"CSV output: {OUTPUT_CSV}"
    )

    # --------------------------------------------------------
    # OPEN STREAMING LOGGER FIRST
    # --------------------------------------------------------

    with StreamingCSVLogger(
        OUTPUT_CSV
    ) as logger:

        try:

            # ------------------------------------------------
            # DATASET DISCOVERY
            # ------------------------------------------------

            image_paths = curate_dataset()

            total_images = len(image_paths)

            print_status(
                f"Images scheduled for evaluation: {total_images}"
            )

            print_status(
                f"Configurations per image: "
                f"{len(EXPECTED_CONFIGURATIONS)}"
            )

            print_status(
                f"Expected total CSV rows: "
                f"{total_images * len(EXPECTED_CONFIGURATIONS)}"
            )

            # ------------------------------------------------
            # LOAD MODEL ONCE
            # ------------------------------------------------

            print_header(
                "MODEL INITIALIZATION"
            )

            model = DecepticonVLM(
                max_new_tokens=MAX_NEW_TOKENS
            )

            print_status(
                "Model initialized successfully."
            )

            # ------------------------------------------------
            # SEQUENTIAL IMAGE LOOP
            # ------------------------------------------------

            for image_index, image_path in enumerate(
                image_paths,
                start=1,
            ):

                try:

                    evaluate_single_image(
                        vlm=model,
                        image_path=image_path,
                        image_index=image_index,
                        total_images=total_images,
                        logger=logger,
                    )

                except Exception as image_error:

                    print_status(
                        f"IMAGE FAILED: {image_path.name}"
                    )

                    print_status(
                        f"Reason: {type(image_error).__name__}: "
                        f"{image_error}"
                    )

                    # Continue with the next image.
                    # Successful configuration rows remain
                    # committed in the CSV.

                    gc.collect()

                    if torch.cuda.is_available():

                        torch.cuda.empty_cache()

                finally:

                    logger.flush()

            # ------------------------------------------------
            # BATCH COMPLETION
            # ------------------------------------------------

            total_rows_logged = logger.rows_logged

        finally:

            # ------------------------------------------------
            # MODEL TEARDOWN
            # ------------------------------------------------

            if model is not None:

                model.unload()

                model = None

                print_status(
                    "Model unloaded."
                )

            gc.collect()

            if torch.cuda.is_available():

                torch.cuda.empty_cache()

                print_status(
                    "Final CUDA cache cleanup completed."
                )

            total_rows_logged = logger.rows_logged

    # --------------------------------------------------------
    # FINAL EXECUTION METRICS
    # --------------------------------------------------------

    overall_end_time = time.time()

    total_execution_time = (
        overall_end_time - overall_start_time
    )

    expected_rows = (
        total_images * len(EXPECTED_CONFIGURATIONS)
    )

    print_header(
        "MODULE 2.4 FINAL EXECUTION REPORT"
    )

    print(
        f"Images scheduled:          {total_images}"
    )

    print(
        f"Configurations per image:  "
        f"{len(EXPECTED_CONFIGURATIONS)}"
    )

    print(
        f"Expected CSV rows:         {expected_rows}"
    )

    print(
        f"Successfully logged rows:  {total_rows_logged}"
    )

    print(
        f"Total execution time:      "
        f"{total_execution_time:.4f} seconds"
    )

    print(
        f"CSV output:                {OUTPUT_CSV}"
    )

    print(
        f"CSV exists:                {OUTPUT_CSV.exists()}"
    )

    if total_rows_logged == expected_rows:

        print()
        print("=" * 76)
        print(
            "DECEPTICON-X v0.2.0 | MODULE 2.4 COMPLETED"
        )
        print(
            "MASTER BATCH EXECUTION FINISHED"
        )
        print(
            "STREAMING CSV LOGGING VERIFIED"
        )
        print("=" * 76)

    else:

        print()
        print("=" * 76)
        print(
            "DECEPTICON-X v0.2.0 | MODULE 2.4 INCOMPLETE"
        )

        print(
            f"Missing or failed rows: "
            f"{expected_rows - total_rows_logged}"
        )

        print(
            "Inspect the terminal output and CSV."
        )

        print("=" * 76)


# ============================================================
# 10. ENTRY POINT
# ============================================================

if __name__ == "__main__":

    run_master_batch()
