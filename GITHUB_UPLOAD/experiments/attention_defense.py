
import csv
from pathlib import Path
from types import MethodType

import numpy as np
import torch
import torch.nn.functional as F

from PIL import Image
from transformers import AutoProcessor, BlipForQuestionAnswering


# ============================================================
# DECEPTICON-X | MODULE 04 | PART 01
# RUNTIME ATTENTION DEFENSE ENGINE
# ============================================================

MODEL_ID = "Salesforce/blip-vqa-base"

BASE_DIR = Path("experiments/attention_outputs")

CLEAN_IMAGE_FILE = BASE_DIR / "clean_image.png"
NOISY_IMAGE_FILE = BASE_DIR / "gaussian_noise_8_255.png"

OUTPUT_FILE = Path(
    "experiments/module_04_defense_results.csv"
)

QUESTION = "What is happening in this image?"

# Exploratory temperature, not an optimized value.
DEFENSE_TEMPERATURE = 1.2

TARGET_LAYERS = {
    "layer_11": [11],
    "layer_10_11": [10, 11],
}

EPSILON = 1e-12


# ============================================================
# ATTENTION METRICS
# ============================================================

def normalize_attention(attention):
    """Normalize each attention row into a probability distribution."""

    attention = np.clip(attention, 0.0, None)

    row_sum = attention.sum(
        axis=-1,
        keepdims=True,
    )

    return attention / np.maximum(row_sum, EPSILON)


def calculate_jsd(clean, noisy):
    """Calculate mean Jensen-Shannon divergence in bits."""

    p = normalize_attention(clean)
    q = normalize_attention(noisy)

    midpoint = 0.5 * (p + q)

    kl_pm = np.sum(
        p * np.log2(
            np.maximum(p, EPSILON)
            / np.maximum(midpoint, EPSILON)
        ),
        axis=-1,
    )

    kl_qm = np.sum(
        q * np.log2(
            np.maximum(q, EPSILON)
            / np.maximum(midpoint, EPSILON)
        ),
        axis=-1,
    )

    return float(np.mean(0.5 * (kl_pm + kl_qm)))


def calculate_entropy(attention):
    """Calculate mean attention entropy in bits."""

    probabilities = normalize_attention(attention)

    entropy = -np.sum(
        probabilities * np.log2(
            np.maximum(probabilities, EPSILON)
        ),
        axis=-1,
    )

    return float(np.mean(entropy))


# ============================================================
# MODEL LOADING
# ============================================================

def load_model():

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

    print("[Decepticon-X] Model loaded successfully.")

    return processor, model, device


# ============================================================
# ATTENTION MODULE DISCOVERY
# ============================================================

def get_attention_modules(model):

    layers = model.vision_model.encoder.layers

    if len(layers) != 12:
        raise RuntimeError(
            f"Expected 12 vision layers, found {len(layers)}."
        )

    modules = {}

    for index, layer in enumerate(layers):

        if not hasattr(layer, "self_attn"):
            raise AttributeError(
                f"Layer {index} has no self_attn module."
            )

        modules[index] = layer.self_attn

    print(
        f"[Defense] Located {len(modules)} vision attention modules."
    )

    return modules


# ============================================================
# RUNTIME ATTENTION INTERVENTION
# ============================================================

def install_attention_defense(
    model,
    temperature,
    target_layers,
    captured_attention,
):
    """
    Intervene directly in the BLIP attention forward pass.

    Untargeted layers use T=1.0.
    Targeted layers use the specified temperature.

    Captures the actual attention probabilities used to
    calculate downstream context features.
    """

    modules = get_attention_modules(model)

    original_forwards = {}

    for layer_index, module in modules.items():

        original_forwards[layer_index] = module.forward

        layer_temperature = (
            temperature
            if layer_index in target_layers
            else 1.0
        )

        def defended_forward(
            attention_module,
            hidden_states,
            _layer_index=layer_index,
            _temperature=layer_temperature,
            **kwargs,
        ):

            bsz, tgt_len, embed_dim = hidden_states.size()

            mixed_qkv = (
                attention_module.qkv(hidden_states)
                .reshape(
                    bsz,
                    tgt_len,
                    3,
                    attention_module.num_heads,
                    embed_dim // attention_module.num_heads,
                )
                .permute(2, 0, 3, 1, 4)
            )

            query_states = mixed_qkv[0]
            key_states = mixed_qkv[1]
            value_states = mixed_qkv[2]

            attention_scores = torch.matmul(
                query_states,
                key_states.transpose(-1, -2),
            )

            attention_scores = (
                attention_scores * attention_module.scale
            )

            # ------------------------------------------------
            # DEFENSE INTERVENTION
            # ------------------------------------------------

            attention_probs = F.softmax(
                attention_scores / _temperature,
                dim=-1,
            )

            # Original BLIP dropout behaviour.
            attention_probs = attention_module.dropout(
                attention_probs
            )

            # Capture the probabilities actually used.
            captured_attention[_layer_index] = (
                attention_probs.detach()
                .float()
                .cpu()
                .numpy()
            )

            # ------------------------------------------------
            # Original attention context computation
            # ------------------------------------------------

            context_layer = torch.matmul(
                attention_probs,
                value_states,
            ).permute(0, 2, 1, 3)

            new_context_layer_shape = (
                context_layer.size()[:-2]
                + (attention_module.embed_dim,)
            )

            context_layer = context_layer.reshape(
                new_context_layer_shape
            )

            output = attention_module.projection(
                context_layer
            )

            return output, attention_probs

        module.forward = MethodType(
            defended_forward,
            module,
        )

    return modules, original_forwards


def restore_attention_modules(
    modules,
    original_forwards,
):
    """Restore every original attention forward method."""

    for layer_index, module in modules.items():

        module.forward = original_forwards[layer_index]


# ============================================================
# IMAGE AND INFERENCE
# ============================================================

def load_images():

    for path in [CLEAN_IMAGE_FILE, NOISY_IMAGE_FILE]:

        if not path.exists():
            raise FileNotFoundError(
                f"Missing experiment image: {path}"
            )

    clean_image = Image.open(
        CLEAN_IMAGE_FILE
    ).convert("RGB")

    noisy_image = Image.open(
        NOISY_IMAGE_FILE
    ).convert("RGB")

    return clean_image, noisy_image


def generate_answer(
    image,
    question,
    processor,
    model,
    device,
):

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

    return processor.decode(
        output_ids[0],
        skip_special_tokens=True,
    ).strip()


def run_inference(
    image,
    processor,
    model,
    device,
    temperature,
    target_layers,
):
    """
    Run one inference and capture attention from all layers.

    temperature=1.0 and no target layers gives baseline
    attention behaviour.
    """

    captured_attention = {}

    modules, original_forwards = install_attention_defense(
        model=model,
        temperature=temperature,
        target_layers=target_layers,
        captured_attention=captured_attention,
    )

    try:

        answer = generate_answer(
            image=image,
            question=QUESTION,
            processor=processor,
            model=model,
            device=device,
        )

    finally:

        restore_attention_modules(
            modules,
            original_forwards,
        )

    if len(captured_attention) != 12:
        raise RuntimeError(
            "Not all 12 attention layers were captured. "
            f"Captured: {len(captured_attention)}"
        )

    return answer, captured_attention


# ============================================================
# EXPERIMENT MODES
# ============================================================

def run_experiment_mode(
    mode_name,
    target_layers,
    clean_image,
    noisy_image,
    processor,
    model,
    device,
):

    print("\n" + "=" * 65)
    print(f"DEFENSE MODE: {mode_name}")
    print("=" * 65)

    if target_layers:
        temperature = DEFENSE_TEMPERATURE
    else:
        temperature = 1.0

    print(f"Temperature: {temperature}")
    print(f"Target layers: {target_layers or 'None (baseline)'}")

    print("\n[1/2] Clean-image inference...")

    clean_answer, clean_attention = run_inference(
        clean_image,
        processor,
        model,
        device,
        temperature,
        target_layers,
    )

    print(f"Clean answer: {clean_answer}")

    print("\n[2/2] Noisy-image inference...")

    noisy_answer, noisy_attention = run_inference(
        noisy_image,
        processor,
        model,
        device,
        temperature,
        target_layers,
    )

    print(f"Noisy answer: {noisy_answer}")

    answer_changed = clean_answer != noisy_answer

    print(f"Answer changed: {answer_changed}")

    records = []

    for layer_index in range(12):

        clean_matrix = clean_attention[layer_index]
        noisy_matrix = noisy_attention[layer_index]

        jsd = calculate_jsd(
            clean_matrix,
            noisy_matrix,
        )

        clean_entropy = calculate_entropy(
            clean_matrix,
        )

        noisy_entropy = calculate_entropy(
            noisy_matrix,
        )

        records.append({
            "mode": mode_name,
            "layer": f"layer_{layer_index:02d}",
            "temperature": temperature,
            "target_layers": str(target_layers),
            "mean_jsd": jsd,
            "clean_entropy_bits": clean_entropy,
            "noisy_entropy_bits": noisy_entropy,
            "clean_answer": clean_answer,
            "noisy_answer": noisy_answer,
            "answer_changed": answer_changed,
        })

    return records


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n" + "=" * 65)
    print("DECEPTICON-X | MODULE 04 | PART 01")
    print("RUNTIME ATTENTION DEFENSE ENGINE")
    print("=" * 65)

    print("\n[1/4] Loading experiment images...")

    clean_image, noisy_image = load_images()

    print("\n[2/4] Loading BLIP model...")

    processor, model, device = load_model()

    # Baseline: T=1.0 across all layers.
    experiment_modes = [
        ("baseline", []),

        ("defense_layer_11", [11]),

        ("defense_layer_10_11", [10, 11]),
    ]

    all_records = []

    for mode_name, target_layers in experiment_modes:

        records = run_experiment_mode(
            mode_name=mode_name,
            target_layers=target_layers,
            clean_image=clean_image,
            noisy_image=noisy_image,
            processor=processor,
            model=model,
            device=device,
        )

        all_records.extend(records)

    print("\n[3/4] Saving comparative results...")

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fieldnames = list(all_records[0].keys())

    with open(
        OUTPUT_FILE,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(all_records)

    print("\n[4/4] Defense comparison summary")

    print("\n" + "=" * 65)
    print("LAYER 11 DIVERGENCE COMPARISON")
    print("=" * 65)

    for mode_name, _ in experiment_modes:

        layer_11_record = next(
            record
            for record in all_records
            if record["mode"] == mode_name
            and record["layer"] == "layer_11"
        )

        print(
            f"{mode_name:24s} "
            f"JSD = {layer_11_record['mean_jsd']:.8f} "
            f"| Clean entropy = "
            f"{layer_11_record['clean_entropy_bits']:.5f} "
            f"| Noisy entropy = "
            f"{layer_11_record['noisy_entropy_bits']:.5f}"
        )

    print("\n" + "=" * 65)
    print("MODULE 04 | PART 01 EXECUTION FINISHED")
    print("=" * 65)

    print(f"Results saved to: {OUTPUT_FILE.resolve()}")

    print(
        "\nInterpretation: compare the clean-versus-noisy "
        "JSD across modes. A lower value indicates reduced "
        "attention divergence in this experiment, not "
        "necessarily improved VQA accuracy."
    )


if __name__ == "__main__":
    main()
