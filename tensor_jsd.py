
"""
DECEPTICON-X v0.2.0
MODULE 2.2: REAL-TIME TENSOR-LEVEL JSD CALCULATOR

Features:
- Symmetric Jensen-Shannon Divergence.
- Automatic probability normalization.
- Numerical stability using epsilon = 1e-12.
- Global tensor-level JSD.
- Mean JSD across attention heads.
- Individual attention-head JSD.
- Synthetic BLIP tensor self-test.

Expected BLIP attention shape:
(batch_size, num_heads, query_tokens, key_tokens)
(1, 12, 577, 577)
"""

from typing import Optional

import torch


# ============================================================
# 1. CONFIGURATION
# ============================================================

EPSILON = 1e-12

EXPECTED_BLIP_SHAPE = (1, 12, 577, 577)

VALID_REDUCTIONS = {
    "global",
    "mean_heads",
    "per_head",
}


# ============================================================
# 2. TENSOR VALIDATION
# ============================================================

def _prepare_tensors(
    p_tensor: torch.Tensor,
    q_tensor: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Validate and prepare input attention tensors.

    Both tensors must:
    - Be PyTorch tensors.
    - Have identical shapes.
    - Contain finite, non-negative values.
    - Reside on the same device.
    """

    if not isinstance(p_tensor, torch.Tensor):
        raise TypeError("p_tensor must be a PyTorch tensor.")

    if not isinstance(q_tensor, torch.Tensor):
        raise TypeError("q_tensor must be a PyTorch tensor.")

    if p_tensor.shape != q_tensor.shape:
        raise ValueError(
            f"Shape mismatch: P={tuple(p_tensor.shape)}, "
            f"Q={tuple(q_tensor.shape)}"
        )

    if p_tensor.numel() == 0:
        raise ValueError("Input tensors cannot be empty.")

    if p_tensor.device != q_tensor.device:
        raise ValueError(
            "Both tensors must be on the same device."
        )

    if not p_tensor.is_floating_point():
        p_tensor = p_tensor.float()

    if not q_tensor.is_floating_point():
        q_tensor = q_tensor.float()

    dtype = torch.promote_types(
        p_tensor.dtype,
        q_tensor.dtype
    )

    if dtype in (torch.float16, torch.bfloat16):
        dtype = torch.float32

    p_tensor = p_tensor.to(dtype=dtype)
    q_tensor = q_tensor.to(dtype=dtype)

    if not torch.isfinite(p_tensor).all().item():
        raise ValueError("P contains NaN or infinity.")

    if not torch.isfinite(q_tensor).all().item():
        raise ValueError("Q contains NaN or infinity.")

    if torch.any(p_tensor < 0).item():
        raise ValueError("P contains negative values.")

    if torch.any(q_tensor < 0).item():
        raise ValueError("Q contains negative values.")

    return p_tensor, q_tensor


# ============================================================
# 3. PROBABILITY NORMALIZATION
# ============================================================

def _normalize_distribution(
    tensor: torch.Tensor,
    dim: Optional[int] = None,
) -> torch.Tensor:
    """
    Normalize tensor values into probability distributions.

    dim=None:
        Normalize the complete tensor.

    dim=-1:
        Normalize independently along the final dimension.
    """

    total_mass = tensor.sum(
        dim=dim,
        keepdim=True
    )

    if torch.any(total_mass <= 0).item():
        raise ValueError(
            "Cannot normalize a zero-mass distribution."
        )

    return tensor / total_mass


# ============================================================
# 4. CORE JENSEN-SHANNON DIVERGENCE
# ============================================================

def _jsd_from_normalized(
    p_tensor: torch.Tensor,
    q_tensor: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """
    Calculate symmetric Jensen-Shannon Divergence.

    M = 0.5 * (P + Q)

    JSD(P || Q) =
        0.5 * KL(P || M)
        + 0.5 * KL(Q || M)

    Natural logarithms produce results in nats.
    """

    # Midpoint probability distribution.
    midpoint = 0.5 * (
        p_tensor + q_tensor
    )

    # Numerically protected logarithms.
    log_p = torch.log(
        p_tensor.clamp_min(eps)
    )

    log_q = torch.log(
        q_tensor.clamp_min(eps)
    )

    log_midpoint = torch.log(
        midpoint.clamp_min(eps)
    )

    # KL(P || M)
    kl_p_midpoint = torch.sum(
        p_tensor * (log_p - log_midpoint),
        dim=-1
    )

    # KL(Q || M)
    kl_q_midpoint = torch.sum(
        q_tensor * (log_q - log_midpoint),
        dim=-1
    )

    # Symmetric JSD.
    jsd = 0.5 * (
        kl_p_midpoint + kl_q_midpoint
    )

    # Theoretical range: [0, ln(2)].
    jsd = torch.clamp(
        jsd,
        min=0.0,
        max=0.6931471805599453
    )

    return jsd


# ============================================================
# 5. PUBLIC JSD CALCULATOR
# ============================================================

def calculate_tensor_jsd(
    p_tensor: torch.Tensor,
    q_tensor: torch.Tensor,
    reduction: str = "global",
    head_index: Optional[int] = None,
    eps: float = EPSILON,
) -> torch.Tensor:
    """
    Calculate Jensen-Shannon Divergence between two
    attention tensors.

    Parameters
    ----------
    p_tensor:
        First attention tensor.

    q_tensor:
        Second attention tensor.

    reduction:
        "global":
            Treat the complete tensor as one distribution.
            Returns one scalar.

        "mean_heads":
            Normalize each head independently.
            Returns mean JSD across batch and heads.

        "per_head":
            Returns JSD for every batch/head pair.

    head_index:
        Optional attention-head index to isolate.

    eps:
        Numerical stability constant.

    Returns
    -------
    torch.Tensor
        JSD scalar or per-head tensor.
    """

    if not isinstance(eps, (float, int)) or eps <= 0:
        raise ValueError(
            "eps must be a positive number."
        )

    if reduction not in VALID_REDUCTIONS:
        raise ValueError(
            f"Invalid reduction: {reduction}"
        )

    p_tensor, q_tensor = _prepare_tensors(
        p_tensor,
        q_tensor
    )

    # --------------------------------------------------------
    # Individual head selection
    # --------------------------------------------------------

    if head_index is not None:

        if p_tensor.ndim != 4:
            raise ValueError(
                "Head selection requires a 4D tensor."
            )

        num_heads = p_tensor.shape[1]

        if not 0 <= head_index < num_heads:
            raise IndexError(
                f"Invalid head index {head_index}. "
                f"Valid range: 0 to {num_heads - 1}."
            )

        p_selected = p_tensor[:, head_index, :, :]
        q_selected = q_tensor[:, head_index, :, :]

        p_flat = p_selected.reshape(-1)
        q_flat = q_selected.reshape(-1)

        p_normalized = _normalize_distribution(p_flat)
        q_normalized = _normalize_distribution(q_flat)

        return _jsd_from_normalized(
            p_normalized,
            q_normalized,
            float(eps)
        )

    # --------------------------------------------------------
    # Global JSD
    # --------------------------------------------------------

    if reduction == "global":

        p_flat = p_tensor.reshape(-1)
        q_flat = q_tensor.reshape(-1)

        p_normalized = _normalize_distribution(p_flat)
        q_normalized = _normalize_distribution(q_flat)

        return _jsd_from_normalized(
            p_normalized,
            q_normalized,
            float(eps)
        )

    # --------------------------------------------------------
    # Per-head JSD
    # --------------------------------------------------------

    if p_tensor.ndim != 4:
        raise ValueError(
            "Head-based reductions require a 4D tensor: "
            "(batch, heads, queries, keys)."
        )

    batch_size, num_heads = p_tensor.shape[:2]

    # Flatten query and key dimensions.
    p_flat = p_tensor.reshape(
        batch_size,
        num_heads,
        -1
    )

    q_flat = q_tensor.reshape(
        batch_size,
        num_heads,
        -1
    )

    # Normalize each head independently.
    p_normalized = _normalize_distribution(
        p_flat,
        dim=-1
    )

    q_normalized = _normalize_distribution(
        q_flat,
        dim=-1
    )

    per_head_jsd = _jsd_from_normalized(
        p_normalized,
        q_normalized,
        float(eps)
    )

    if reduction == "per_head":
        return per_head_jsd

    return per_head_jsd.mean()


# ============================================================
# 6. SYNTHETIC BLIP SELF-TEST
# ============================================================

def run_self_test() -> None:
    """
    Generate synthetic attention tensors matching
    the BLIP vision encoder attention profile.

    Tests global, mean-head, per-head, and isolated-head JSD.
    """

    print("\n" + "=" * 65)
    print("DECEPTICON-X v0.2.0")
    print("MODULE 2.2: TENSOR-LEVEL JSD VERIFICATION")
    print("=" * 65)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"[Decepticon-X] Device: {device}")

    torch.manual_seed(42)

    if device.type == "cuda":
        torch.cuda.manual_seed_all(42)

    # --------------------------------------------------------
    # Generate BLIP-shaped tensors
    # --------------------------------------------------------

    print("\n[1/5] Generating synthetic tensors...")

    clean_mock_tensor = torch.rand(
        1, 12, 577, 577,
        device=device
    )

    noise = torch.randn_like(
        clean_mock_tensor
    ) * 0.05

    perturbed_mock_tensor = torch.clamp(
        clean_mock_tensor + noise,
        min=0.0
    )

    print(
        f"[Decepticon-X] Shape: "
        f"{tuple(clean_mock_tensor.shape)}"
    )

    # --------------------------------------------------------
    # Global JSD
    # --------------------------------------------------------

    print("\n[2/5] Calculating global JSD...")

    global_jsd = calculate_tensor_jsd(
        clean_mock_tensor,
        perturbed_mock_tensor,
        reduction="global"
    )

    # --------------------------------------------------------
    # Mean head JSD
    # --------------------------------------------------------

    print("\n[3/5] Calculating mean head JSD...")

    mean_head_jsd = calculate_tensor_jsd(
        clean_mock_tensor,
        perturbed_mock_tensor,
        reduction="mean_heads"
    )

    # --------------------------------------------------------
    # Individual head JSD
    # --------------------------------------------------------

    print("\n[4/5] Calculating individual head JSD...")

    per_head_jsd = calculate_tensor_jsd(
        clean_mock_tensor,
        perturbed_mock_tensor,
        reduction="per_head"
    )

    # Isolated attention head 11.
    isolated_head_jsd = calculate_tensor_jsd(
        clean_mock_tensor,
        perturbed_mock_tensor,
        head_index=11
    )

    # --------------------------------------------------------
    # Numerical stability verification
    # --------------------------------------------------------

    print("\n[5/5] Checking numerical stability...")

    results = {
        "Global JSD": global_jsd,
        "Mean Head JSD": mean_head_jsd,
        "Per-Head JSD": per_head_jsd,
        "Isolated Head JSD": isolated_head_jsd,
    }

    for name, value in results.items():

        if not torch.isfinite(value).all().item():
            raise RuntimeError(
                f"{name} produced NaN or infinity."
            )

    print("\n" + "-" * 65)
    print("JSD RESULTS")
    print("-" * 65)

    print(
        f"Global JSD: "
        f"{global_jsd.item():.10f} nats"
    )

    print(
        f"Mean Head JSD: "
        f"{mean_head_jsd.item():.10f} nats"
    )

    print(
        f"Per-Head JSD shape: "
        f"{tuple(per_head_jsd.shape)}"
    )

    print(
        f"Head 11 JSD: "
        f"{isolated_head_jsd.mean().item():.10f} nats"
    )

    print("-" * 65)
    print("[Decepticon-X] All outputs are finite.")
    print("[Decepticon-X] No NaN or infinity detected.")
    print("[Decepticon-X] MODULE 2.2 SELF-TEST PASSED.")
    print("=" * 65)


# ============================================================
# 7. ENTRY POINT
# ============================================================

if __name__ == "__main__":
    run_self_test()
