# DECEPTICON-X: Final Benchmark Report

**Generated:** 2026-12-09T22:01:41.087066+05:30

## 1. Experiment overview

This benchmark evaluates the BLIP VQA model under clean and Gaussian-perturbed image conditions, with and without Layer 11 attention temperature scaling.

- Model: `Salesforce/blip-vqa-base`
- Device: `cuda`
- Question: `What is happening in this image?`
- Defense temperature: `1.2`
- Target layer: `Layer 11`
- Measured repetitions per condition: `3`
- Perturbation: Gaussian noise 8/255
- Latency: median inference time; model loading and warm-up excluded.

## 2. Comparative performance matrix

| Condition | Final VQA answer | Layer 11 JSD | Median latency (ms) | Semantic match |
|---|---|---:|---:|---|
| Clean Image - Baseline | big storm | 0.00000000 | 149.74 | Yes |
| Perturbed - No Defense | big storm | 0.15221167 | 153.61 | Yes |
| Perturbed + Layer 11 Defense | computer is running | 0.14726003 | 163.19 | No |
| Clean + Layer 11 Defense (Control) | big storm | 0.00962619 | 160.06 | Yes |

Semantic match means exact answer-string equality with the clean baseline answer. It is not a measure of factual accuracy.

## 3. Attention divergence analysis

- No-defense noisy JSD: `0.15221167`
- Layer 11 defense noisy JSD: `0.14726003`
- JSD reduction relative to noisy baseline: `3.25%`

The Layer 11 intervention reduced measured clean-versus-noisy attention divergence in this benchmark.

## 4. Clean-image preservation

- Clean baseline answer: `big storm`
- Clean image with defense: `big storm`
- Clean answer preserved: `True`
- Clean-defense Layer 11 JSD: `0.00962619`
- Clean-defense latency change relative to baseline: `+6.89%`

The clean-image control evaluates whether temperature scaling changes the clean-image answer and attention distribution. Exact answer preservation does not establish unchanged factual accuracy.

## 5. Semantic stability

- No-defense noisy answer matches clean baseline: `True`
- Defended noisy answer matches clean baseline: `False`

## 6. Processing latency

| Condition | Individual runs (ms) | Median (ms) | Change vs clean baseline |
|---|---|---:|---:|
| Clean Image - Baseline | 149.74, 145.69, 154.11 | 149.74 | +0.00% |
| Perturbed - No Defense | 153.61, 153.29, 155.89 | 153.61 | +2.59% |
| Perturbed + Layer 11 Defense | 162.96, 163.19, 187.73 | 163.19 | +8.98% |
| Clean + Layer 11 Defense (Control) | 160.06, 159.50, 177.67 | 160.06 | +6.89% |

## 7. Repeated-run consistency

- Clean Image - Baseline: `True`
- Perturbed - No Defense: `True`
- Perturbed + Layer 11 Defense: `True`
- Clean + Layer 11 Defense (Control): `True`

## 8. Overall assessment

**Mixed result:** The defense preserves the clean-image answer, but does not preserve the baseline answer under perturbation.

A reduction in attention divergence is not sufficient to establish a successful defense. The results must also be considered alongside answer consistency, clean-image behaviour and latency.

## 9. Limitations

- This benchmark uses one clean image and its corresponding Gaussian-perturbed image.
- It uses one VQA question.
- Exact answer-string equality is only a basic semantic-stability proxy.
- No human factual-accuracy assessment is included.
- Three repetitions provide a preliminary latency estimate, not a comprehensive performance study.
- The results do not establish generalization to other images, perturbations or VLM architectures.
- Layer 11 temperature scaling is an experimental intervention, not a trained defense.

## 10. Conclusion

This benchmark evaluates whether runtime Layer 11 attention temperature scaling reduces perturbation-associated attention divergence while preserving the clean baseline answer and maintaining reasonable inference latency.

The findings should be treated as preliminary single-image experimental evidence rather than independent validation of a general-purpose VLM defense.
