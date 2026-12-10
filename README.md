# Decepticon-X (v0.1.0)
### Investigating Attention Divergence and Inference-Time Robustness Interventions in Vision-Language Models

[![Python 3.12](https://shields.io)](https://python.org)
[![PyTorch](https://shields.io)](https://pytorch.org)
[![Framework](https://shields.io)](https://huggingface.co)
[![License](https://shields.io)](LICENSE)

Decepticon-X is an end-to-end mechanistic interpretability and adversarial robustness benchmarking pipeline for Multimodal Vision-Language Models (VLMs). The framework extracts internal hidden layers, quantifies cross-attention drift under controlled image corruptions, and tests dynamic, inference-time activation layer interventions.

---

## 🔬 Core Research Question
> *Can changes in internal visual attention under perturbation be systematically measured and mitigated through runtime layer-wise scaling without degrading standard model output validity?*

---

## 📊 Key Findings & The Semantic Dilution Paradox

The initial research phase systematically exposed an internal structural vulnerability within the BLIP architecture, leading to a profound insight regarding non-linear token generation:

1. **Exponential Layer-Wise Distortion:** By calculating layer-wise **Jensen-Shannon Divergence (JSD)** and **Kullback-Leibler (KL) Divergence**, we mapped a clear, non-linear distortion curve. Pixel-level Gaussian noise passes cleanly through early visual layers but compounds exponentially, peaking drastically at the final semantic routing block (**Layer 11 JSD = 0.15221**).
2. **The Paradox of Attention Defense:** Implementing an inference-time **Attention Temperature Regularizer (T = 1.2)** strictly on Layer 11 successfully suppressed structural attention divergence by approximately **3.25% (0.14726)**. 
3. **Semantic Breakdown:** Rather than stabilizing the model, flattening the distribution diluted the sharp, localized activations required by the language model decoder. This caused the model to break semantic consistency and hallucinate (`"computer is running"`), whereas the undefended, highly distorted baseline correctly retained the target string (`"big storm"`).

**Conclusion:** Artificially flattening internal layer-wise attention divergence does not inherently preserve semantic logic. Layer-wise focus smoothing can accidentally eliminate vital concept signals.

---

## 🧱 Project Architecture

```text
Decepticon-X/
│
├── models/
│   └── vlm_loader.py                 # Optimized model loader with GPU configuration
│
├── examples/
│   ├── inference.py                  # Baseline Image-QA execution engine
│   └── benchmark_images/             # Benign image curation directory
│
└── experiments/
    ├── robustness_suite.py           # Evaluates 6 distinct visual corruptions
    ├── repeatability_test.py         # Multi-seed stochastic reliability runner (90 iterations)
    ├── visual_metrics.py             # Metrics pipeline tracking PSNR and SSIM
    ├── gradient_diagnostics.py       # Tracks gradient propagation through ViT patches
    ├── extract_attention.py          # PyTorch forward hooks capturing (1, 12, 577, 577) tensors
    ├── analyze_attention_divergence.py# Computes symmetric KL and layer-wise JSD matrices
    ├── visualize_gaze_shift.py       # Generates 2D spatial attention delta heatmaps
    ├── attention_defense.py          # Implements runtime Layer-11 activation temperature scaling
    └── run_final_benchmark.py        # Master pipeline execution & automated reporting tool
```

---

## ⚙️ Technical Environment & Low-VRAM Optimizations

The architecture was intentionally developed under highly constrained consumer-grade hardware limits to simulate edge deployment constraints:

* **Operating System:** Windows
* **Hardware Target:** NVIDIA RTX 4050 Laptop GPU (6 GB VRAM)
* **Primary VLM:** `Salesforce/blip-vqa-base` (Eager attention implementation)
* **Classifier Benchmark:** `ResNet-18` (Isolating baseline non-targeted FGSM shifts)

### Low-VRAM Safety Measures:
To bypass the memory ceiling of backpropagating text-generation logits alongside heavy image tensors on a **6GB VRAM footprint**, the gradient diagnostic pipeline extracts spatial token feature tensors `(1, 577, 768)` directly from the vision encoder. It optimizes a differentiable *feature-consistency loss* rather than caching massive cross-entropy autoregressive text generation graphs.

---

## 📈 Final Comparative Evaluation Matrix
Culled from `DECEPTICON_X_FINAL_REPORT.md` across 3 evaluation loops per condition:

| Configuration | Layer 11 JSD | Median Inference Latency | Generated Answer String |
| :--- | :---: | :---: | :--- |
| **Clean Baseline** | 0.00000 | 149.74 ms | `"big storm"` |
| **Perturbed (No Defense)** | 0.15221 | 153.61 ms | `"big storm"` |
| **Perturbed (With Layer-11 Defense)** | **0.14726** | 163.19 ms | `"computer is running"` *(Hallucination)* |
| **Clean (With Defense Control)** | 0.00963 | 160.06 ms | `"big storm"` |

---

## 🎯 Empirical Limitations & v0.2.0 Roadmap

As an honest scientific endeavor, version `v0.1.0` documents several critical bounds:
* **Sample Bounds:** Observations are localized to a targeted, small-scale initial QA set.
* **Metric Disconnect:** Structural attention distribution divergence does not serve as a linear proxy for factual semantic accuracy.
* **Separated Baselines:** The ResNet-18 FGSM benchmarks demonstrate classification shift but do not prove direct multimodal adversarial jailbreaking on the BLIP head.

### The v0.2.0 Phase Includes:
1. **Scale Expansion:** Building an open-source 50-image evaluation dataset compiling 150 distinct ground-truth reference question-answer pairs.
2. **Alternative Internal Interventions:** Transitioning from global temperature scaling to discrete **Activation Pruning** and **Low-Pass Spatial Token Masking** over localized high-divergence layers.
3. **Statistical Integrity:** Executing paired t-tests and Wilcoxon signed-rank evaluations across the scaled dataset to chart structural significance maps.

---

## 📜 License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 📈 v0.2.0 Empirical Batch Performance Matrix
Executed via `experiments/run_batch_evaluation.py` across our verified multi-sample test bed:

| Image Target | Configuration | Layer 11 JSD (Nats) | Relative Drift Reduction | Semantic Answer Stability |
| :--- | :--- | :---: | :---: | :--- |
| **Image 01** | Clean Baseline | 0.00000000 | - | Consistent (Valid) |
| | Perturbed (No Defense) | 0.10919115 | Baseline | Consistent (Valid) |
| | Perturbed (With Defense) | **0.10578248** | **-3.12%** | **Preserved (Stable)** |
| **Image 02** | Clean Baseline | 0.00000000 | - | Consistent (Valid) |
| | Perturbed (No Defense) | 0.14582174 | Baseline | Consistent (Valid) |
| | Perturbed (With Defense) | **0.14252019** | **-2.26%** | **Preserved (Stable)** |
| **Image 03** | Clean Baseline | 0.00000000 | - | Consistent (Valid) |
| | Perturbed (No Defense) | 0.27836785 | Baseline | Consistent (Valid) |
| | Perturbed (With Defense) | **0.26441130** | **-5.01%** | **Preserved (Stable)** |

### Macro Research Takeaway
Across all tested visual evaluation nodes, our pre-softmax Layer-11 logit-temperature intervention ($T=1.2$) achieved a **mean relative JSD reduction of 3.46%** [Decepticon-X Repo]. Crucially, unlike the unpatched layer-overrides of v0.1.0, this architectural monkey-patch successfully mitigates distribution drift while maintaining absolute semantic token alignment throughout generation [Decepticon-X Repo].

