# DECEPTICON-X
## Master Research and Experimental Log

**Project:** Decepticon-X  
**Current Version:** v0.2.0  
**Research Area:** Vision-Language Model Robustness, Attention Dynamics, and Inference-Time Interventions  
**Primary Model:** `Salesforce/blip-vqa-base`  
**Framework:** PyTorch and Hugging Face Transformers  
**Execution Environment:** Local Windows workstation with NVIDIA GeForce RTX 4050 Laptop GPU (6 GB VRAM)  
**Document Type:** Technical Research Log and Experimental Report

---

# Abstract

Decepticon-X investigates the relationship between visual perturbations, internal attention distributions, and generated responses in vision-language models (VLMs).

The project initially established a baseline experimental framework in v0.1.0, including model inference, image perturbation, attention extraction, divergence analysis, visualization, and an inference-time attention intervention.

Version 0.2.0 advances this work through an automated batch-evaluation pipeline. The updated implementation integrates dataset curation, tensor-level Jensen-Shannon Divergence (JSD) calculation, live attention capture, temporary Layer-11 forward-method intervention, sequential inference, and streaming CSV logging.

The v0.2.0 evaluation processed three benchmark images under three experimental conditions, producing nine inference records. Layer-11 attention divergence decreased under temperature scaling for all three images. The mean relative reduction across the three samples was approximately **3.46%**.

The complete batch execution finished in **9.911 seconds** on an NVIDIA GeForce RTX 4050 Laptop GPU with 6 GB VRAM.

These results demonstrate successful execution of the experimental pipeline and provide preliminary evidence that pre-softmax attention temperature scaling can reduce measured attention divergence in the tested configuration. They do not establish generalized robustness, statistically significant improvement, or a resolution of semantic inconsistency.

---

# 1. Research Objectives

Decepticon-X investigates the following central question:

> How do visual perturbations influence internal attention distributions in vision-language models, and can inference-time attention interventions reduce the resulting divergence while preserving semantic consistency?

The research focuses on four related objectives:

1. Measure the effects of controlled image perturbations on visual attention distributions.
2. Quantify attention divergence between clean and perturbed inputs.
3. Investigate whether modifying attention logits before softmax changes the resulting attention distribution.
4. Evaluate the intervention through repeatable, automated experiments while monitoring inference latency and computational constraints.

The project distinguishes between internal attention stability and external response reliability. These are related measurements, but they are not interchangeable.

---

# 2. Experimental Environment

## 2.1 Hardware

| Component | Specification |
|---|---|
| GPU | NVIDIA GeForce RTX 4050 Laptop GPU |
| GPU VRAM | 6 GB |
| Framework | PyTorch |
| CUDA build | 12.8 |
| PyTorch version | 2.11.0+cu128 |
| Python version | 3.12.10 |
| Transformers version | 5.27.0 |

The experiments were executed locally under a constrained 6 GB GPU-memory environment.

The implementation uses sequential image processing, CPU-side attention tensor storage, explicit hook removal, model cleanup, and CUDA cache clearing to limit unnecessary memory retention.

Peak GPU memory utilization was not independently recorded in the v0.2.0 benchmark.

## 2.2 Vision-Language Model

**Model:** `Salesforce/blip-vqa-base`

The model was loaded through the Hugging Face Transformers implementation of BLIP Visual Question Answering.

The evaluated vision encoder contains 12 transformer layers.

The attention tensor captured at the selected layer has the expected shape:

```python
(1, 12, 577, 577)
```

This represents:

- Batch size: 1
- Attention heads: 12
- Query positions: 577
- Key positions: 577

The 577 positions correspond to the class token and 576 image-patch tokens in the evaluated vision representation.

---

# 3. Version 0.1.0: Historical Experimental Baseline

Version 0.1.0 established the initial research and implementation foundation.

Its findings are retained here as historical results rather than being treated as equivalent to the expanded v0.2.0 experiment.

## 3.1 Module 1: Model Initialization and Inference

The initial implementation introduced:

- BLIP VQA model loading.
- Processor initialization.
- Image loading and RGB conversion.
- Device selection between CUDA and CPU.
- Greedy text generation.
- Inference execution under `torch.inference_mode()`.
- Model unloading and memory cleanup.

The principal implementation was:

```text
models/vlm_loader.py
```

The inference interface was implemented through the `DecepticonVLM` class.

## 3.2 Module 2: Image Perturbation and Robustness Diagnostics

The initial robustness experiments included:

- Gaussian noise.
- Image blur.
- Brightness transformations.
- JPEG compression.
- Repeatability checks.
- PSNR and SSIM measurements.
- Gradient diagnostics.
- Feature-consistency analysis.

A separate ResNet-18 FGSM experiment was also conducted.

**Important methodological limitation:** The ResNet-18 adversarial experiment was separate from the BLIP VQA evaluation. It does not establish that BLIP was successfully attacked or that the same behavior transfers between the two models.

The initial image evaluation used a small sample and was exploratory.

## 3.3 Module 3: Attention Extraction and Divergence Analysis

The attention extraction implementation captured vision-encoder attention distributions for clean and Gaussian-perturbed images.

The experiment evaluated 12 attention layers, with tensors of shape:

```python
(1, 12, 577, 577)
```

The original comparison used Jensen-Shannon Divergence and directional Kullback-Leibler Divergence.

### Historical result

For the evaluated image and question:

- Clean generated answer: `big storm`
- Perturbed generated answer: `big storm`
- The generated answer remained unchanged.
- Layer 11 exhibited the largest measured JSD.

| Layer | JSD |
|---|---:|
| Layer 9 | 0.10359920 |
| Layer 10 | 0.11530920 |
| Layer 11 | 0.15221167 |

Layer 11 was consequently selected for further investigation.

The attention visualization implementation also generated class-token-to-patch attention maps and a differential visualization.

These visualizations were exploratory. Attention weights were not treated as causal explanations of model behavior.

## 3.4 Module 4: Initial Attention Intervention

The initial intervention implemented an inference-time temperature adjustment to attention probabilities.

The historical evaluation included Layer-11-only and Layers-10-and-11 configurations.

Reported results included:

| Configuration | Clean answer | Perturbed answer | Measured JSD |
|---|---|---|---:|
| Baseline | big storm | big storm | 0.15221167 |
| Layer 11 intervention | big storm | computer is running | 0.12870748 |
| Layers 10 and 11 intervention | big storm | big storm | 0.13286123 |

The Layer-11-only result represented an approximately 15.44% reduction relative to the reported baseline JSD, but the generated answer changed.

The two-layer intervention represented an approximately 12.71% reduction, with the answer remaining unchanged.

### Historical final benchmark

A separate V1 benchmark reported:

| Condition | Generated answer | JSD |
|---|---|---:|
| Clean baseline | big storm | 0 |
| Perturbed, no defense | big storm | 0.15221167 |
| Perturbed, Layer-11 intervention | computer is running | 0.14726003 |
| Clean with Layer-11 intervention | big storm | 0.00962619 |

The perturbed intervention result represented approximately 3.25% lower JSD than the perturbed baseline, while the generated answer changed.

### V1 measurement discrepancy

The initial intervention analysis and the final benchmark did not report identical JSD reductions:

- Initial Layer-11-only result: approximately 15.44%.
- Separate final benchmark result: approximately 3.25%.

These results must remain separate because the measurement outputs differed. They should not be pooled or represented as a single validated effect.

The V1 findings motivated the move toward more explicit tensor-level measurements and an automated evaluation loop in v0.2.0.

---

# 4. Version 0.2.0: Automated Experimental Architecture

Version 0.2.0 introduces a unified experimental pipeline designed to evaluate multiple images sequentially under consistent experimental conditions.

The updated architecture consists of three computational modules integrated through a master evaluation script.

## 4.1 Module 2.1: Dataset Curation and Batch Initialization

**Implementation:**

```text
experiments/run_batch_evaluation.py
```

The dataset initialization stage:

1. Locates the benchmark image directory.
2. Discovers supported image formats.
3. Validates candidate images.
4. Processes up to 50 images.
5. Generates a synthetic fallback image if no valid benchmark image is available.
6. Initializes three evaluation configurations for every accepted image.

The three configurations are:

1. Clean Baseline.
2. Perturbed (No Defense).
3. Perturbed (With Layer-11 Defense).

### Actual dataset initialization

Three valid images were discovered and accepted.

The resulting batch contained:

| Metric | Value |
|---|---:|
| Valid benchmark images | 3 |
| Configurations per image | 3 |
| Expected evaluation records | 9 |
| Actual evaluation records | 9 |

The synthetic fallback was not required for this execution.

## 4.2 Module 2.2: Tensor-Level Jensen-Shannon Divergence

**Implementation:**

```text
experiments/tensor_jsd.py
```

The new calculator implements tensor-level JSD measurement.

For probability distributions \(P\) and \(Q\), the Jensen-Shannon Divergence is:

\[
M=\frac{1}{2}(P+Q)
\]

\[
JSD(P,Q)=
\frac{1}{2}D_{KL}(P\parallel M)
+
\frac{1}{2}D_{KL}(Q\parallel M)
\]

The implementation supports:

- Global divergence.
- Mean per-head divergence.
- Per-head divergence.
- Individual head selection.

The numerical implementation validates tensor shape, device, data type, finite values, and nonnegative probability mass.

Half-precision inputs are promoted to float32 for calculation.

### Synthetic self-test

The module was tested using synthetic attention tensors of shape:

```python
(1, 12, 577, 577)
```

The self-test verified finite outputs for global, mean-head, per-head, and individual-head calculations.

This established numerical execution of the calculator, not empirical robustness of the model.

## 4.3 Module 2.3: Live Forward Hooks and Attention Intervention

**Implementation:**

```text
experiments/live_attention_hooks.py
```

The v0.2.0 implementation directly targets the final vision-encoder attention layer:

```python
model.vision_model.encoder.layers[11].self_attn
```

The target is resolved from the loaded model instance.

### Passive attention capture

A forward hook captures the second element of the attention module's output tuple.

This element contains the calculated attention probabilities.

The captured tensor is detached, copied to CPU memory, and validated against the expected shape:

```python
(1, 12, 577, 577)
```

The hook is removed after the corresponding evaluation.

### Pre-softmax temperature intervention

Unlike the historical V1 intervention, v0.2.0 modifies the attention scores before the softmax operation.

The intervention temporarily replaces the target attention module's forward method.

The relevant operation is:

\[
S = QK^T
\]

\[
S_{\text{scaled}} = S \cdot \text{scale}
\]

\[
S_{\text{temperature}} =
\frac{S_{\text{scaled}}}{T}
\]

\[
A = \operatorname{softmax}
(S_{\text{temperature}})
\]

The configured temperature is:

\[
T=1.2
\]

The temperature division occurs after the model's attention scaling factor and before softmax.

The intervention therefore changes the distribution generated from the raw attention scores, rather than applying temperature scaling to already-normalized attention probabilities.

The modified forward method preserves the original module's attention computation structure, including:

- Query, key, and value projection.
- Attention-score calculation.
- Model scaling factor.
- Softmax.
- Attention dropout.
- Context multiplication.
- Output projection.

The intervention is enabled only for:

**Perturbed (With Layer-11 Defense)**

The clean baseline and perturbed no-defense conditions use the original forward method.

### Restoration and cleanup

After intervention:

- The original forward method is restored.
- Registered hooks are removed.
- Captured tensors are released when no longer required.
- CUDA cache cleanup is performed.
- The model is unloaded after the batch.

This makes the intervention temporary and limited to the intended evaluation condition.

---

# 5. Module 2.4: Master Batch Evaluation

**Master implementation:**

```text
experiments/run_batch_evaluation.py
```

The master loop integrates dataset curation, model inference, attention capture, intervention, JSD calculation, latency measurement, and streaming CSV logging.

## 5.1 Evaluation protocol

Each benchmark image is processed under three conditions.

| Condition | Input | Intervention |
|---|---|---|
| Clean Baseline | Original image | Disabled |
| Perturbed (No Defense) | Gaussian-perturbed image | Disabled |
| Perturbed (With Layer-11 Defense) | Gaussian-perturbed image | Enabled |

The configured Gaussian perturbation uses a standard deviation of 8 intensity levels in the 8-bit image representation.

The evaluation question is:

```text
What is in this image?
```

The same model instance is reused throughout the sequential batch.

## 5.2 JSD comparison

For each image, the clean attention tensor is retained as the reference.

The perturbed baseline and intervention attention tensors are compared against that clean reference.

The clean baseline has a JSD of zero by construction because it is compared against itself.

The primary reported comparison is:

\[
JSD_{\text{baseline}} =
JSD(A_{\text{clean}}, A_{\text{perturbed}})
\]

\[
JSD_{\text{defense}} =
JSD(A_{\text{clean}}, A_{\text{intervention}})
\]

The relative reduction is:

\[
R =
\frac{
JSD_{\text{baseline}}-JSD_{\text{defense}}
}{
JSD_{\text{baseline}}
}
\times 100
\]

The implementation calculates mean-head JSD for the selected Layer-11 attention tensor.

Each head is evaluated as an independently normalized distribution, and the resulting divergences are averaged.

---

# 6. Version 0.2.0: Experimental Results

## 6.1 Per-image attention divergence

The automated evaluation completed all three configurations for each of the three benchmark images.

| Benchmark | No-Defense JSD | Defense JSD | Relative Reduction |
|---|---:|---:|---:|
| Image 1 | 0.1091911495 | 0.1057824790 | 3.12% |
| Image 2 | 0.1458217353 | 0.1425201893 | 2.26% |
| Image 3 | 0.2783678472 | 0.2644113004 | 5.01% |

The mean relative reduction across the three images is:

\[
\bar{R} =
\frac{3.12+2.26+5.01}{3}
\]

\[
\boxed{\bar{R}\approx 3.46\%}
\]

All three evaluated images showed lower measured Layer-11 attention divergence under the temperature intervention.

This is a preliminary result from the evaluated sample, not a population-level estimate.

## 6.2 Generated answer consistency

The generated responses were:

| Image | Clean Baseline | Perturbed, No Defense | Perturbed, With Defense |
|---|---|---|---|
| Image 1 | website | website | website |
| Image 2 | website | website | website |
| Image 3 | man | man | man |

The generated answer remained unchanged across the three conditions for each evaluated image.

This observation is useful but limited. It does not establish that the answers were correct, that the model is robust to other perturbations, or that semantic consistency is guaranteed.

No independent human reference-answer evaluation was conducted as part of this batch.

## 6.3 Latency measurements

The individual inference latencies recorded by the master loop were:

| Image | Clean Baseline (ms) | Perturbed, No Defense (ms) | Perturbed, With Defense (ms) |
|---|---:|---:|---:|
| Image 1 | 557.1594 | 96.4849 | 97.8150 |
| Image 2 | 98.0508 | 107.2388 | 85.4151 |
| Image 3 | 74.2106 | 83.9796 | 73.0116 |

The first clean inference took substantially longer than subsequent passes. This is consistent with a possible first-pass initialization or warm-up effect, but the benchmark did not independently isolate its cause.

Consequently, the first measurement should not be treated as representative steady-state latency.

The latency measurements cover model inference with attention capture and the relevant intervention. CSV writing and JSD calculation are outside the individual inference timing interval.

## 6.4 Total execution profile

The complete automated batch execution reported:

| Execution Metric | Result |
|---|---:|
| Benchmark images | 3 |
| Conditions per image | 3 |
| Total inference passes | 9 |
| Expected CSV records | 9 |
| Successfully logged CSV records | 9 |
| Total execution time | 9.9110 seconds |
| GPU | NVIDIA GeForce RTX 4050 Laptop GPU |
| GPU VRAM capacity | 6 GB |
| CUDA available | Yes |

The total runtime represents the master execution interval reported by the script. It includes more than the sum of the individual inference latency measurements, including pipeline initialization and other batch-level operations.

The successful run confirms that the pipeline completed the nine configured inference passes under the local 6 GB VRAM hardware constraint.

It does not establish a maximum supported batch size, peak VRAM usage, or performance on other GPU architectures.

---

# 7. Streaming CSV Logging

The master evaluation writes results to:

```text
experiments/v020_global_metrics.csv
```

The CSV schema is:

```csv
Image_Filename,Configuration,Layer_11_JSD,Latency_ms,Generated_Answer
```

Each completed configuration is written and flushed immediately.

The final execution verified:

- CSV initialization.
- Header creation.
- Nine successful data records.
- Per-record streaming commits.
- Successful file closure.
- Final output-file existence.

The CSV is the machine-readable record of the v0.2.0 batch evaluation.

Benchmark images are not required to be included in the public repository. Researchers reproducing the experiment should provide their own images and document the dataset used.

---

# 8. Semantic Dilution Paradox: Research Hypothesis and Interpretation

The project uses the working term **Semantic Dilution Paradox** to describe a proposed relationship between internal attention stabilization and external semantic consistency.

The working hypothesis is:

> Reducing internal attention divergence in a vision-language model does not necessarily guarantee preservation of the semantic content of its generated response.

The historical V1 experiments motivated this question because some interventions reduced measured attention divergence while generated answers changed.

The v0.2.0 implementation investigates the same general question using a more direct intervention on attention scores before softmax.

## 8.1 What the new intervention establishes

The pre-softmax monkey-patching strategy demonstrates that the selected attention distribution can be modified at inference time by changing the attention logits before normalization.

In the three-image evaluation:

- Layer-11 JSD decreased in all three samples.
- Mean relative JSD reduction was approximately 3.46%.
- Generated responses remained unchanged across the three conditions for each image.

These results establish that the intervention executed as intended in the tested model configuration and that it produced measurable changes in attention divergence.

## 8.2 What remains unresolved

The Semantic Dilution Paradox has not been resolved by these experiments.

The v0.2.0 results do not demonstrate that the intervention eliminates semantic inconsistency or that reduced attention divergence necessarily improves semantic reliability.

The three evaluated images produced unchanged answers across conditions, but answer correctness was not independently assessed.

A larger evaluation is required to determine whether the relationship between attention divergence and response consistency is systematic, incidental, or dependent on the input and intervention configuration.

The term should therefore be treated as a proposed research concept rather than an established scientific paradox or universally validated phenomenon.

---

# 9. Limitations

The v0.2.0 results must be interpreted within the following limitations.

## 9.1 Small benchmark sample

Only three images were evaluated.

This is insufficient to establish generalization across image categories, visual scenes, or real-world distributions.

## 9.2 Limited question diversity

The same question was used for all three images:

```text
What is in this image?
```

The results do not establish behavior across different question types or reasoning tasks.

## 9.3 Limited perturbation diversity

The current batch used one configured Gaussian perturbation procedure.

Other perturbation types, intensities, and random seeds remain to be evaluated.

## 9.4 No repeated-trial statistical analysis

The nine inference passes represent three conditions across three images.

They are not nine independent benchmark samples.

No confidence intervals, hypothesis tests, or population-level significance estimates were calculated.

## 9.5 No independent answer verification

Generated responses were recorded, but they were not compared against independently established human reference answers.

Unchanged responses cannot automatically be interpreted as correct responses.

## 9.6 No peak VRAM measurement

The execution environment had 6 GB GPU VRAM, and the complete batch ran successfully.

However, peak allocated and reserved GPU memory were not recorded.

## 9.7 Model and implementation specificity

The intervention was implemented against the installed BLIP attention module and its observed forward-pass implementation.

The current results do not establish compatibility or equivalent behavior across other models, Transformers versions, or attention implementations.

---

# 10. Reproducibility and Repository Structure

The primary v0.2.0 implementation files are:

```text
experiments/
├── tensor_jsd.py
├── live_attention_hooks.py
├── run_batch_evaluation.py
└── v020_global_metrics.csv
```

The model loader remains in:

```text
models/vlm_loader.py
```

The historical V1 scripts are retained as the baseline implementation.

The benchmark images are local experimental inputs and are not required to be committed to the public repository.

The batch script expects the benchmark directory:

```text
examples/benchmark_images/
```

If no valid images are available, the implementation uses its synthetic fallback behavior. Researchers should supply their own images when reproducing the benchmark with real-world inputs.

## 10.1 Execution command

From the project root:

```powershell
.\.venv\Scripts\python.exe -m experiments.run_batch_evaluation
```

The resulting metrics are written to:

```text
experiments/v020_global_metrics.csv
```

The model weights must be available through the Hugging Face loading mechanism, and the installed Python dependencies must be compatible with the implementation.

---

# 11. Research Conclusions

Version 0.2.0 represents an engineering and experimental progression from isolated model evaluations to an integrated batch-evaluation pipeline.

The current implementation successfully combines:

- Dataset discovery and validation.
- Tensor-level JSD calculation.
- Live Layer-11 attention capture.
- Pre-softmax temperature intervention.
- Sequential evaluation across multiple images.
- Inference latency measurement.
- Streaming CSV persistence.
- Hook removal and forward-method restoration.
- Explicit model and CUDA cleanup.

The three-image experiment produced a mean relative Layer-11 JSD reduction of approximately **3.46%**, with lower measured divergence in all three samples.

Generated responses remained unchanged across the three evaluated conditions for each image.

The complete nine-pass execution finished in **9.911 seconds** on the local NVIDIA RTX 4050 Laptop GPU with 6 GB VRAM.

These results support the technical feasibility of the current experimental pipeline and justify further investigation of inference-time attention interventions.

They do not establish a general VLM robustness improvement, statistically significant performance gain, or resolution of the proposed Semantic Dilution Paradox.

---

# 12. Proposed Future Experimental Work

The next research phase should prioritize validation rather than increasing the complexity of the intervention.

Recommended experiments include:

1. Expand the benchmark to a substantially larger and more diverse image dataset.
2. Evaluate multiple question categories per image.
3. Repeat perturbation experiments across multiple random seeds.
4. Record peak GPU memory allocation and reservation.
5. Compare clean-answer accuracy against human-verified reference answers.
6. Evaluate whether JSD reductions correlate with answer correctness and semantic consistency.
7. Calculate confidence intervals and conduct paired statistical comparisons.
8. Investigate sensitivity to different temperature values.
9. Test compatibility with additional VLM architectures.
10. Document all model versions, software dependencies, datasets, and random seeds.

The central scientific objective remains understanding whether internal attention stability is a reliable indicator of semantic consistency in vision-language systems.

---

# 13. Final Experimental Status

| Component | Version | Status |
|---|---|---|
| Model loading and inference | v0.1.0 | Implemented |
| Image perturbation diagnostics | v0.1.0 | Implemented |
| Attention extraction | v0.1.0 | Executed |
| Attention divergence analysis | v0.1.0 | Executed |
| Initial attention intervention | v0.1.0 | Executed |
| Dataset curation | v0.2.0 | Passed |
| Tensor-level JSD calculator | v0.2.0 | Self-test passed |
| Live attention hooks | v0.2.0 | Self-test passed |
| Pre-softmax Layer-11 intervention | v0.2.0 | Executed |
| Master batch evaluation | v0.2.0 | Executed |
| Streaming CSV logging | v0.2.0 | Verified |
| Nine-pass batch completion | v0.2.0 | Successful |

**Final recorded execution:**

```text
Images scheduled:          3
Configurations per image:  3
Expected CSV rows:         9
Successfully logged rows:  9
Total execution time:      9.9110 seconds

DECEPTICON-X v0.2.0 | MODULE 2.4 COMPLETED
MASTER BATCH EXECUTION FINISHED
STREAMING CSV LOGGING VERIFIED
```

---

## Research Statement

Decepticon-X is an independent experimental research project investigating attention dynamics and inference-time interventions in vision-language models.

Version 0.2.0 establishes an automated experimental foundation for studying the relationship between internal attention divergence and generated semantic responses.

The current findings are preliminary and are presented for technical review, replication, and further scientific investigation.

**End of Report**