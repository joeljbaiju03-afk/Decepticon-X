# DECEPTICON-X | MODULE 02 FINAL RESEARCH REPORT

Generated: 2026-12-09T21:38:57

## 1. Research scope

Module 02 evaluates image robustness using controlled image corruptions, representation diagnostics, and a separate ImageNet-pretrained ResNet-18 FGSM benchmark.

The original targeted hallucination and safety-bypass objectives were not implemented.

## 2. Experimental environment

- Operating system: Windows
- Hardware: NVIDIA GeForce RTX 4050 Laptop GPU, 6 GB VRAM
- PyTorch: 2.11.0+cu128
- Transformers: 5.27.0
- BLIP model: Salesforce/blip-vqa-base
- FGSM benchmark: ResNet-18, ImageNet-1K pretrained weights

## 3. BLIP corruption experiment

- Inference records: 54
- Images: 3
- Questions per image: 3

The initial experiment found answer-string changes under Gaussian noise. Blur, brightness reduction and JPEG compression did not change answers in that initial sample.

These comparisons measure exact answer-string consistency, not factual accuracy.

## 4. Visual similarity

| Condition | PSNR (dB) | SSIM |
|---|---:|---:|
| baseline | inf | 1.00000 |
| gaussian_noise_4_255 | 36.476 | 0.83958 |
| gaussian_noise_8_255 | 30.715 | 0.60183 |
| gaussian_blur | 33.944 | 0.98458 |
| brightness_reduced | 19.406 | 0.96893 |
| jpeg_quality_50 | 35.900 | 0.97634 |

PSNR and SSIM describe image differences, not semantic correctness or model accuracy.

## 5. Repeatability experiment

- Records: 90
- Images: 3
- Random seeds: 5

Repeated Gaussian noise produced image- and question-dependent answer changes. These remain string changes rather than verified factual errors.

## 6. Vision encoder gradient diagnostics

- Diagnostic records: 9
- Images: 3
- Gradient propagation: verified in the recorded experiments

The diagnostic differentiated a mean-squared vision activation statistic. It did not calculate gradients of generated answers.

## 7. FGSM benchmark

- Classifier: ImageNet-pretrained ResNet-18
- Benchmark images: 3
- Perturbation budgets: 1/255, 2/255, 4/255, 8/255
- Method: non-targeted FGSM
- Labels: clean predictions used as pseudo-labels

| Budget | FGSM changed predictions | Random control changes |
|---|---:|---:|
| 1/255 | 2/3 | 0/60 |
| 2/255 | 3/3 | 0/60 |
| 4/255 | 3/3 | 0/60 |
| 8/255 | 3/3 | 7/60 |

The FGSM benchmark changed 11 of 12 predictions. The repeated random control changed 7 of 240 predictions.

The trial counts are unequal. FGSM results used three images per budget, while random controls used 60 trials per budget. This prevents a balanced statistical comparison.

## 8. Limitations

1. Only three benchmark images were used.
2. No verified ImageNet ground-truth labels were available.
3. Clean predictions served as pseudo-labels.
4. Prediction changes do not necessarily mean incorrect predictions.
5. Exact answer matching does not establish semantic correctness.
6. The FGSM benchmark used ResNet-18, not BLIP.
7. The random-control and FGSM trial counts were unequal.
8. The gradient diagnostic used an activation statistic, not a task-level generated-answer loss.
9. Results cannot be generalized to other models or datasets.

## 9. Conclusions

The project successfully implemented a BLIP inference and defensive evaluation pipeline, image-corruption experiments, visual metrics, repeatability analysis, vision-encoder gradient diagnostics, and a separate FGSM classifier benchmark.

The experiments provide preliminary evidence of sensitivity to certain input transformations. They do not establish general VLM vulnerability or factual failure rates.

## 10. Completion status

- BLIP defensive evaluation: implemented.
- Gradient diagnostics: implemented.
- FGSM benchmark: implemented on ResNet-18.
- Random-noise controls: implemented.
- Original targeted hallucination/safety-bypass objective: not implemented.

The safe defensive scope of Module 02 is substantially complete. Further validation on a larger, labelled dataset is required before claiming general robustness findings.