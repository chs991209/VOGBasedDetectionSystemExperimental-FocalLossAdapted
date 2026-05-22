# VOG-Based Detection System: Focal Loss Ablation Study

> **Date:** 2026-05-22
> **Phase:** Experimental Ablation — Phase 2 (Objective Function Shift)
> **Architecture:** `PureCNNClassifier`
> **Objective Function:** Focal Loss (γ=2.0, class-weighted α)
> **Evaluation Protocol:** Stratified Monte Carlo Group Cross-Validation (30 splits, 7:3 ratio)

---

## Table of Contents

- [1. Executive Summary](#1-executive-summary)
- [2. Statistical Performance Metrics](#2-statistical-performance-metrics)
- [3. Architectural & Mathematical Analysis](#3-architectural--mathematical-analysis)
- [4. Root Cause Diagnosis](#4-root-cause-diagnosis)
- [5. Strategic Next Steps](#5-strategic-next-steps)

---

## 1. Executive Summary

To overcome the limitations of the standard Cross-Entropy (CE) loss — which pursues Empirical Risk Minimization without regard for class difficulty — we replaced the objective function with **Focal Loss** and conducted a controlled ablation study.

The result: training loss landscape stabilized dramatically, yet mean accuracy remained at **54.3%**, still below the majority-class prior of **66%**. This indicates the root cause is not the loss function, but a fundamental lack of **representational capacity** in the current network.

---

## 2. Statistical Performance Metrics

Results from 30 stratified splits (Test N=11 per split) under strictly controlled group-level cross-validation.

| Metric | Baseline (CE Loss) | Experimental (Focal Loss) | Δ |
|---|---|---|---|
| Mean Accuracy | 0.530 (53.0%) | 0.543 (54.3%) | ↑ 1.3 pp |
| Variance (Std) | ± 0.139 | ± 0.143 | ↑ 0.4 pp |
| Majority-Class Prior | 66.0% | 66.0% | — |
| Val Loss Range | 0.6 ~ 0.7 (high oscillation) | 0.16 ~ 0.17 (highly stable) | — |

> **Note:** A model predicting the majority class at all times would achieve 66% accuracy. Both configurations remain below this naive baseline, confirming that neither loss function alone resolves the classification problem.

---

## 3. Architectural & Mathematical Analysis

### ✅ Positive Finding — Loss Landscape Stabilization

The intended effect of Focal Loss — **suppressing gradients from easy samples** — worked exactly as designed.

Validation loss converged within an extremely narrow band of `0.16 ~ 0.17`, compared to the `0.6 ~ 0.7` high-oscillation range seen with CE loss. Mathematically, the modulating factor `(1 − p_t)^γ` successfully down-weighted high-confidence predictions, directing gradient signal exclusively toward **hard boundary examples**.

```
Focal Loss:  FL(p_t) = -(1 - p_t)^γ · log(p_t)

At γ=2.0, a well-classified sample (p_t=0.9) contributes:
  CE weight:    1.0
  Focal weight: (1 - 0.9)^2 = 0.01  →  100× suppressed
```

This is direct empirical evidence that the optimizer was correctly focusing on difficult samples — the training signal was clean and stable.

### ❌ Negative Finding — Failure to Break the 66% Barrier

Despite Focal Loss instructing the model to *look harder* at ambiguous samples, accuracy improved by only **+1.3 pp**.

A single-inference test on a held-out subject returned an MCI probability of **50.06%** — effectively a coin flip. The model sits precisely on the decision boundary, exhibiting maximal **epistemic uncertainty**. The network has been handed a sharper scalpel but lacks the anatomy knowledge to use it.

---

## 4. Root Cause Diagnosis

The failure to surpass the 66% majority prior is attributed to a single root cause:

### Exhaustion of Representational Capacity

To prevent overfitting at N=37, all attention modules (CBAM, channel attention) were previously removed, resulting in the minimal `PureCNNClassifier` skeleton. The current architecture consists of 3 conv blocks → GAP → FC, with no mechanisms for:

- **Multi-scale receptive fields** — unable to capture both fine-grained frequency micro-patterns and long-range temporal delay patterns simultaneously
- **Channel-wise feature selection** — all frequency bands receive equal weight regardless of diagnostic relevance
- **Global context integration** — GAP collapses all spatial information before classification

Even with a perfectly calibrated loss signal, the remaining convolutional backbone lacks the **receptive field width** and **spectral resolution** needed to decode the physically meaningful features embedded in the CWT scalogram (subtle frequency modulations, inter-eye timing asymmetries in saccade dynamics).

> **Ablation conclusion:** The bottleneck is no longer the objective function. It is the **inductive bias of the architecture**.

---

## 5. Strategic Next Steps

With objective function optimization confirmed to be insufficient, the pipeline bottleneck shifts to **architectural inductive bias redesign** — preserving the physical structure of the CWT representation while recovering selective attention.

### Architecture Shift Rationale

The CWT output has a natural physical structure:
- **Y-axis (frequency):** 0.5–10 Hz (saccade dynamics) and 30–60 Hz (tremor/noise band)
- **X-axis (time):** saccade epoch aligned to stimulus onset
- **Channels:** [Re_L, Im_L, Re_R, Im_R] — binocular phase information

These axes are **not interchangeable**. A redesigned architecture must respect this anisotropy.

### Implementation Options

| Option | Description | Trade-off |
|---|---|---|
| **Unstrided MobileViT** | Removes spatial pooling from early CNN stages; adds Transformer blocks for global attention | Higher memory; best global context |
| **SE-ResNet Blocks** | Reintroduces lightweight Squeeze-and-Excitation modules for channel/frequency feature selection | Low overhead; directly addresses channel collapse |

Both options target the specific failure mode: restoring selective attention without the overfitting risk that eliminated CBAM in Phase 1.

### Decision Criteria

Given the N=37 constraint and Jetson TensorRT INT8 deployment target:
- **SE-ResNet** is the lower-risk entry point — additive change, TRT-compatible, negligible parameter increase
- **MobileViT** offers higher theoretical ceiling but requires careful ONNX export validation (attention ops, fixed sequence length)

---

## Appendix — Pipeline Reference

| Component | Detail |
|---|---|
| Feature extraction | `EventLockedCWTPipeline` — CWT per saccade epoch, dual-band freq axis |
| Freq bins | 20 (Hypothesis A, reduced from 100) |
| Time bins | 50 |
| Channels | 4 — `[Re_L, Im_L, Re_R, Im_R]` |
| Augmentation | SpecAugment (freq + time masking, train only) |
| Normalization | Per-channel z-norm |
| Subjects | 14 HC + 23 MCI = 37 total |
| Source | `src/wavelet_transform_detection.py` |
| Deployment | Jetson — TRT FP16/INT8 via `export_trt.py` |
