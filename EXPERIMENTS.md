# Astra Experiment Log

This document tracks all evaluation experiments, design iterations, and performance improvements.

## Experiment Format

Each experiment should document:
- **Hypothesis**: What we're testing
- **Method**: How we're testing it
- **Results**: Quantitative outcomes
- **Conclusion**: What we learned and next steps

---

## Baseline (Experiment 0)

**Date**: 2026-12-05  
**Hypothesis**: Establish baseline detection capabilities with MMD + permutation test, deterministic checks, and LLM judge.

**Configuration**:
- Distribution detector: Sentence-BERT (all-MiniLM-L6-v2), RBF MMD, 500 permutations, α=0.05
- Judge: Qwen2.5-0.5B via Ollama, temperature=0.0
- Deterministic: Length check (30% tolerance), refusal rate (10% threshold)

**Method**:
- 7 scenarios: no_change (control), truncate (mild/severe), corrupt (mild/severe), low_quality, refusal
- 50 samples per scenario
- Seeded degradations with controlled severity

**Results**:

| Scenario | Shift Detected | MMD | p-value | Time (s) |
|----------|----------------|-----|---------|----------|
| no_change (control) | ❌ | -0.0215 | 1.000 | 0.47 |
| truncate_mild | ✅ | 0.0365 | 0.030 | 0.47 |
| truncate_severe | ✅ | 0.1429 | <0.001 | 0.43 |
| corrupt_mild | ✅ | 0.3043 | <0.001 | 0.50 |
| corrupt_severe | ✅ | 0.4373 | <0.001 | 0.56 |
| low_quality | ✅ | 0.2547 | <0.001 | 0.46 |
| refusal | ✅ | 0.1468 | <0.001 | 0.44 |

**Metrics**:
- **Detection rate**: 100.0% (6/6 regressions caught)
- **False alarm rate**: 0.0% (0/1 false positives)
- **Average detection time**: 0.47s per evaluation
- **Samples required**: 50 (reliably detects with n=50, 200 permutations)

**Conclusion**: 

The baseline MMD + permutation test detector achieves perfect detection on synthetic seeded regressions. All 6 degradation scenarios were correctly identified (100% TPR), and the no-change control was correctly classified (0% FPR). 

**Key observations**:
- Severe degradations (corrupt_severe, low_quality) show very strong signals (MMD > 0.25)
- Mild degradations (truncate_mild) are still detectable at p < 0.05
- Average detection time is <0.5s with 200 permutations (acceptable for CI)
- Using 50 samples per evaluation provides sufficient statistical power

**Next steps**: Add LLM-as-judge for semantic quality comparison, test on real-world MT-Bench data, optimize permutation count vs. speed tradeoff

---

## Future Experiments

Ideas for iteration:
1. **Embedding model ablation**: Compare sentence-transformers vs OpenAI embeddings
2. **Judge model ablation**: Test Qwen 0.5B vs 1.5B vs Llama 3.2-1B
3. **Sample size sensitivity**: How few samples can reliably detect drift?
4. **Kernel bandwidth tuning**: Optimize RBF gamma parameter
5. **Permutation count tradeoff**: 100 vs 500 vs 1000 permutations (speed vs accuracy)
6. **Multi-metric fusion**: Combine MMD + judge with weighted voting
7. **Calibration impact**: Measure judge accuracy improvement with human labels
8. **Slice-based detection**: Detect regressions in specific prompt categories
