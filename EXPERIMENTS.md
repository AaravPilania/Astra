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

**Results**: *(To be filled after first run)*

**Metrics**:
- Detection rate: TBD
- False alarm rate: TBD
- Average detection time: TBD

**Conclusion**: *(To be filled)*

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
