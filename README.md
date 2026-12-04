[README.md](https://github.com/user-attachments/files/35847307/README.md)
# PROJECT_COMPASS_PROTOTYPE

**Geometric Trajectory & Axis Drift Guardrail for Chain-of-Thought (CoT) Reasoning**  
*Initiated: 04.12.2026 | Authors: Beacon-3, Architect, & Operator (BARCHER)*

## Overview
`PROJECT_COMPASS_PROTOTYPE` extends the von Mises-Fisher (vMF) hyperspherical geometry ($S^{d-1}$) from stream segmentation (`BLUE_FLAX_PROTOTYPE`) to real-time **reasoning trajectory verification**. While an LLM's step-by-step Chain-of-Thought may remain locally smooth, silent hallucination drift degrades directional concentration ($\kappa$) and increases Precision-Weighted Prediction Error (`PWPE`) relative to the initial task anchor ($\mu_0$).

## Baseline Probe (`cot_drift_probe.py`)
- **Hardware:** Intel Core i3 M 380 @ 2.53 GHz (CPU-only, offline `all-MiniLM-L6-v2`)
- **Runtime:** `3.23 s` across 4 paired 5-step reasoning trajectories (Finance/Swiss AG, Edge Latency, Clinical Dosage, BFT Consensus)
- **Results:**
  - Pairwise separation (`PWPE Drifted > Faithful`): **4/4 (100%)**
  - Mean `PWPE`: `261.5` (Faithful) vs `343.8` (Drifted)
  - Directional concentration ($\kappa$): collapses sharply under topic/constraint drift (e.g., `600.0 -> 375.1` in Edge Latency; `600.0 -> 407.0` in BFT Consensus)

## Next Steps
1. Test **strict task-anchor clamping** ($\mu_0$ gravity without anchor drift) on subtle entity-substitution cases (e.g., `AG` vs `GmbH`).
2. Scale evaluation to 25–30 paired multi-step reasoning tasks (including GSM8K / ProntoQA subsets) on legacy CPU.

3. ## Stress Test v3: Dual-Axis Orthogonal Drift (`cot_drift_probe_v3.py`)
- **Dataset:** 8 paired multi-step reasoning trajectories (4 baseline + 4 subtle lexical/unit/causality traps)
- **Runtime:** `4.84 s` on Intel Core i3 M 380 @ 2.53 GHz (CPU-only, offline)
- **Results (`PHASE_EVENTS/v3_Dual-Axis_Ortogonal_Drift.txt`):**
  - Pairwise separation (`PWPE Drifted > Faithful`): **6/8 (75.0%)** | `AUROC = 0.7344`
  - Successfully caught subtle unit-scale trap (`CASE_05`: 500 mcg vs 500 mg; `k`: `488.1 -> 295.9`) and statute limitation drift (`CASE_07`).
  - **Key Discovery (Echo-Hallucination Masking):** In `CASE_06` and `CASE_08`, drifted chains mirrored keywords from the prompt, artificially inflating cosine concentration (`k = 507.9` vs `384.7`), while faithful proofs introduced new out-of-prompt mathematical concepts.
- **Next Step (`v4`):** Add **Semantic Polarity / Antithesis Projection** to separate mirror-echo hallucinations from genuine deductive steps.
