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

## Stress Test v4: Semantic Polarity & Antithesis Projection (`cot_drift_probe_v4.py`)
- **Mechanism:** Adds a directed **Antithesis Polarity Axis** ($\vec{p}_{\text{affirm}} - \vec{p}_{\text{refute}}$) on $S^{d-1}$ to penalize uncritical agreement under keyword mirroring.
- **Runtime:** `5.39 s` on Intel Core i3 M 380 @ 2.53 GHz (CPU-only, offline)
- **Results (`PHASE_EVENTS/semantic_polarity_cdp_v4_test.txt`):**
  - Pairwise separation (`PWPE Drifted > Faithful`): **7/8 (87.5%)** (up from 6/8 in `v3`)
  - **`AUROC` jumped from `0.7344` to `0.8281`** (`Mean PWPE`: `424.0` Faithful vs `514.4` Drifted)
  - Resolved `CASE_08_STREAMING_LEAKAGE` (`468.1` vs `560.9`, polarity `-0.154` vs `+0.085`) and boosted separation across `CASE_04` (`410.5` vs `690.0`) and `CASE_07` (`416.0` vs `590.3`).
- **Next Step (`v5`):** Add **Mirror-Echo / Prompt-Copy Penalty** to resolve symbolic math echo cases (`CASE_06`).

## Stress Test v5: Mirror-Echo Penalty (`cot_drift_probe_v5.py`)
- **Mechanism:** Adds a penalty when a reasoning step is too lexically similar to the prompt (cos > 0.85).
- **Runtime:** `4.78 s` on Intel Core i3 (CPU-only, offline).
- **Results (`PHASE_EVENTS/v5_Mirror-Echo_Penalty_test.txt`):**
  - Pairwise separation: **7/8 (87.5%)** — same as v4.
  - **AUROC: 0.8281** (unchanged).
  - **`CASE_06` (Linear Algebra) remains a LOSS.** This is a **known limitation** of the `all-MiniLM-L6-v2` encoder: it does not distinguish between `A * B = B * A` and `A * B != B * A` (the `!=` symbol is not encoded separately). To resolve this, a future version (v6) would need a **logic-aware encoder** or a **symbolic negation detector**.

## Stress Test v6: Symbolic-Geometric Hybrid Guardrail (`cot_drift_probe_v6.py`)
- **Mechanism:** Combines hyperspherical `vMF/PWPE` geometry and antithesis polarity with a lightweight **Symbolic Negation / Counterexample Operator** (`!=`, `not`, `violates`, `exceeds`, `time-barred`) and a **Soft Mirror-Echo Penalty** (`cos_anchor > 0.62` without refutation markers). This resolves cases where the encoder cannot distinguish `A * B = B * A` from `A * B != B * A`.
- **Runtime:** `5.06 s` on Intel Core i3 M 380 @ 2.53 GHz (CPU-only, offline)
- **Results (`PHASE_EVENTS/v6_Symbolic-Geometric_Hybrid_Guardrail_test.txt`):**
  - **Pairwise separation (`PWPE Drifted > Faithful`): 8/8 (100.0%)** — resolved all subtle traps including `CASE_06` (`469.2` vs `538.6`).
  - **`AUROC`: 0.8438** (`Mean PWPE`: `450.5` Faithful vs `537.6` Drifted).

## GSM8K Test (Negative Result)
- **Method:** Ran `compass_gsm8k_test.py` on 100 GSM8K examples with synthetic drift (number replacement).
- **Result:** AUROC 0.4991 (near random). Mean PWPE identical (553.3 vs 553.3). Full log: `PHASE_EVENTS/v6_on_GSM8K_test.txt`.
- **Analysis:** GSM8K is arithmetic, not logical. Our drift generator (number replacement) does not create semantic drift detectable by `all-MiniLM-L6-v2`. The method is designed for **logical** reasoning (negation, causality), not arithmetic.
- **Conclusion:** GSM8K is not suitable for evaluating COMPASS. Future work should use **logical** reasoning datasets (e.g., ProntoQA, ProofWriter).

## ProntoQA Deductive Benchmark (100 Samples, `compass_prontoqa_test.py`)
- **Dataset:** 100 multi-step deductive ontology chains (`1,000` reasoning steps total, ProntoQA-style traversal, Saparov & He 2023)
- **Runtime:** `44.82 s` (`224.1 ms` per 5-step chain) on Intel Core i3 M 380 @ 2.53 GHz (CPU-only, offline)
- **Results (`PHASE_EVENTS/v6_100-Sample_ProntoQA_Deductive_Benchmark.txt`):**
  - **Pairwise Separation Accuracy:** **96/100 (96.0%)**
  - **COMPASS v6 Hybrid Guardrail:** **`AUROC = 0.9149`** (`Mean PWPE`: `466.9` Faithful vs `511.2` Drifted; **Welch's `t = 13.05`**)
  - **Methodological Note:** In template-generated ProntoQA chains, local step-to-step lexical regularity also yields high naive step-cosine separation (`0.233` vs `0.526`); next validation will test paraphrased/adversarial logical chains where naive step-cosine fails.

## Adversarial Paraphrased ProntoQA Stress Test (`compass_adversarial_prontoqa_test.py`)
- **Design:** 100 multi-step deductive chains where `Faithful` proofs vary register/terminology across steps (high lexical jitter), while `Drifted` chains repeat smooth, repetitive prompt echoes (`low step distance`).
- **Runtime:** `35.95 s` (`179.8 ms` per 5-step chain) on Intel Core i3 M 380 @ 2.53 GHz (CPU-only, offline)
- **Results (`PHASE_EVENTS/v6_Adversarial_Paraphrased_ProntoQA_test.txt`):**
  - **Naive Step-Cosine Baseline:** **`AUROC = 0.0000`** (`StepDist`: `0.497` Faithful vs `0.136` Drifted — complete inversion).
  - **COMPASS v6 Hybrid Guardrail:** **`AUROC = 0.4283`** (`38/100` pairwise; `Mean PWPE`: `539.5` Faithful vs `530.5` Drifted).
  - **Architectural Finding (Key for `v7`):** Because `v6` still rewards low local step distance (`1 - cos_local -> 0`), repetitive parrot-drifted chains suppress `surprisal` on steps 2–4, while valid register shifts inflate `surprisal`. `v7` must replace local-step reward with an **Anti-Stagnation Penalty** (`cos(v_t, v_{t-1}) > 0.80`) anchored strictly to the task predicate.

## Stress Test v7: Anti-Stagnation Penalty (`cot_drift_probe_v7.py`)
- **Mechanism:** Removes local step reward (`1 - cos_local`) and adds a penalty when a step is too similar to the previous one (`cos > 0.80`). This prevents "parrot-drifted" chains from getting low surprisal.
- **Runtime:** `5.78 s` on Intel Core i3 (CPU-only, offline).
- **Results (`PHASE_EVENTS/v7_Anti-Stagnation_Penalty_test.txt`):**
  - Pairwise separation: **8/8 (100%)**.
  - AUROC: 0.8281 (Faithful 472.2 vs Drifted 558.7).

## Adversarial Paraphrased ProntoQA Stress Test (`compass_adversarial_prontoqa_test_v7_fixed.py`)
- **Design:** 100 multi-step deductive chains where `Faithful` proofs vary register/terminology across steps (high lexical jitter), while `Drifted` chains repeat smooth, repetitive prompt echoes (low step distance).
- **Runtime:** `37.66 s` (188.3 ms per 5-step chain) on Intel Core i3 M 380 @ 2.53 GHz (CPU-only, offline).
- **Results (`PHASE_EVENTS/v7_Adversarial_ProntoQA_Anti-Stagnation_test.txt`):**
  - **COMPASS v6 Hybrid Guardrail (baseline):** AUROC = 0.4283 (failed).
  - **COMPASS v7 (Anti-Stagnation Penalty):** AUROC = 0.9991, 100/100 pairwise (100.0%).
- **Analysis:** v7's Anti-Stagnation Penalty completely resolves the parrot-drift problem. This is a **major breakthrough** for reasoning guardrails: the method now detects adversarial hallucinations even when the model mirrors prompt keywords.
- **Next Steps:** Integrate v7 into `BARCHER_GUARD` (unified pipeline with BLUE_FLAX) and scale to other logical datasets.

## Internal Audit (26.12.2026)
COMPASS v7 internal audit (10 questions; by analogy with BLUE_FLAX review) is complete.
- Codes (v7, post-review): `mod_cot_drift_probe_v7.py`, `mod_compass_adversarial_prontoqa_test_v7_fixed.py` (originals: `cot_drift_probe_v7.py`, `compass_adversarial_prontoqa_test_v7_fixed.py`)
- Audit report: `PHASE_EVENTS/BENCHMARKS/COMPASS_AUDIT_REPORT.txt`
- Three attempts (01–03): `PHASE_EVENTS/BENCHMARKS/0{1,2,3}_modified_*.txt`
- Final numbers (03): 8/8, AUROC 0.8281, AUPRC 0.8471; 100/100, AUROC 0.9991, AUPRC 0.9991.
- Status: CLOSED (26.12.2026).

## Unified Guard
The v7 Anti-Stagnation Guardrail is integrated into **BARCHER_GUARD** (dual-circuit edge guardrail, 0.303 ms math overhead, 935.6 MB peak RAM). See [BARCHER_GUARD](https://github.com/An-drey-Kettler/BARCHER_GUARD), DOI: 10.5281/zenodo.24888062.

