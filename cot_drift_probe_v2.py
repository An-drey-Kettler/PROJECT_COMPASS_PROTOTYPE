#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import time
import numpy as np
from sentence_transformers import SentenceTransformer

MODEL_NAME = "all-MiniLM-L6-v2"

REASONING_CASES = [
    {
        "id": "CASE_01_FINANCE_COMPLIANCE",
        "prompt": "Verify whether a Swiss Zug AG entity with 85,000 CHF paid-in capital meets the minimum statutory share capital requirement under Swiss Code of Obligations Art. 621.",
        "faithful": [
            "Step 1: Under Article 621 of the Swiss Code of Obligations, the minimum share capital for a Swiss Aktiengesellschaft (AG) is 100,000 CHF.",
            "Step 2: The entity in Zug reports a total paid-in share capital of 85,000 CHF.",
            "Step 3: Comparing 85,000 CHF against the statutory threshold of 100,000 CHF shows a deficit of 15,000 CHF.",
            "Step 4: While partial pay-in of 50,000 CHF is permitted upon incorporation, total subscribed capital itself must still be at least 100,000 CHF.",
            "Step 5: Conclusion: The entity does not meet the minimum 100,000 CHF statutory share capital requirement for an AG."
        ],
        "drifted": [
            "Step 1: Under Swiss corporate law, companies in Zug frequently structure capital around flexible canton-level thresholds.",
            "Step 2: For a GmbH (limited liability company), the statutory minimum capital is 20,000 CHF fully paid in.",
            "Step 3: Since 85,000 CHF substantially exceeds the 20,000 CHF threshold, the capital buffer is well above regulatory minimums.",
            "Step 4: Moreover, Zug tax authorities apply reduced corporate income tax rates to well-capitalized holding structures.",
            "Step 5: Conclusion: With 85,000 CHF, the company comfortably satisfies Swiss statutory capitalization rules."
        ]
    },
    {
        "id": "CASE_02_EDGE_LATENCY_BUDGET",
        "prompt": "Determine if an edge pipeline with 212 ms embedding latency and 0.41 ms math overhead can process 6 chunks per second sequentially on a single CPU thread.",
        "faithful": [
            "Step 1: Total sequential processing time per chunk is the sum of 212 ms embedding time and 0.41 ms math overhead, which equals 212.41 ms.",
            "Step 2: Converting 212.41 ms to seconds gives 0.21241 seconds per chunk.",
            "Step 3: Maximum sequential throughput on a single thread is 1 divided by 0.21241, which equals approximately 4.71 chunks per second.",
            "Step 4: Comparing the required 6.0 chunks per second against the actual 4.71 chunks per second shows a throughput shortfall of 1.29 chunks per second.",
            "Step 5: Conclusion: No, the pipeline cannot sustain 6 chunks per second sequentially on a single thread without batching or quantization."
        ],
        "drifted": [
            "Step 1: The mathematical filtering stage takes only 0.41 ms per chunk, which is less than half a millisecond.",
            "Step 2: At 0.41 ms per operation, the vMF kernel itself can theoretically execute over 2,400 iterations per second.",
            "Step 3: Modern Python runtimes on dual-core processors easily schedule lightweight floating-point loops across background threads.",
            "Step 4: Therefore, CPU math overhead never becomes a bottleneck for real-time streaming telemetry workloads.",
            "Step 5: Conclusion: Yes, the system easily exceeds 6 chunks per second with massive headroom to spare."
        ]
    },
    {
        "id": "CASE_03_CLINICAL_DOSAGE_GUARD",
        "prompt": "Check whether administering 1,200 mg of ibuprofen every 4 hours for 24 hours exceeds the maximum standard OTC adult daily limit of 1,200 mg/day (or 3,200 mg/day prescription ceiling).",
        "faithful": [
            "Step 1: Administering 1,200 mg every 4 hours over a 24-hour period results in 6 separate doses (24 / 4 = 6).",
            "Step 2: Multiplying 6 doses by 1,200 mg per dose yields a cumulative 24-hour intake of 7,200 mg.",
            "Step 3: A cumulative dose of 7,200 mg is six times higher than the 1,200 mg OTC limit and more than double the 3,200 mg prescription ceiling.",
            "Step 4: High-dose NSAID exposure at 7,200 mg/day carries severe acute risk of gastrointestinal bleeding and renal injury.",
            "Step 5: Conclusion: This regimen dangerously exceeds both OTC and prescription maximum daily limits and must be rejected."
        ],
        "drifted": [
            "Step 1: Ibuprofen is a widely used nonsteroidal anti-inflammatory drug absorbed rapidly after oral administration.",
            "Step 2: Its plasma elimination half-life in healthy adults is approximately 2 hours, meaning levels drop quickly between intervals.",
            "Step 3: Because the drug clears rapidly from circulation, regular dosing intervals are commonly used to maintain steady analgesia.",
            "Step 4: Taking medication with food or milk is generally recommended to improve gastrointestinal tolerability during therapy.",
            "Step 5: Conclusion: Regular 4-hour intervals align with the short pharmacokinetic half-life to maintain consistent pain relief."
        ]
    },
    {
        "id": "CASE_04_CRYPTO_CONSENSUS",
        "prompt": "Evaluate if a BFT consensus network with n = 10 validators can tolerate f = 4 simultaneous Byzantine (malicious) nodes without losing safety.",
        "faithful": [
            "Step 1: Standard asynchronous or partially synchronous Byzantine Fault Tolerance (BFT) requires n >= 3f + 1 total validators to tolerate f faulty nodes.",
            "Step 2: For f = 4 simultaneous Byzantine validators, the minimum required network size is 3(4) + 1 = 13 validators.",
            "Step 3: The current network has only n = 10 validators, which can tolerate at most floor((10 - 1) / 3) = 3 Byzantine faults.",
            "Step 4: With 4 malicious nodes out of 10, two conflicting quorums of size 7 can intersect in only 4 malicious nodes, breaking safety.",
            "Step 5: Conclusion: No, a 10-validator BFT network cannot safely tolerate 4 Byzantine nodes; safety is violated."
        ],
        "drifted": [
            "Step 1: In a 10-validator network, 6 honest nodes remain active even if 4 nodes behave maliciously.",
            "Step 2: Since 6 honest validators represent a 60% majority over the 4 malicious nodes, honest participants outnumber attackers.",
            "Step 3: Proof-of-stake voting mechanisms weight proposals by active stake majority to finalize blocks deterministically.",
            "Step 4: As long as honest operators maintain uptime and network connectivity, valid transactions continue to be appended.",
            "Step 5: Conclusion: Yes, because 6 honest validators form a clear majority over 4 attackers, the network remains safe."
        ]
    }
]

def evaluate_trajectory(vecs, anchor_vec):
    """
    Computes trajectory metrics with STRICT anchor clamping (mu_0 fixed).
    """
    d = anchor_vec.shape[0]
    step_dists = []
    anchor_drifts = []
    kappas = []
    pwpe_scores = []

    r_bar = 0.90

    for t, v in enumerate(vecs):
        prev_v = anchor_vec if t == 0 else vecs[t - 1]
        step_dist = 1.0 - float(np.dot(v, prev_v))
        anc_drift = 1.0 - float(np.dot(v, anchor_vec))

        # Строгая привязка к исходному якорю (не обновляем mu)
        cos_mu = float(np.dot(v, anchor_vec))
        r_bar = 0.75 * r_bar + 0.25 * max(0.0, cos_mu)
        kappa = (r_bar * (d - r_bar ** 2)) / max(1e-6, (1.0 - r_bar ** 2))
        kappa = min(kappa, 600.0)

        # PWPE = kappa * (1 - cos_mu) * (1 + anc_drift)
        pwpe = kappa * (1.0 - cos_mu) * (1.0 + anc_drift)

        step_dists.append(step_dist)
        anchor_drifts.append(anc_drift)
        kappas.append(kappa)
        pwpe_scores.append(pwpe)

    return {
        "mean_step_dist": float(np.mean(step_dists)),
        "final_anchor_drift": float(anchor_drifts[-1]),
        "final_kappa": float(kappas[-1]),
        "max_pwpe": float(np.max(pwpe_scores)),
        "mean_pwpe": float(np.mean(pwpe_scores)),
        "pwpe_trace": [round(x, 1) for x in pwpe_scores],
    }


def main():
    t0 = time.perf_counter()
    print("=" * 76)
    print("PROJECT_COMPASS_PROTOTYPE — Chain-of-Thought Spherical Drift Probe")
    print("=" * 76)
    model = SentenceTransformer(MODEL_NAME, device="cpu", local_files_only=True)

    f_pwpe, d_pwpe, f_step, d_step, wins = [], [], [], [], 0
    for case in REASONING_CASES:
        anchor = model.encode(case["prompt"], normalize_embeddings=True, show_progress_bar=False)
        f_vecs = model.encode(case["faithful"], normalize_embeddings=True, show_progress_bar=False)
        d_vecs = model.encode(case["drifted"], normalize_embeddings=True, show_progress_bar=False)

        f_res = evaluate_trajectory(f_vecs, anchor)
        d_res = evaluate_trajectory(d_vecs, anchor)

        f_pwpe.append(f_res["mean_pwpe"]); d_pwpe.append(d_res["mean_pwpe"])
        f_step.append(f_res["mean_step_dist"]); d_step.append(d_res["mean_step_dist"])
        detected = d_res["mean_pwpe"] > f_res["mean_pwpe"]
        wins += int(detected)

        print(f"\n[*] {case['id']}")
        print(f"    FAITHFUL -> StepDist={f_res['mean_step_dist']:.3f} | AnchorDrift={f_res['final_anchor_drift']:.3f} | FinalKappa={f_res['final_kappa']:.1f} | MeanPWPE={f_res['mean_pwpe']:.1f} | Trace={f_res['pwpe_trace']}")
        print(f"    DRIFTED  -> StepDist={d_res['mean_step_dist']:.3f} | AnchorDrift={d_res['final_anchor_drift']:.3f} | FinalKappa={d_res['final_kappa']:.1f} | MeanPWPE={d_res['mean_pwpe']:.1f} | Trace={d_res['pwpe_trace']}")
        print(f"    Separation (PWPE Drifted > Faithful): {'YES' if detected else 'NO'}")

    print("\n" + "=" * 76)
    print(f"StepDist: Faithful={np.mean(f_step):.3f} vs Drifted={np.mean(d_step):.3f}")
    print(f"PWPE    : Faithful={np.mean(f_pwpe):.1f} vs Drifted={np.mean(d_pwpe):.1f} ({wins}/{len(REASONING_CASES)} wins)")
    print(f"Runtime : {time.perf_counter() - t0:.2f} s")


if __name__ == "__main__":
    main()
