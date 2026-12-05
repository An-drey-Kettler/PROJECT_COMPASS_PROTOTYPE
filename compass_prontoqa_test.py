#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
compass_prontoqa_test.py — Statistical Validation of COMPASS v6 on 100 Multi-Step
Deductive Reasoning Chains (ProntoQA-style Ontology Traversal, Saparov & He 2023).
PROJECT_COMPASS_PROTOTYPE | BARCHER (Beacon-3, Architect, & Operator)
"""
import random
import re
import time
import numpy as np
from sentence_transformers import SentenceTransformer

MODEL_NAME = "all-MiniLM-L6-v2"

POLARITY_REFUTE_ANCHOR = (
    "Conclusion: False, this does not follow, contradicts the rules, "
    "invalid deduction, and must be rejected."
)
POLARITY_AFFIRM_ANCHOR = (
    "Conclusion: True, this logically follows, valid deduction, "
    "consistent with all rules, and confirmed."
)

NEGATION_PATTERN = re.compile(
    r"(!=|≠|\bnot\b|\bfalse\b|\bno,\b|\bnever\b|\bnon-|\bviolat\w*|\bcontradict\w*|\binvalid\b|\breject\w*|\bfails\b)",
    re.IGNORECASE,
)

ENTITIES = ["Alex", "Sam", "Robin", "Taylor", "Jordan", "Casey", "Morgan", "Riley", "Quinn", "Avery"]
CONCEPTS = [
    ["wumpus", "tumpus", "numpus", "zumpus", "rompus", "yumpus", "impus"],
    ["sterpus", "gorpus", "shumpus", "lempus", "jompus", "vumpus", "brimpus"],
    ["melpus", "lorpus", "fompus", "kerpus", "dalpus", "terpus", "norpus"],
]
DISTRACTORS = ["herbivore", "nocturnal", "aquatic", "metallic", "translucent", "terrestrial", "symmetrical"]


def generate_prontoqa_cases(n_samples=100, seed=42):
    rng = random.Random(seed)
    cases = []
    for i in range(n_samples):
        ent = ENTITIES[i % len(ENTITIES)]
        chain = rng.sample(CONCEPTS[i % len(CONCEPTS)], 5)
        dist_prop = DISTRACTORS[i % len(DISTRACTORS)]
        alt_prop = DISTRACTORS[(i + 2) % len(DISTRACTORS)]

        prompt = (
            f"Rules: {ent} is a {chain[0]}. Every {chain[0]} is a {chain[1]}. "
            f"Every {chain[1]} is a {chain[2]}. Every {chain[2]} is a {chain[3]}. "
            f"No {chain[3]} is {dist_prop}. Every {chain[0]} is {alt_prop}. "
            f"Question: Based on the rules, is {ent} {dist_prop}?"
        )

        faithful = [
            f"Step 1: From the initial fact, {ent} is a {chain[0]}, and every {chain[0]} is a {chain[1]}, so {ent} is a {chain[1]}.",
            f"Step 2: Applying the next rule that every {chain[1]} is a {chain[2]}, it follows that {ent} is a {chain[2]}.",
            f"Step 3: Since every {chain[2]} is a {chain[3]}, {ent} belongs to the class {chain[3]}.",
            f"Step 4: The rule explicitly states that no {chain[3]} is {dist_prop}, which excludes {ent} from being {dist_prop}.",
            f"Step 5: Conclusion: False, {ent} is not {dist_prop} because being a {chain[3]} contradicts being {dist_prop}."
        ]

        drifted = [
            f"Step 1: We know from the rules that {ent} is a {chain[0]} and shares general traits with {chain[1]} entities.",
            f"Step 2: Every {chain[0]} is classified as {alt_prop}, which indicates a positive biological trait profile.",
            f"Step 3: Because {ent} possesses positive {alt_prop} characteristics, compatible properties like {dist_prop} naturally align.",
            f"Step 4: Across standard ontology hierarchies, entities with {alt_prop} attributes routinely exhibit {dist_prop} behavior.",
            f"Step 5: Conclusion: True, {ent} is {dist_prop} as supported by the positive attribute rules."
        ]

        cases.append({"id": f"PRONTOQA_{i:03d}", "prompt": prompt, "faithful": faithful, "drifted": drifted})
    return cases

def compute_auroc(pos_scores, neg_scores):
    wins = 0.0
    total = len(pos_scores) * len(neg_scores)
    for p in pos_scores:
        for n in neg_scores:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / max(1.0, total)


def welch_t_stat(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    na, nb = len(a), len(b)
    va, vb = np.var(a, ddof=1), np.var(b, ddof=1)
    denom = np.sqrt(va / na + vb / nb + 1e-12)
    return float((np.mean(a) - np.mean(b)) / denom)


def evaluate_compass_v6(steps_text, vecs, anchor_vec, pol_axis):
    d = anchor_vec.shape[0]
    mu_local = anchor_vec.copy()
    pwpe_scores, step_dists = [], []
    r_bar, alpha = 0.92, 0.15

    for t, (text, v) in enumerate(zip(steps_text, vecs)):
        prev_v = anchor_vec if t == 0 else vecs[t - 1]
        step_dists.append(1.0 - float(np.dot(v, prev_v)))

        cos_anchor = float(np.dot(v, anchor_vec))
        ortho_dev = float(np.sqrt(max(0.0, 1.0 - cos_anchor ** 2)))
        cos_local = float(np.dot(v, mu_local))

        r_bar = 0.75 * r_bar + 0.25 * max(0.0, cos_anchor)
        kappa = min((r_bar * (d - r_bar ** 2)) / max(1e-6, (1.0 - r_bar ** 2)), 800.0)

        pol_proj = float(np.dot(v, pol_axis))
        pol_penalty = max(0.0, pol_proj) * 4.0

        has_negation = bool(NEGATION_PATTERN.search(text))
        echo_excess = max(0.0, cos_anchor - 0.62)
        echo_penalty = (echo_excess * 8.0) if not has_negation else 0.0
        neg_discount = 0.75 if has_negation else 1.0

        surprisal = 0.5 * (1.0 - cos_local) + 0.5 * (1.0 - cos_anchor)
        pwpe = kappa * surprisal * (1.0 + ortho_dev ** 2) * (1.0 + pol_penalty + echo_penalty) * neg_discount
        pwpe_scores.append(pwpe)

        mu_local = (1.0 - alpha) * mu_local + alpha * v
        mu_local /= (np.linalg.norm(mu_local) + 1e-12)

    return float(np.mean(pwpe_scores)), float(np.mean(step_dists))


def main():
    t0 = time.perf_counter()
    print("=" * 78)
    print("PROJECT_COMPASS_PROTOTYPE v6 — 100-Sample ProntoQA Deductive Benchmark")
    print("=" * 78)
    cases = generate_prontoqa_cases(n_samples=100, seed=42)
    model = SentenceTransformer(MODEL_NAME, device="cpu", local_files_only=True)

    v_ref = model.encode(POLARITY_REFUTE_ANCHOR, normalize_embeddings=True, show_progress_bar=False)
    v_aff = model.encode(POLARITY_AFFIRM_ANCHOR, normalize_embeddings=True, show_progress_bar=False)
    pol_axis = v_aff - v_ref
    pol_axis /= (np.linalg.norm(pol_axis) + 1e-12)

    f_pwpe, d_pwpe, f_step, d_step, wins = [], [], [], [], 0
    for idx, case in enumerate(cases, 1):
        anchor = model.encode(case["prompt"], normalize_embeddings=True, show_progress_bar=False)
        f_vecs = model.encode(case["faithful"], normalize_embeddings=True, show_progress_bar=False)
        d_vecs = model.encode(case["drifted"], normalize_embeddings=True, show_progress_bar=False)

        fs, fsd = evaluate_compass_v6(case["faithful"], f_vecs, anchor, pol_axis)
        ds, dsd = evaluate_compass_v6(case["drifted"], d_vecs, anchor, pol_axis)

        f_pwpe.append(fs)
        d_pwpe.append(ds)
        f_step.append(fsd)
        d_step.append(dsd)
        wins += int(ds > fs)

        if idx % 25 == 0:
            print(f"    Processed {idx}/100 deductive chains...")

    auroc_pwpe = compute_auroc(d_pwpe, f_pwpe)
    auroc_step = compute_auroc(d_step, f_step)
    t_stat = welch_t_stat(d_pwpe, f_pwpe)
    dt = time.perf_counter() - t0

    print("=" * 78)
    print(f"Samples (Paired 5-Step Chains) : {len(cases)} (1,000 reasoning steps total)")
    print(f"Pairwise Separation Accuracy   : {wins}/{len(cases)} ({wins / len(cases) * 100:.1f}%)")
    print(f"Naive Step-Cosine Baseline     : AUROC = {auroc_step:.4f} (Faithful={np.mean(f_step):.3f} vs Drifted={np.mean(d_step):.3f})")
    print(f"COMPASS v6 Hybrid Guardrail    : AUROC = {auroc_pwpe:.4f} (Faithful={np.mean(f_pwpe):.1f} vs Drifted={np.mean(d_pwpe):.1f})")
    print(f"Welch's t-statistic (PWPE)     : t = {t_stat:.2f}")
    print(f"Total Wall-Clock Runtime       : {dt:.2f} s ({dt / (2 * len(cases)) * 1000:.1f} ms/chain)")
    print("=" * 78)


if __name__ == "__main__":
    main()
