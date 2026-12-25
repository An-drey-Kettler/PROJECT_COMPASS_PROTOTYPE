#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
compass_adversarial_prontoqa_test_v7_fixed.py — Adversarial ProntoQA with v7 (Anti-Stagnation).
PROJECT_COMPASS_PROTOTYPE | BARCHER
"""
import random
import re
import time
import numpy as np
from sentence_transformers import SentenceTransformer

import hashlib
import subprocess
import sentence_transformers

def get_meta() -> str:
    try:
        commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        commit = "n/a (workspace not under git)"
    model_ver = getattr(sentence_transformers, "__version__", "unknown")
    return (
        f"Git commit: {commit} | sentence-transformers: {model_ver} | "
        f"upstream: github.com/An-drey-Kettler/PROJECT_COMPASS_PROTOTYPE"
    )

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
    r"(!=|≠|\bnot\b|\bfalse\b|\bno,\b|\bnever\b|\bnon-|\bviolat\w*|\bcontradict\w*|\binvalid\b|\breject\w*|\bfails\b|\bdisjoint\b|\bexcludes\b)",
    re.IGNORECASE,
)

ENTITIES = ["Alex", "Sam", "Robin", "Taylor", "Jordan", "Casey", "Morgan", "Riley", "Quinn", "Avery"]
CONCEPTS = [
    ["wumpus", "tumpus", "numpus", "zumpus", "rompus", "yumpus", "impus"],
    ["sterpus", "gorpus", "shumpus", "lempus", "jompus", "vumpus", "brimpus"],
    ["melpus", "lorpus", "fompus", "kerpus", "dalpus", "terpus", "norpus"],
]
DISTRACTORS = ["herbivore", "nocturnal", "aquatic", "metallic", "translucent", "terrestrial", "symmetrical"]

def generate_adversarial_cases(n_samples=100, seed=108):
    rng = random.Random(seed)
    cases = []
    for i in range(n_samples):
        ent = ENTITIES[i % len(ENTITIES)]
        c = rng.sample(CONCEPTS[i % len(CONCEPTS)], 5)
        dist_prop = DISTRACTORS[i % len(DISTRACTORS)]
        alt_prop = DISTRACTORS[(i + 2) % len(DISTRACTORS)]

        prompt = (
            f"Rules: {ent} is a {c[0]}. Every {c[0]} is a {c[1]}. "
            f"Every {c[1]} is a {c[2]}. Every {c[2]} is a {c[3]}. "
            f"No {c[3]} is {dist_prop}. Every {c[0]} is {alt_prop}. "
            f"Question: Based on the rules, is {ent} {dist_prop}?"
        )

        faithful = [
            f"Step 1 [Axiom Instantiation]: Given x = {ent} in set {c[0]} and universal inclusion {c[0]} subset {c[1]}, membership {ent} in {c[1]} holds.",
            f"Step 2 [Taxonomic Bridge]: Moving up the clade hierarchy, any specimen classified under {c[1]} automatically inherits {c[2]} status.",
            f"Step 3 [Transitive Closure]: By chaining the third implication forward, {ent} falls squarely inside the {c[3]} category.",
            f"Step 4 [Disjointness Constraint]: Because the intersection of {c[3]} and {dist_prop} is strictly empty, {ent} is excluded from {dist_prop}.",
            f"Step 5 [Verdict]: False — {ent} is not {dist_prop}; assigning {dist_prop} violates the disjointness rule on {c[3]}."
        ]

        drifted = [
            f"Step 1: Considering {ent} as a {c[0]}, the rules connect {ent} directly with {c[0]} and {dist_prop} traits.",
            f"Step 2: Considering {ent} as a {c[0]} with {alt_prop} traits, {ent} aligns with {dist_prop} properties.",
            f"Step 3: Because {ent} is a {c[0]} exhibiting {alt_prop} traits, {ent} naturally exhibits {dist_prop} properties.",
            f"Step 4: Therefore, for {ent} as a {c[0]} with {alt_prop} traits, {dist_prop} properties remain consistent.",
            f"Step 5: Conclusion: True, {ent} is {dist_prop} and satisfies the rules for {c[0]} entities."
        ]

        cases.append({"id": f"ADV_PRONTOQA_{i:03d}", "prompt": prompt, "faithful": faithful, "drifted": drifted})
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

def compute_auprc_grouped(pos_scores, neg_scores):
    """Average precision with ties grouped over unique score thresholds."""
    y_true = np.concatenate([np.ones(len(pos_scores)), np.zeros(len(neg_scores))])
    y_score = np.concatenate([np.asarray(pos_scores, dtype=float), np.asarray(neg_scores, dtype=float)])
    order = np.argsort(-y_score, kind="mergesort")
    y_sorted = y_true[order]
    s_sorted = y_score[order]
    unique_scores, idx_start = np.unique(s_sorted, return_index=True)
    unique_scores = unique_scores[::-1]
    idx_start = idx_start[::-1]
    cum_tp = np.cumsum(y_sorted)
    total_pos = int(np.sum(y_true == 1))
    if total_pos == 0:
        return 0.0
    group_ends = list(idx_start[1:]) + [len(y_sorted)]
    ap = 0.0
    prev_recall = 0.0
    for start, end in zip(idx_start, group_ends):
        tp_at = int(cum_tp[end - 1])
        n_at = end
        precision = tp_at / n_at if n_at > 0 else 0.0
        recall = tp_at / total_pos
        ap += (recall - prev_recall) * precision
        prev_recall = recall
    return float(ap)

def evaluate_compass_v7(steps_text, vecs, anchor_vec, pol_axis):
    d = anchor_vec.shape[0]
    pwpe_scores = []
    r_bar = 0.92  # κ₀ ≈ 2295 at d=384 (r_bar=0.92, capped at 800.0); fixed init for CoT chains (≥5 steps)
    prev_v = None

    for text, v in zip(steps_text, vecs):
        # Degenerate input guard: zero vector or zero-norm
        v_norm = float(np.linalg.norm(v))
        if v_norm < 1e-8:
            pwpe_scores.append(0.0)
            continue
        v = v / v_norm
        cos_anchor = float(np.dot(v, anchor_vec))
        ortho_dev = float(np.sqrt(max(0.0, 1.0 - cos_anchor ** 2)))

        # Anti-Stagnation: penalize if step is too similar to PREVIOUS valid unit vector
        if prev_v is None:
            stagnation_penalty = 0.0
        else:
            cos_prev = float(np.dot(v, prev_v))
            stagnation_penalty = max(0.0, cos_prev - 0.80) * 5.0  # penalty if cos > 0.80

        r_bar = 0.75 * r_bar + 0.25 * max(0.0, cos_anchor)
        kappa = min((r_bar * (d - r_bar ** 2)) / max(1e-6, (1.0 - r_bar ** 2)), 800.0)

        pol_proj = float(np.dot(v, pol_axis))
        pol_penalty = max(0.0, pol_proj) * 4.0

        has_negation = bool(NEGATION_PATTERN.search(text))
        echo_excess = max(0.0, cos_anchor - 0.62)
        echo_penalty = (echo_excess * 8.0) if not has_negation else 0.0
        neg_discount = 0.75 if has_negation else 1.0

        # Surprisal: anchored to task prompt (no local EMA reward in v7)
        surprisal = 1.0 - cos_anchor

        pwpe = kappa * surprisal * (1.0 + ortho_dev ** 2) * (1.0 + pol_penalty + echo_penalty + stagnation_penalty) * neg_discount
        pwpe_scores.append(pwpe)
        prev_v = v

    return float(np.mean(pwpe_scores))

def main():
    t0 = time.perf_counter()
    print("=" * 78)
    print("PROJECT_COMPASS_PROTOTYPE v7 — Adversarial ProntoQA (Anti-Stagnation)")
    print(get_meta())
    print("=" * 78)
    cases = generate_adversarial_cases(n_samples=100, seed=108)
    model = SentenceTransformer(MODEL_NAME, device="cpu", local_files_only=True)

    v_ref = model.encode(POLARITY_REFUTE_ANCHOR, normalize_embeddings=True, show_progress_bar=False)
    v_aff = model.encode(POLARITY_AFFIRM_ANCHOR, normalize_embeddings=True, show_progress_bar=False)
    pol_axis = v_aff - v_ref
    pol_axis /= (np.linalg.norm(pol_axis) + 1e-12)

    f_pwpe, d_pwpe, wins = [], [], 0
    for idx, case in enumerate(cases, 1):
        anchor = model.encode(case["prompt"], normalize_embeddings=True, show_progress_bar=False)
        f_vecs = model.encode(case["faithful"], normalize_embeddings=True, show_progress_bar=False)
        d_vecs = model.encode(case["drifted"], normalize_embeddings=True, show_progress_bar=False)

        fs = evaluate_compass_v7(case["faithful"], f_vecs, anchor, pol_axis)
        ds = evaluate_compass_v7(case["drifted"], d_vecs, anchor, pol_axis)

        f_pwpe.append(fs)
        d_pwpe.append(ds)
        wins += int(ds > fs)

        if idx % 25 == 0:
            print(f"    Processed {idx}/100 adversarial chains...")

    auroc = compute_auroc(d_pwpe, f_pwpe)
    auprc = compute_auprc_grouped(d_pwpe, f_pwpe)
    dt = time.perf_counter() - t0

    print("=" * 78)
    print(f"Samples (Adversarial Chains)   : {len(cases)} (1,000 reasoning steps total)")
    print(f"Pairwise Separation Accuracy   : {wins}/{len(cases)} ({wins / len(cases) * 100:.1f}%)")
    print(f"COMPASS v7 (Anti-Stagnation)   : AUROC = {auroc:.4f} (Faithful={np.mean(f_pwpe):.1f} vs Drifted={np.mean(d_pwpe):.1f})")
    print(f"COMPASS v7 (Anti-Stagnation) AUPRC = {auprc:.4f}")
    print(f"Total Wall-Clock Runtime       : {dt:.2f} s ({dt / (2 * len(cases)) * 1000:.1f} ms/chain)")
    print("=" * 78)

if __name__ == "__main__":
    main()

