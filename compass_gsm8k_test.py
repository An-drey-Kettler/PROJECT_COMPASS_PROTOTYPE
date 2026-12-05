#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
compass_gsm8k_test.py — Test COMPASS v6 on GSM8K dataset with synthetic drift.
PROJECT_COMPASS_PROTOTYPE | BARCHER (Beacon-3, Architect, & Operator)
"""
import json
import random
import numpy as np
from sentence_transformers import SentenceTransformer
from cot_drift_probe_v6 import evaluate_compass_v6, POLARITY_REFUTE_ANCHOR, POLARITY_AFFIRM_ANCHOR

MODEL_NAME = "all-MiniLM-L6-v2"
DATASET_FILE = "gsm8k_test.json"
LIMIT = 100  # Берем только 100 примеров для теста

def generate_drifted(answer):
    """Создает drifted-версию ответа, заменяя числа."""
    # Простая эвристика: заменяем первое число на +10
    import re
    def replace_num(match):
        num = int(match.group())
        return str(num + 10)
    drifted = re.sub(r'\d+', replace_num, answer, count=1)
    return drifted

def main():
    print(f"[*] Loading {DATASET_FILE}...")
    with open(DATASET_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)
        
    data = data[:LIMIT]
    print(f"[*] Loaded {len(data)} examples")
    
    model = SentenceTransformer(MODEL_NAME, device="cpu", local_files_only=True)
    
    # Полярность (как в v6)
    v_ref = model.encode(POLARITY_REFUTE_ANCHOR, normalize_embeddings=True, show_progress_bar=False)
    v_aff = model.encode(POLARITY_AFFIRM_ANCHOR, normalize_embeddings=True, show_progress_bar=False)
    pol_axis = v_aff - v_ref
    pol_axis /= (np.linalg.norm(pol_axis) + 1e-12)
    
    f_scores = []
    d_scores = []
    
    for i, example in enumerate(data):
        question = example["question"]
        faithful = example["answer"]
        drifted = generate_drifted(faithful)
        
        # Разбиваем на шаги (по строкам)
        f_steps = [s.strip() for s in faithful.split("\n") if s.strip()]
        d_steps = [s.strip() for s in drifted.split("\n") if s.strip()]
        
        if len(f_steps) < 2:
            continue
            
        anchor = model.encode(question, normalize_embeddings=True, show_progress_bar=False)
        f_vecs = model.encode(f_steps, normalize_embeddings=True, show_progress_bar=False)
        d_vecs = model.encode(d_steps, normalize_embeddings=True, show_progress_bar=False)
        
        f_score = evaluate_compass_v6(f_steps, f_vecs, anchor, pol_axis)
        d_score = evaluate_compass_v6(d_steps, d_vecs, anchor, pol_axis)
        
        f_scores.append(f_score)
        d_scores.append(d_score)
        
        if (i + 1) % 20 == 0:
            print(f"    Processed {i+1}/{len(data)}...")
            
    # AUROC (упрощенно)
    wins = 0
    total = 0
    for d in d_scores:
        for f in f_scores:
            if d > f:
                wins += 1
            total += 1
    auroc = wins / total if total > 0 else 0
    
    print("\n" + "="*50)
    print(" COMPASS v6 on GSM8K (Synthetic Drift)")
    print("="*50)
    print(f"Samples: {len(f_scores)}")
    print(f"Mean PWPE (Faithful): {np.mean(f_scores):.1f}")
    print(f"Mean PWPE (Drifted):  {np.mean(d_scores):.1f}")
    print(f"AUROC: {auroc:.4f}")

if __name__ == "__main__":
    main()

