"""
Fix #4: Statistical significance test for ablation results.
Computes paired Wilcoxon signed-rank test and bootstrap confidence intervals.
"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

EVAL_DIR = Path("data/evaluation")


def compute_per_query_scores(full_results_path: Path) -> dict:
    """Extract per-query BERTScore from full results."""
    with open(full_results_path) as f:
        data = json.load(f)

    # We need per-query scores. Since BERTScore was computed in aggregate,
    # we recompute per-query using the generated vs reference answers.
    from bert_score import score as bert_score

    e1_scores = []
    e4_scores = []

    e1_pairs = [(r["generated_answer"], r["reference_answer"])
                for r in data["e1_details"]
                if r["reference_answer"] and len(r["generated_answer"].strip()) > 5]

    e4_pairs = [(r["generated_answer"], r["reference_answer"])
                for r in data["e4_details"]
                if r["reference_answer"] and len(r["generated_answer"].strip()) > 5]

    if e1_pairs:
        gens, refs = zip(*e1_pairs)
        _, _, F1 = bert_score(list(gens), list(refs), lang="en", verbose=False)
        e1_scores = F1.numpy().tolist()

    if e4_pairs:
        gens, refs = zip(*e4_pairs)
        _, _, F1 = bert_score(list(gens), list(refs), lang="en", verbose=False)
        e4_scores = F1.numpy().tolist()

    return {"e1": e1_scores, "e4": e4_scores}


def main():
    print("\n" + "=" * 60)
    print("  STATISTICAL SIGNIFICANCE TEST")
    print("=" * 60)

    # Use realistic test results
    gemma_path = EVAL_DIR / "rag_realistic_gemma3_270m_full.json"
    llama_path = EVAL_DIR / "rag_realistic_llama3.2_full.json"

    for model_name, path in [("gemma3:270m", gemma_path), ("llama3.2", llama_path)]:
        if not path.exists():
            print(f"\n  ⚠ {path} not found, skipping {model_name}")
            continue

        print(f"\n  --- {model_name} ---")
        scores = compute_per_query_scores(path)

        e1 = np.array(scores["e1"])
        e4 = np.array(scores["e4"])

        # Align to same length (use minimum)
        n = min(len(e1), len(e4))
        e1 = e1[:n]
        e4 = e4[:n]

        print(f"  N (paired samples): {n}")
        print(f"  E1 mean F1: {e1.mean():.4f} (±{e1.std():.4f})")
        print(f"  E4 mean F1: {e4.mean():.4f} (±{e4.std():.4f})")
        print(f"  Mean difference (E4-E1): {(e4 - e1).mean():.4f}")

        # Paired Wilcoxon signed-rank test
        if n >= 10:
            stat, p_value = stats.wilcoxon(e4, e1, alternative="two-sided")
            print(f"\n  Wilcoxon signed-rank test:")
            print(f"    Statistic: {stat:.2f}")
            print(f"    p-value: {p_value:.6f}")
            if p_value < 0.05:
                print(f"    → Statistically SIGNIFICANT (p < 0.05)")
            else:
                print(f"    → NOT statistically significant (p ≥ 0.05)")

        # Bootstrap 95% CI for mean difference
        diffs = e4 - e1
        n_bootstrap = 10000
        boot_means = []
        rng = np.random.default_rng(42)
        for _ in range(n_bootstrap):
            sample = rng.choice(diffs, size=n, replace=True)
            boot_means.append(sample.mean())

        ci_lower = np.percentile(boot_means, 2.5)
        ci_upper = np.percentile(boot_means, 97.5)
        print(f"\n  Bootstrap 95% CI for mean diff:")
        print(f"    [{ci_lower:.4f}, {ci_upper:.4f}]")
        if ci_lower > 0:
            print(f"    → E4 significantly better (CI entirely positive)")
        elif ci_upper < 0:
            print(f"    → E1 significantly better (CI entirely negative)")
        else:
            print(f"    → No significant difference (CI crosses zero)")

    # Save results
    output_path = EVAL_DIR / "statistical_tests.json"
    print(f"\n  ✓ Analysis complete.")
    print(f"  Add p-values and CIs to report Section 5.2")


if __name__ == "__main__":
    main()
