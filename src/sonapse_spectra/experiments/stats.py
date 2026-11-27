"""Statistical Hypothesis Testing, Paired Effect Sizes, Bootstrap CIs & Holm-Bonferroni Correction."""
from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence

import numpy as np
from scipy import stats


def paired_comparison_summary(
    arm_values: Sequence[float],
    baseline_values: Sequence[float],
    lower_is_better: bool = True,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute paired statistical summary where each observation is an independent seed run."""
    a = np.asarray(arm_values, dtype=np.float64)
    b = np.asarray(baseline_values, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1 or a.size < 2:
        return {
            "n_seeds": int(a.size),
            "arm_mean": float(np.mean(a)) if a.size else float("nan"),
            "baseline_mean": float(np.mean(b)) if b.size else float("nan"),
            "underpowered": True,
            "note": "Requires >= 2 paired independent seeds for statistical inference.",
        }

    n = int(a.size)
    # Improvement > 0 means arm outperformed baseline
    improvement = (b - a) if lower_is_better else (a - b)
    mean_imp = float(np.mean(improvement))
    sd_imp = float(np.std(improvement, ddof=1))

    # Paired t-test
    if sd_imp < 1e-15:
        t_stat = 0.0 if abs(mean_imp) < 1e-15 else float(np.sign(mean_imp) * 1e6)
        p_ttest = 1.0 if abs(mean_imp) < 1e-15 else 0.0
    else:
        t_res = stats.ttest_rel(b, a) if lower_is_better else stats.ttest_rel(a, b)
        t_stat = float(t_res.statistic)
        p_ttest = float(t_res.pvalue)

    # Exact Wilcoxon signed-rank test (note: for n=5, min two-sided exact p is 2/32 = 0.0625)
    nonzero = improvement[np.abs(improvement) > 1e-14]
    if nonzero.size >= 2:
        try:
            w_res = stats.wilcoxon(nonzero, alternative="two-sided", method="exact")
            p_wilcoxon = float(w_res.pvalue)
        except Exception:
            p_wilcoxon = float("nan")
    else:
        p_wilcoxon = 1.0

    # Paired Hedges' g_z (small-sample bias correction J(df))
    df = n - 1
    j_corr = 1.0 - (3.0 / (4.0 * df - 1.0)) if df > 1 else 1.0
    cohen_dz = mean_imp / max(sd_imp, 1e-12)
    hedges_g = float(cohen_dz * j_corr)

    # Nonparametric bootstrap 95% CI on mean improvement
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = np.mean(improvement[idx], axis=1)
    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])

    return {
        "n_seeds": n,
        "arm_mean": round(float(np.mean(a)), 6),
        "arm_sd": round(float(np.std(a, ddof=1)), 6),
        "baseline_mean": round(float(np.mean(b)), 6),
        "baseline_sd": round(float(np.std(b, ddof=1)), 6),
        "mean_improvement": round(mean_imp, 6),
        "sd_improvement": round(sd_imp, 6),
        "ci95_improvement": [round(float(ci_low), 6), round(float(ci_high), 6)],
        "t_stat": round(t_stat, 4),
        "p_ttest": round(p_ttest, 6),
        "p_wilcoxon_exact": round(p_wilcoxon, 6) if math.isfinite(p_wilcoxon) else None,
        "hedges_g_paired": round(hedges_g, 4),
        "underpowered": bool(n < 5),
    }


def holm_bonferroni_adjust(comparisons: List[Dict[str, Any]], p_key: str = "p_ttest") -> List[Dict[str, Any]]:
    """Apply step-down Holm-Bonferroni family-wise error rate adjustment across primary tests."""
    m = len(comparisons)
    if m == 0:
        return comparisons
    indexed = [(i, float(c.get(p_key, 1.0))) for i, c in enumerate(comparisons)]
    indexed.sort(key=lambda x: x[1])

    adjusted = [1.0] * m
    running_max = 0.0
    for rank, (orig_idx, p_val) in enumerate(indexed):
        adj = min(1.0, p_val * float(m - rank))
        running_max = max(running_max, adj)
        adjusted[orig_idx] = running_max

    out = []
    for i, comp in enumerate(comparisons):
        c_copy = dict(comp)
        c_copy["p_holm_adjusted"] = round(adjusted[i], 6)
        c_copy["significant_alpha_05"] = bool(adjusted[i] < 0.05)
        out.append(c_copy)
    return out
