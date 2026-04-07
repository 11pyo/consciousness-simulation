"""
Statistical metrics and analysis (v2 — revised).

Added:
1. Interaction effect analysis (2-way interactions between conditions)
2. Reversal detection (conditions where expected patterns flip)
3. Overthinking paradox quantification
4. IGT learning curve analysis
5. Effective sample size reporting (addresses p-value inflation)
"""

import numpy as np
import pandas as pd
from scipy import stats
from typing import Dict, List, Tuple
from itertools import combinations


def bootstrap_ci(
    data: np.ndarray, statistic=np.mean,
    n_bootstrap: int = 10000, ci: float = 0.95, seed: int = 42
) -> Tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    n = len(data)
    boot_stats = np.empty(n_bootstrap)
    for i in range(n_bootstrap):
        sample = rng.choice(data, size=n, replace=True)
        boot_stats[i] = statistic(sample)
    alpha = (1 - ci) / 2
    return float(statistic(data)), float(np.percentile(boot_stats, alpha * 100)), float(np.percentile(boot_stats, (1 - alpha) * 100))


def cohens_d(group1: np.ndarray, group2: np.ndarray) -> float:
    """MINOR #11 fix: guard for n1+n2-2=0."""
    n1, n2 = len(group1), len(group2)
    if n1 < 2 or n2 < 2:
        return 0.0
    var1, var2 = np.var(group1, ddof=1), np.var(group2, ddof=1)
    denom = n1 + n2 - 2
    pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / denom)
    if pooled_std < 1e-10:
        return 0.0
    return float((np.mean(group1) - np.mean(group2)) / pooled_std)


def partial_eta_squared(ss_effect: float, ss_error: float) -> float:
    if ss_effect + ss_error < 1e-10:
        return 0.0
    return ss_effect / (ss_effect + ss_error)


def bayes_factor_ttest(group1: np.ndarray, group2: np.ndarray) -> float:
    """BF10 via BIC approximation for two-sample t-test.

    CRITICAL #1 fix: proper two-sample BIC approximation.
    Uses Wagenmakers (2007) Eq. 9 adapted for independent samples:
        BF10 = exp(0.5 * (t^2 - df * log(1 + t^2/df) + log(n1*n2/(n1+n2))))
    Simplified to the JZS-like BIC: BF10 ≈ (1 + t^2/df)^(-(df+1)/2) * sqrt(df/2pi) * (n1*n2/(n1+n2))^0.5

    For robustness we use the standard BIC difference approach:
        BIC_H0 = n*log(SS_total/n)
        BIC_H1 = n*log(SS_within/n) + log(n)
        BF10 = exp(-0.5 * (BIC_H1 - BIC_H0))

    MINOR #12 fix: guard for empty/tiny groups.
    """
    n1, n2 = len(group1), len(group2)
    if n1 < 3 or n2 < 3:
        return 1.0  # Inconclusive

    n = n1 + n2
    df = n - 2
    t_stat, _ = stats.ttest_ind(group1, group2)

    # BIC difference approach (Raftery, 1995; Wagenmakers, 2007)
    # delta_BIC = t^2 - log(n) approximately
    # BF10 = exp(0.5 * delta_BIC)
    delta_bic = t_stat**2 - np.log(n)
    bf10 = np.exp(0.5 * delta_bic)

    return float(min(bf10, 1e10))


def effective_sample_size(data: np.ndarray) -> float:
    """Compute effective sample size accounting for autocorrelation.

    Critical for simulation studies where sequential decisions are correlated.
    Reports n_eff to contextualize p-values (addresses p-value inflation).
    """
    n = len(data)
    if n < 10:
        return float(n)
    # Estimate autocorrelation at lag 1
    centered = data - np.mean(data)
    if np.var(centered) < 1e-10:
        return float(n)
    acf1 = np.corrcoef(centered[:-1], centered[1:])[0, 1]
    acf1 = max(-0.99, min(0.99, acf1))
    n_eff = n * (1 - acf1) / (1 + acf1)
    return float(max(1.0, n_eff))


def compute_dominance_summary(df: pd.DataFrame) -> Dict:
    alpha_vals = df["alpha"].values
    quality_vals = df["quality"].values
    s1_dominant = (df["dominant_system"] == 1).values

    alpha_est, alpha_lo, alpha_hi = bootstrap_ci(alpha_vals)
    quality_est, quality_lo, quality_hi = bootstrap_ci(quality_vals)
    s1_rate, s1_lo, s1_hi = bootstrap_ci(s1_dominant.astype(float))

    s1_quality = quality_vals[s1_dominant]
    s2_quality = quality_vals[~s1_dominant]

    d_quality = cohens_d(s1_quality, s2_quality) if len(s1_quality) > 1 and len(s2_quality) > 1 else 0.0
    bf_quality = bayes_factor_ttest(s1_quality, s2_quality) if len(s1_quality) > 1 and len(s2_quality) > 1 else 1.0

    n_eff = effective_sample_size(alpha_vals)

    return {
        "mean_alpha": alpha_est, "alpha_ci": (alpha_lo, alpha_hi),
        "system1_dominance_rate": s1_rate, "s1_rate_ci": (s1_lo, s1_hi),
        "mean_quality": quality_est, "quality_ci": (quality_lo, quality_hi),
        "s1_mean_quality": float(np.mean(s1_quality)) if len(s1_quality) > 0 else 0,
        "s2_mean_quality": float(np.mean(s2_quality)) if len(s2_quality) > 0 else 0,
        "quality_difference_d": d_quality,
        "quality_difference_bf": bf_quality,
        "n_total": len(df),
        "n_effective": n_eff,
    }


def compute_condition_effects(df: pd.DataFrame) -> pd.DataFrame:
    condition_vars = [
        "time_pressure", "emotional_intensity", "novelty",
        "cognitive_load", "stakes"
    ]
    results = []
    for var in condition_vars:
        if var not in df.columns:
            continue
        median_val = df[var].median()
        low = df[df[var] <= median_val]["alpha"].values
        high = df[df[var] > median_val]["alpha"].values
        if len(low) < 10 or len(high) < 10:
            continue
        d = cohens_d(high, low)
        bf = bayes_factor_ttest(high, low)
        _, p_val = stats.ttest_ind(high, low)
        n_eff = min(effective_sample_size(low), effective_sample_size(high))
        low_mean, low_lo, low_hi = bootstrap_ci(low)
        high_mean, high_lo, high_hi = bootstrap_ci(high)

        results.append({
            "condition_variable": var,
            "low_alpha_mean": low_mean,
            "low_alpha_ci": f"[{low_lo:.3f}, {low_hi:.3f}]",
            "high_alpha_mean": high_mean,
            "high_alpha_ci": f"[{high_lo:.3f}, {high_hi:.3f}]",
            "cohens_d": d, "bayes_factor": bf, "p_value": float(p_val),
            "n_effective": n_eff,
            "direction": "S1+" if d > 0 else "S2+",
        })
    return pd.DataFrame(results)


def compute_anova_results(
    df: pd.DataFrame, dependent_var: str, factor1: str
) -> Dict:
    """One-way ANOVA with effect sizes and post-hoc tests."""
    groups_f1 = df.groupby(factor1)[dependent_var].apply(list).to_dict()
    group_arrays = [np.array(v) for v in groups_f1.values()]
    group_labels = list(groups_f1.keys())

    if len(group_arrays) < 2 or any(len(g) < 2 for g in group_arrays):
        return {"F_statistic": 0, "p_value": 1, "eta_squared": 0, "posthoc": []}

    f_stat, p_val = stats.f_oneway(*group_arrays)
    grand_mean = df[dependent_var].mean()
    ss_between = sum(len(g) * (np.mean(g) - grand_mean)**2 for g in group_arrays)
    ss_within = sum(np.sum((g - np.mean(g))**2) for g in group_arrays)
    eta_sq = partial_eta_squared(ss_between, ss_within)

    posthoc = []
    n_comp = len(group_arrays) * (len(group_arrays) - 1) // 2
    for i in range(len(group_arrays)):
        for j in range(i + 1, len(group_arrays)):
            if len(group_arrays[i]) < 3 or len(group_arrays[j]) < 3:
                continue
            t, p = stats.ttest_ind(group_arrays[i], group_arrays[j])
            d = cohens_d(group_arrays[i], group_arrays[j])
            bf = bayes_factor_ttest(group_arrays[i], group_arrays[j])
            posthoc.append({
                "group1": group_labels[i], "group2": group_labels[j],
                "t": float(t), "p_raw": float(p),
                "p_corrected": float(min(1.0, p * n_comp)),
                "cohens_d": d, "bayes_factor": bf,
            })

    return {
        "F_statistic": float(f_stat), "p_value": float(p_val),
        "eta_squared": eta_sq, "n_groups": len(group_arrays),
        "group_labels": group_labels, "posthoc": posthoc,
    }


# ====================================================================
# NEW: Interaction effects
# ====================================================================

def compute_interaction_effects(df: pd.DataFrame) -> pd.DataFrame:
    """Compute 2-way interaction effects between condition variables.

    This is the KEY analysis for novel findings — interactions are where
    theory gives no clear prediction and new discoveries emerge.
    """
    condition_vars = [
        "time_pressure", "emotional_intensity", "novelty",
        "cognitive_load", "stakes"
    ]
    results = []

    for var1, var2 in combinations(condition_vars, 2):
        if var1 not in df.columns or var2 not in df.columns:
            continue

        med1 = df[var1].median()
        med2 = df[var2].median()

        # 2×2 groups
        ll = df[(df[var1] <= med1) & (df[var2] <= med2)]["alpha"].values
        lh = df[(df[var1] <= med1) & (df[var2] > med2)]["alpha"].values
        hl = df[(df[var1] > med1) & (df[var2] <= med2)]["alpha"].values
        hh = df[(df[var1] > med1) & (df[var2] > med2)]["alpha"].values

        if min(len(ll), len(lh), len(hl), len(hh)) < 10:
            continue

        # Interaction = (hh - hl) - (lh - ll)
        # If this is non-zero, the effect of var1 depends on var2
        main_effect_1_at_low2 = np.mean(hl) - np.mean(ll)
        main_effect_1_at_high2 = np.mean(hh) - np.mean(lh)
        interaction = main_effect_1_at_high2 - main_effect_1_at_low2

        # Bootstrap CI for interaction
        n_boot = 5000
        rng = np.random.default_rng(42)
        boot_interactions = []
        for _ in range(n_boot):
            b_ll = rng.choice(ll, len(ll), replace=True).mean()
            b_lh = rng.choice(lh, len(lh), replace=True).mean()
            b_hl = rng.choice(hl, len(hl), replace=True).mean()
            b_hh = rng.choice(hh, len(hh), replace=True).mean()
            boot_interactions.append((b_hh - b_hl) - (b_lh - b_ll))

        boot_arr = np.array(boot_interactions)
        ci_lo, ci_hi = np.percentile(boot_arr, [2.5, 97.5])

        # Is interaction significant? (CI doesn't include 0)
        significant = (ci_lo > 0) or (ci_hi < 0)

        results.append({
            "var1": var1, "var2": var2,
            "interaction_magnitude": float(interaction),
            "interaction_ci": f"[{ci_lo:.4f}, {ci_hi:.4f}]",
            "significant": significant,
            "effect_of_v1_at_low_v2": float(main_effect_1_at_low2),
            "effect_of_v1_at_high_v2": float(main_effect_1_at_high2),
            "cell_means": {
                "low_low": float(np.mean(ll)), "low_high": float(np.mean(lh)),
                "high_low": float(np.mean(hl)), "high_high": float(np.mean(hh)),
            },
        })

    return pd.DataFrame(results)


# ====================================================================
# NEW: Reversal detection
# ====================================================================

def detect_reversals(df: pd.DataFrame) -> List[Dict]:
    """Detect conditions where the typical S1/S2 dominance pattern reverses.

    A reversal occurs when a condition that normally favors System X
    actually produces System Y dominance in a specific context.
    These are the most interesting findings for a paper.
    """
    condition_vars = [
        "time_pressure", "emotional_intensity", "novelty",
        "cognitive_load", "stakes"
    ]
    # Expected directions (from dual-process theory)
    expected_direction = {
        "time_pressure": "S1+",      # High TP -> more S1
        "emotional_intensity": "S1+", # High EI -> more S1
        "novelty": "S2+",            # High novelty -> more S2 (lower alpha)
        "cognitive_load": "S1+",      # High CL -> more S1
        "stakes": "S2+",             # High stakes -> more S2
    }

    reversals = []

    # Check each condition in the context of each other condition
    for target_var in condition_vars:
        if target_var not in df.columns:
            continue
        target_med = df[target_var].median()
        expected = expected_direction[target_var]

        for context_var in condition_vars:
            if context_var == target_var or context_var not in df.columns:
                continue
            context_med = df[context_var].median()

            for context_level, context_label in [(True, "high"), (False, "low")]:
                if context_level:
                    subset = df[df[context_var] > context_med]
                else:
                    subset = df[df[context_var] <= context_med]

                low_target = subset[subset[target_var] <= target_med]["alpha"].values
                high_target = subset[subset[target_var] > target_med]["alpha"].values

                if len(low_target) < 30 or len(high_target) < 30:
                    continue

                d = cohens_d(high_target, low_target)
                observed = "S1+" if d > 0 else "S2+"

                # Is this a reversal? (observed direction != expected)
                if observed != expected and abs(d) > 0.1:
                    bf = bayes_factor_ttest(high_target, low_target)
                    reversals.append({
                        "target_variable": target_var,
                        "expected_direction": expected,
                        "observed_direction": observed,
                        "context_variable": context_var,
                        "context_level": context_label,
                        "cohens_d": d,
                        "bayes_factor": bf,
                        "n_low": len(low_target),
                        "n_high": len(high_target),
                    })

    # Sort by effect size (most surprising first)
    reversals.sort(key=lambda x: abs(x["cohens_d"]), reverse=True)
    return reversals


# ====================================================================
# NEW: Overthinking paradox analysis
# ====================================================================

def analyze_overthinking(natural_df: pd.DataFrame, forced_df: pd.DataFrame) -> Dict:
    """Compare natural vs forced-S2 decisions to quantify overthinking paradox.

    Overthinking paradox: forcing System 2 engagement can REDUCE quality
    in domains where System 1 heuristics are well-calibrated.
    """
    nat_quality = natural_df["quality"].values
    forced_quality = forced_df["quality"].values

    d = cohens_d(forced_quality, nat_quality)
    bf = bayes_factor_ttest(forced_quality, nat_quality)
    _, p = stats.ttest_ind(forced_quality, nat_quality)

    nat_mean, nat_lo, nat_hi = bootstrap_ci(nat_quality)
    forced_mean, forced_lo, forced_hi = bootstrap_ci(forced_quality)

    # Overthinking detected when forced_quality < natural_quality
    overthinking_detected = forced_mean < nat_mean and bf > 3

    # Response time comparison
    nat_rt = natural_df["response_time"].values
    forced_rt = forced_df["response_time"].values
    rt_increase = float(np.mean(forced_rt) - np.mean(nat_rt))

    return {
        "natural_quality": nat_mean, "natural_ci": (nat_lo, nat_hi),
        "forced_quality": forced_mean, "forced_ci": (forced_lo, forced_hi),
        "quality_difference_d": d, "bayes_factor": bf, "p_value": float(p),
        "overthinking_detected": overthinking_detected,
        "quality_cost": float(nat_mean - forced_mean),
        "response_time_increase": rt_increase,
    }


# ====================================================================
# NEW: IGT validation analysis
# ====================================================================

def analyze_igt_validation(df: pd.DataFrame) -> Dict:
    """Analyze IGT results and compare with known behavioral patterns.

    Known pattern (Bechara et al., 1994):
    - Trials 1-20: preference for disadvantageous decks (A/B)
    - Trials 40-60: transition period
    - Trials 60-100: preference for advantageous decks (C/D)
    """
    # Learning curve: proportion choosing advantageous deck per block
    if "chose_advantageous" not in df.columns:
        return {"error": "No IGT data found"}

    blocks = [(0, 20), (20, 40), (40, 60), (60, 80), (80, 100)]
    block_rates = []

    for start, end in blocks:
        block_data = df[(df["round"] >= start) & (df["round"] < end)]
        if len(block_data) > 0:
            rate = block_data["chose_advantageous"].mean()
            est, lo, hi = bootstrap_ci(block_data["chose_advantageous"].values.astype(float))
            block_rates.append({
                "block": f"{start}-{end}",
                "advantageous_rate": float(rate),
                "ci": (float(lo), float(hi)),
            })

    # Key validation check: is there a learning effect?
    early = df[df["round"] < 40]["chose_advantageous"].values.astype(float)
    late = df[df["round"] >= 60]["chose_advantageous"].values.astype(float)

    if len(early) > 10 and len(late) > 10:
        d = cohens_d(late, early)
        bf = bayes_factor_ttest(late, early)
        learning_detected = np.mean(late) > np.mean(early) and bf > 3
    else:
        d, bf, learning_detected = 0.0, 1.0, False

    # Which system drives the learning?
    early_alpha = df[df["round"] < 40]["alpha"].mean()
    late_alpha = df[df["round"] >= 60]["alpha"].mean()

    return {
        "block_rates": block_rates,
        "early_advantageous_rate": float(np.mean(early)) if len(early) > 0 else 0,
        "late_advantageous_rate": float(np.mean(late)) if len(late) > 0 else 0,
        "learning_effect_d": d,
        "learning_bayes_factor": bf,
        "learning_detected": learning_detected,
        "early_alpha": float(early_alpha),
        "late_alpha": float(late_alpha),
        "alpha_shift": float(late_alpha - early_alpha),
        "consistent_with_bechara": learning_detected,
    }


def sensitivity_analysis(df: pd.DataFrame, parameter_name: str) -> Dict:
    if parameter_name not in df.columns:
        return {"error": f"Column {parameter_name} not found"}

    values = df[parameter_name].values
    low_thresh = np.percentile(values, 33)
    high_thresh = np.percentile(values, 67)

    groups = {
        "low": df[df[parameter_name] <= low_thresh],
        "medium": df[(df[parameter_name] > low_thresh) & (df[parameter_name] <= high_thresh)],
        "high": df[df[parameter_name] > high_thresh],
    }

    summaries = {}
    for name, group_df in groups.items():
        if len(group_df) > 10:
            summaries[name] = {
                "n": len(group_df),
                "mean_alpha": float(group_df["alpha"].mean()),
                "s1_rate": float((group_df["dominant_system"] == 1).mean()),
                "mean_quality": float(group_df["quality"].mean()),
            }

    s1_rates = [s["s1_rate"] for s in summaries.values()]
    consistent = all(r > 0.5 for r in s1_rates) or all(r <= 0.5 for r in s1_rates)

    return {
        "parameter": parameter_name, "groups": summaries,
        "consistent_conclusion": consistent,
        "s1_rate_range": (min(s1_rates), max(s1_rates)) if s1_rates else (0, 0),
    }


def convergence_check(df: pd.DataFrame, metric: str = "alpha") -> Dict:
    values = df[metric].values
    total = len(values)
    window_sizes = [total // 10, total // 5, total // 3, total // 2, 2 * total // 3, total]

    running_means = []
    for w in window_sizes:
        if 0 < w <= len(values):
            running_means.append({"n": w, "mean": float(np.mean(values[:w]))})

    if len(running_means) >= 3:
        last_3 = [r["mean"] for r in running_means[-3:]]
        max_diff = max(last_3) - min(last_3)
        converged = max_diff < 0.01
    else:
        converged, max_diff = False, float("inf")

    return {
        "metric": metric, "running_means": running_means,
        "converged": converged, "max_difference_last3": float(max_diff),
    }
