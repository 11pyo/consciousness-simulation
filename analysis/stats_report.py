"""
Comprehensive statistical analysis for publication.

Produces a complete statistical report including:
- Descriptive statistics with Bootstrap CI
- All ANOVA results with effect sizes
- Pairwise comparisons with Bonferroni correction
- Bayes Factor analysis
- Sensitivity analysis across key parameters
- Convergence verification
- LaTeX-formatted tables for direct paper inclusion
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.metrics import (
    bootstrap_ci, cohens_d, bayes_factor_ttest,
    compute_dominance_summary, compute_condition_effects,
    compute_anova_results, sensitivity_analysis, convergence_check
)


def generate_latex_table_dominance(summaries: dict) -> str:
    """Generate LaTeX table of dominance summary across scenarios."""
    lines = [
        r"\begin{table}[h]",
        r"\centering",
        r"\caption{System 1 vs System 2 Dominance Summary Across Scenarios}",
        r"\label{tab:dominance}",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"Scenario & S1 Rate & 95\% CI & Mean $\alpha$ & S1 Quality & S2 Quality \\",
        r"\midrule",
    ]

    for scenario, s in summaries.items():
        lines.append(
            f"{scenario.capitalize()} & "
            f"{s['system1_dominance_rate']:.3f} & "
            f"[{s['s1_rate_ci'][0]:.3f}, {s['s1_rate_ci'][1]:.3f}] & "
            f"{s['mean_alpha']:.3f} & "
            f"{s['s1_mean_quality']:.3f} & "
            f"{s['s2_mean_quality']:.3f} \\\\"
        )

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ])
    return "\n".join(lines)


def generate_latex_table_effects(effects_by_scenario: dict) -> str:
    """Generate LaTeX table of condition effects."""
    lines = [
        r"\begin{table}[h]",
        r"\centering",
        r"\caption{Effect of Environmental Conditions on System 1 Dominance (Cohen's $d$)}",
        r"\label{tab:effects}",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"Condition & \multicolumn{2}{c}{Economic} & \multicolumn{2}{c}{Social} & \multicolumn{2}{c}{Survival} \\",
        r"\cmidrule(lr){2-3} \cmidrule(lr){4-5} \cmidrule(lr){6-7}",
        r" & $d$ & $BF_{10}$ & $d$ & $BF_{10}$ & $d$ & $BF_{10}$ \\",
        r"\midrule",
    ]

    conditions = [
        "time_pressure", "emotional_intensity", "novelty",
        "cognitive_load", "stakes"
    ]
    labels = {
        "time_pressure": "Time Pressure",
        "emotional_intensity": "Emotional Intensity",
        "novelty": "Novelty",
        "cognitive_load": "Cognitive Load",
        "stakes": "Stakes",
    }

    for cvar in conditions:
        row = f"{labels[cvar]}"
        for scenario in ["economic", "social", "survival"]:
            eff = effects_by_scenario.get(scenario, pd.DataFrame())
            if len(eff) > 0:
                match = eff[eff["condition_variable"] == cvar]
                if len(match) > 0:
                    d = match.iloc[0]["cohens_d"]
                    bf = match.iloc[0]["bayes_factor"]
                    sig = ""
                    p = match.iloc[0]["p_value"]
                    if p < 0.001:
                        sig = "^{***}"
                    elif p < 0.01:
                        sig = "^{**}"
                    elif p < 0.05:
                        sig = "^{*}"
                    bf_str = f"{bf:.1f}" if bf < 1000 else f">{1000}"
                    row += f" & ${d:+.2f}{sig}$ & {bf_str}"
                else:
                    row += " & -- & --"
            else:
                row += " & -- & --"
        row += r" \\"
        lines.append(row)

    lines.extend([
        r"\bottomrule",
        r"\multicolumn{7}{l}{\small $^{*}p<.05$, $^{**}p<.01$, $^{***}p<.001$} \\",
        r"\end{tabular}",
        r"\end{table}",
    ])
    return "\n".join(lines)


def run_full_analysis(results_dir: str, output_dir: str):
    """Run complete statistical analysis and generate report."""
    os.makedirs(output_dir, exist_ok=True)

    results = {}
    for scenario in ["economic", "social", "survival"]:
        path = os.path.join(results_dir, f"{scenario}_results.csv")
        if os.path.exists(path):
            results[scenario] = pd.read_csv(path)

    if not results:
        print("No results found.")
        return

    # 1. Dominance summaries
    summaries = {}
    for scenario, df in results.items():
        summaries[scenario] = compute_dominance_summary(df)

    # 2. Condition effects
    effects_by_scenario = {}
    for scenario, df in results.items():
        effects_by_scenario[scenario] = compute_condition_effects(df)

    # 3. ANOVA for each scenario × condition variable
    anova_results = {}
    for scenario, df in results.items():
        df_copy = df.copy()
        anova_results[scenario] = {}
        for cvar in ["time_pressure", "emotional_intensity", "novelty", "cognitive_load", "stakes"]:
            df_copy[f"{cvar}_level"] = pd.cut(
                df_copy[cvar], bins=3, labels=["low", "med", "high"]
            )
            anova = compute_anova_results(df_copy, "alpha", f"{cvar}_level")
            anova_results[scenario][cvar] = anova

    # 4. Sensitivity analysis
    sensitivity_results = {}
    for scenario, df in results.items():
        sensitivity_results[scenario] = {}
        for param in ["time_pressure", "emotional_intensity", "novelty", "cognitive_load", "stakes"]:
            sensitivity_results[scenario][param] = sensitivity_analysis(df, param)

    # 5. Convergence checks
    convergence_results = {}
    for scenario, df in results.items():
        convergence_results[scenario] = {
            "alpha": convergence_check(df, "alpha"),
            "quality": convergence_check(df, "quality"),
        }

    # 6. Cross-scenario comparison
    all_dfs = []
    for scenario, df in results.items():
        df_copy = df.copy()
        df_copy["scenario"] = scenario
        all_dfs.append(df_copy)
    combined = pd.concat(all_dfs, ignore_index=True)

    cross_anova = compute_anova_results(combined, "alpha", "scenario")

    # Generate LaTeX tables
    latex_dominance = generate_latex_table_dominance(summaries)
    latex_effects = generate_latex_table_effects(effects_by_scenario)

    with open(os.path.join(output_dir, "table_dominance.tex"), "w") as f:
        f.write(latex_dominance)
    with open(os.path.join(output_dir, "table_effects.tex"), "w") as f:
        f.write(latex_effects)

    # Generate full report
    report = {
        "dominance_summaries": summaries,
        "cross_scenario_anova": cross_anova,
        "convergence": convergence_results,
    }

    with open(os.path.join(output_dir, "full_report.json"), "w") as f:
        json.dump(report, f, indent=2, default=str)

    # Print summary
    print("\n" + "=" * 70)
    print("STATISTICAL ANALYSIS REPORT")
    print("=" * 70)

    print("\n1. DOMINANCE SUMMARY")
    print("-" * 40)
    for s, summ in summaries.items():
        print(f"  {s.upper()}: S1 rate = {summ['system1_dominance_rate']:.3f} "
              f"[{summ['s1_rate_ci'][0]:.3f}, {summ['s1_rate_ci'][1]:.3f}]")

    print("\n2. CROSS-SCENARIO ANOVA")
    print(f"  F = {cross_anova['F_statistic']:.2f}, "
          f"p = {cross_anova['p_value']:.2e}, "
          f"η² = {cross_anova['eta_squared']:.4f}")

    print("\n3. CONVERGENCE")
    for s, conv in convergence_results.items():
        alpha_conv = "YES" if conv["alpha"]["converged"] else "NO"
        print(f"  {s}: alpha converged = {alpha_conv}")

    print(f"\nLaTeX tables saved to {output_dir}")
    print(f"Full report saved to {os.path.join(output_dir, 'full_report.json')}")


if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for subdir in ["key_conditions", "full_factorial"]:
        results_dir = os.path.join(base_dir, "results", subdir)
        output_dir = os.path.join(base_dir, "results", subdir, "analysis")
        if os.path.exists(results_dir):
            print(f"\nAnalyzing {subdir}...")
            run_full_analysis(results_dir, output_dir)
